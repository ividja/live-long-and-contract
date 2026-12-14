"""Penrose circuit v2: inter-segment temporal structure (coordination / timing), amplitude removed. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.circuit2 extract|dev
Features per window (v2 adult tracker, chained fields, scripts.v2_hc_train.window_chain): F (6 segments, 25 frames, 4 channels). Amplitude removal: every channel is divided by the across-segment mean |value| at the last frame (so only the PATTERN across segments and time remains, not how much the heart contracts).
(A) learned cross-segment circuit: an autoencoder over the whole 6 x 25 x 4 pattern (MLP 600-128-8-128-600, trained on NORMAL adult windows only, noise-regularised); anomaly = reconstruction error of the window (and of each segment) z-scored against held-out normals.
(B) explicit timing circuit: per-segment time to reach 80% of its final wedge-area change; anomaly = dispersion of these times across the 6 segments (timing dyssynchrony) and each segment's deviation from the heart's mean time.
Dev on adult VAL: AUROC alone, correlation with area / segmenter / heads, increment over area + gated segmenter + heads (0.960). Output data/cache/circuit2_adult_{train,val}.npz and the dev printout."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
import scripts.v2_hc_train as T  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "lib"; DEV = "cuda"


def amp_free(F):  # F (n,6,25,4)
    g = np.abs(F[:, :, -1, :]).mean(1, keepdims=True)[:, :, None, :] + 1e-6; return F / g


def timing(F):  # (n,6) time (fraction of the window) at which each segment reaches 80% of its final wedge-area change
    a = np.abs(F[..., 3]); fin = a[:, :, -1:] + 1e-9; hit = a >= 0.8 * fin; t = np.where(hit.any(2), hit.argmax(2), 24) / 24.0; return t


if mode == "lib":
    pass
elif mode == "extract":
    trk = T.tracker_v2("adult"); heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s}/model.pt")); heads.append(h.eval())
    T.P = T.part("a4c"); cyc, em, ef, _ = get("adult", "train"); sub = np.random.default_rng(0).permutation(len(em))[:800]; Ft = []
    for i in sub:
        if em[i].sum() >= 50:
            Ft.append(T.window_chain(trk, heads, cyc[i], em[i])[0])
    np.savez("data/cache/circuit2_adult_train.npz", F=np.stack(Ft)); d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); Fv = np.zeros((len(d["ef"]), 6, 25, 4), np.float32); ok = np.zeros(len(d["ef"]), bool)
    for i in range(len(d["ef"])):
        if d["ed"][i].sum() >= 50:
            Fv[i] = T.window_chain(trk, heads, d["cycle"][i], d["ed"][i])[0]; ok[i] = True
    np.savez("data/cache/circuit2_adult_val.npz", F=Fv, ok=ok, ef=d["ef"].astype(float)); print("extracted", len(Ft), int(ok.sum()))
else:
    Ft = np.load("data/cache/circuit2_adult_train.npz")["F"]; V = np.load("data/cache/circuit2_adult_val.npz"); Fv, ok, ef = V["F"], V["ok"], V["ef"]; At = amp_free(Ft).reshape(len(Ft), -1); Av = amp_free(Fv).reshape(len(Fv), -1)
    mu, sdv = At.mean(0), At.std(0) + 1e-6; zt = lambda a: np.clip((a - mu) / sdv, -6, 6).astype(np.float32); rng = np.random.default_rng(0); perm = rng.permutation(len(At)); tr, ho = perm[:650], perm[650:]
    torch.manual_seed(0); net = nn.Sequential(nn.Linear(600, 128), nn.GELU(), nn.Linear(128, 8), nn.Linear(8, 128), nn.GELU(), nn.Linear(128, 600)).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); X = torch.from_numpy(zt(At[tr])).to(DEV); best = (1e9, None)
    for ep in range(300):
        p = torch.randperm(len(X), device=DEV); net.train()
        for b in range(0, len(p), 64):
            x = X[p[b:b + 64]]; loss = ((net(x + 0.2 * torch.randn_like(x)) - x) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(torch.from_numpy(zt(At[ho])).to(DEV)) - torch.from_numpy(zt(At[ho])).to(DEV)) ** 2).mean())
        if v < best[0]:
            best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); net.eval(); print("held-out normal MSE %.3f (epoch %d)" % (best[0], best[2]))

    def recon_err(A):
        x = torch.from_numpy(zt(A)).to(DEV)
        with torch.no_grad():
            return ((net(x) - x) ** 2).mean(1).cpu().numpy()
    ref = recon_err(At[ho]); sA = (recon_err(Av) - ref.mean()) / ref.std()
    tt, tv = timing(Ft), timing(Fv); disp_ref = tt.std(1); dv = tv.std(1); sB = (dv - disp_ref.mean()) / disp_ref.std()
    k = ok & ((ef < 40) | (ef >= 50)); y = ef[k] < 40; au = lambda s: round(float(roc_auc_score(y, s[k])), 3)
    h = np.load("reports/phase3/v2hc/adult_adultVAL.npz"); S = np.load("reports/phase3/v2hc/adultVAL_seg.npz")["seg"]; zs = lambda a: (a - np.nanmean(a)) / np.nanstd(a)
    comp = {"area": zs(-(1 - h["fac"])), "seg": zs(np.where(np.isnan(S), 0, -S)), "heads": zs(h["heads"])}; base = comp["area"] + comp["seg"] + comp["heads"]
    cand = {"A learned cross-segment circuit (recon. error)": sA, "B timing dispersion (explicit circuit)": sB, "B neg (less dispersion = abnormal)": -sB}
    print("alone:", {n: au(v) for n, v in cand.items()}, "| components", {n: au(v) for n, v in comp.items()}, "| base (area+seg+heads)", au(base))
    for n, v in cand.items():
        print(f"  {n:50s} corr with area/seg/heads: {[round(float(np.corrcoef(v[k], comp[c][k])[0, 1]), 2) for c in comp]} | base + w*z: " + ", ".join(f"w={w}: {au(base + w * zs(v))}" for w in (0.25, 0.5, 1.0)))
    np.savez("data/cache/circuit2_scores_val.npz", A=sA, B=sB)
