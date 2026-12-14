"""HMC-QU A4C: the inter-segment timing circuit (scripts.circuit2, adult-trained, zero-shot). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_circuit2
Per recording (v2 adult tracker, chained fields, ED->ES window): amplitude-free segment trajectories; (B) timing: per-segment time to reach 80% of its final wedge-area change, regional score = the segment's delay relative to the heart's mean time (later than the other segments = abnormal), z-scored with the SD of the adult normal windows; (A) learned: per-segment reconstruction error of the cross-segment autoencoder (adult normals), z-scored per position-agnostic with adult held-out normals.
Metrics as scripts.hmcqu_v2_regional (septum LEFT / base down assignment): patient, pooled and regional-only AUROC (all / EF >= 50) and the fusion with the v2 Noether heads. Output reports/hmcqu/circuit2.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.v2_hc_train as T  # noqa: E402
from scripts.circuit2 import amp_free, timing  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0); DEV = "cuda"
Ft = np.load("data/cache/circuit2_adult_train.npz")["F"]; At = amp_free(Ft).reshape(len(Ft), -1); mu, sdv = At.mean(0), At.std(0) + 1e-6; zt = lambda a: np.clip((a - mu) / sdv, -6, 6).astype(np.float32); perm = np.random.default_rng(0).permutation(len(At)); tr, ho = perm[:650], perm[650:]
torch.manual_seed(0); net = nn.Sequential(nn.Linear(600, 128), nn.GELU(), nn.Linear(128, 8), nn.Linear(8, 128), nn.GELU(), nn.Linear(128, 600)).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); X = torch.from_numpy(zt(At[tr])).to(DEV); best = (1e9, None)
for ep in range(300):
    p = torch.randperm(len(X), device=DEV); net.train()
    for b in range(0, len(p), 64):
        x = X[p[b:b + 64]]; loss = ((net(x + 0.2 * torch.randn_like(x)) - x) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        xh = torch.from_numpy(zt(At[ho])).to(DEV); v = float(((net(xh) - xh) ** 2).mean())
    if v < best[0]:
        best = (v, {k: x.clone() for k, x in net.state_dict().items()})
net.load_state_dict(best[1]); net.eval()


def seg_err(A):  # (n,600) -> (n,6) per-segment reconstruction error
    x = torch.from_numpy(zt(A)).to(DEV)
    with torch.no_grad():
        return ((net(x) - x) ** 2).reshape(len(A), 6, -1).mean(2).cpu().numpy()


ref_e = seg_err(At[ho]); e_mu, e_sd = ref_e.mean(), ref_e.std(); tt = timing(Ft); dev_ref = (tt - tt.mean(1, keepdims=True)).std()
trk = T.tracker_v2("adult"); T.P = T.part("a4c"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s}/model.pt")); heads.append(h.eval())
W = np.load("data/cache/hmcqu_windows.npz"); win, ed = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]; ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; Fh = np.zeros((n, 6, 25, 4), np.float32); ck = torch.load("runs/v2_adult_circ.pt", weights_only=False); mu_r, sd_r = ck["mu"], ck["sd"]; HS = np.zeros((n, 6))
for i in range(n):
    F, brk, _ = T.window_chain(trk, heads, win[i], ed[i]); Fh[i] = F; HS[i] = -((brk - mu_r) / sd_r).mean((0, 2))
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
al = lambda s: np.take_along_axis(s, A, 1); zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9); th = timing(Fh); S_time = al((th - th.mean(1, keepdims=True)) / dev_ref); S_err = al((seg_err(amp_free(Fh).reshape(n, -1)) - e_mu) / e_sd); S_h = al(HS)
S = {"timing delay (explicit circuit)": S_time, "learned cross-segment circuit (per-segment error)": S_err, "Noether heads (v2)": S_h, "heads + timing": zs(S_h) + zs(S_time), "heads + learned circuit": zs(S_h) + zs(S_err)}; res = {}
for nm, SS in S.items():
    res[nm] = {}
    for sn, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}.items():
        Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []
        for _ in range(300):
            j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel()))
        res[nm][sn] = dict(patient=round(auc(Ld.any(1), Sd.mean(1)), 3), pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)])
    r_ = res[nm]; print(f"{nm:52s} all: patient {r_['all']['patient']:.3f} pooled {r_['all']['pooled']:.3f} REGIONAL {r_['all']['regional']:.3f} {r_['all']['regional_ci']} | EF>=50: patient {r_['EF>=50']['patient']:.3f} REGIONAL {r_['EF>=50']['regional']:.3f}")
json.dump(res, open("reports/hmcqu/circuit2.json", "w"), indent=1)
