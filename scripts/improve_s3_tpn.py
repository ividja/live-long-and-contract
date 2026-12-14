"""S3: the Noether heads + Penrose circuits re-built on the label-trained DIRECT tracker, evaluated FULLY AUTOMATICALLY on adult VAL (dev/check halves). Usage: python -m scripts.improve_s3_tpn TRACKER SEGRUN
1. heads: 3 seeds of cavity-wedge local heads trained (no labels) on the tracker's fields of the 2,500 TRAIN cycles (human ED outline); 2. circuits: 3 shared circuits (no labels, all hearts) on the tracker's segment features;
3. reference break statistics from 500 random TRAIN windows; 4. VAL windows: segmentation net -> beats -> direct fields -> head breaks, circuit scores, tracked cavity ratio (predicted outline); median over beats.
Scores: heads (-mean z), circuits, heads+circuits fused [ours, no labels beyond the tracker's]; tracker-only ratio; and EF-supervised ridge readouts on summary features (+ head-break summaries). TEST untouched.
Output reports/improve2/s3_tpn_TRACKER_SEGRUN.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_datasize import brk_of  # noqa: E402
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.p2_circuits import DEV, STEPS, Std, patient_split, train  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def train_heads_direct(tracker, cyc, ed, seed, steps=3000):
    torch.manual_seed(seed); seg = torch.from_numpy(np.stack([a4c_segments(m, m.astype(np.float32))[0] for m in ed]).astype(np.float16)).to(DEV); C = torch.from_numpy(cyc).to(DEV)
    heads = LocalHeads("shared", 6, 4).to(DEV); opt = torch.optim.Adam(heads.parameters(), lr=3e-4); N, B = len(C), 8
    for step in range(steps):
        v = torch.randint(0, N, (B,)).tolist(); X = []
        with torch.no_grad():
            for b in v:
                x = C[b].float(); X.append((x[None] * sector_footprints(seg[b].float(), direct_fields(tracker, x)))[None])
        X = torch.cat(X); q = heads(X); qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = torch.randint(0, 6, (1,)).item()
        fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV); hinge, inv = sensitivity_losses(heads.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25)
        loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return heads.eval()


def train_circuits(F, cav_last, keys):
    import os
    OFF = 10 * int(os.environ.get('SEED', '0')); out = []
    for seed in range(3):
        fit, inner = patient_split(keys, np.arange(len(F)), 0.2, np.random.default_rng(seed + 100 + OFF)); std = Std(F[fit]); T_ = lambda a: torch.from_numpy(std(a)).float().to(DEV)
        torch.manual_seed(seed + OFF); m = make_model("shared", 6, f=4).to(DEV); train(m, T_(F[fit]), T_(F[inner]), STEPS)
        with torch.no_grad():
            qf = m(T_(F[fit]))[1].cpu().numpy()
        qmu = qf.mean(0, keepdims=True); qsd = qf.std((0, 1)) + 1e-6; zf = (qf - qmu) / qsd; pooled = zf.reshape(-1, zf.shape[-1]); w = np.linalg.svd(pooled - pooled.mean(0), full_matrices=False)[2][0]
        out.append((m, std, qmu, qsd, w, np.sign(np.corrcoef((zf @ w).mean(1), 1 - cav_last[fit])[0, 1])))
    return out


def circ_score(circuits, F):
    r = []
    for m, std, qmu, qsd, w, sign in circuits:
        with torch.no_grad():
            q = m(torch.from_numpy(std(F)).float().to(DEV))[1].cpu().numpy()
        r.append(-float(sign) * (((q - qmu) / qsd) @ w).mean(1))
    return np.mean(r, 0)


def brk_summary(brk, mu, sd):  # (N,3,6,24) -> (N,12): z-scored break, mean over time and last, averaged over the 3 heads
    z = (brk - mu) / sd; return np.concatenate([z.mean(3).mean(1), z[..., -1].mean(1)], 1)


def main(trk, segrun):
    cfgp = Path(f"runs/{trk}/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); tracker = RegUNet(base=bb, depth=dd).cuda(); tracker.load_state_dict(torch.load(f"runs/{trk}/model.pt")); tracker.eval()
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500); T = dict(np.load(f"data/cache/s2train_{trk}.npz", allow_pickle=True))
    heads = [train_heads_direct(tracker, tr["cycle"], tr["ed"], s) for s in range(3)]; print("heads trained", flush=True)
    BA = []
    for i in range(len(tr["ef"])):
        x = torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda(); BA.append(brk_of(heads, tr["cycle"][i].astype(np.float32), tr["ed"][i], direct_fields(tracker, x).cpu().numpy()))
    BA = np.stack(BA); ref = np.random.default_rng(0).permutation(len(BA))[:500]; mu, sd = BA[ref].mean(0), BA[ref].std(0) + 1e-6
    circuits = train_circuits(T["feats"], T["cav"][:, -1], T["key"]); print("circuits trained", flush=True)
    b_, d_ = (int(v) for v in Path(f"runs/{segrun}/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load(f"runs/{segrun}/model.pt")); seg.eval()
    va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); n = len(va["ef"]); W = dict(video=[], cavr=[], feats=[], brk=[])
    for i in range(n):
        vid = echonet.read_video(f"{ROOT}/Videos/{va['names'][i]}.avi"); masks, beats = auto_beats(seg, vid)
        for a, e in beats:
            mask = largest_component(masks[a])
            if mask.sum() < 200:
                continue
            cyc = zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32); x = torch.from_numpy(cyc).cuda(); D = direct_fields(tracker, x); band = band_masks(mask[None], 7)[0]
            sg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]; e_ = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
            W["feats"].append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); W["brk"].append(brk_of(heads, cyc, mask, D.cpu().numpy()))
            W["video"].append(i); W["cavr"].append(float(warp(e_, D[-1:]).sum() / e_.sum()))
        if i % 200 == 0:
            print(i, n, flush=True)
    vid_ = np.array(W["video"]); F_, B_, cav = np.stack(W["feats"]), np.stack(W["brk"]), np.array(W["cavr"]); ef = va["ef"]; k = (ef < 40) | (ef >= 50)
    head = np.mean([-((B_[:, s] - mu[s]) / sd[s]).mean((1, 2)) for s in range(3)], 0); circ = circ_score(circuits, F_); z = lambda a: (a - a.mean()) / a.std()
    summ = lambda f, c: np.concatenate([c[:, None], f[:, :, -1].reshape(len(f), -1), f.min(2).reshape(len(f), -1), f.mean(2).reshape(len(f), -1)], 1)
    Xtr = summ(T["feats"], T["cav"][:, -1]); Xtr2 = np.concatenate([Xtr, brk_summary(BA, mu, sd)], 1)
    rd1 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))).fit(Xtr, T["ef"]); rd2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))).fit(Xtr2, T["ef"])
    p1 = -rd1.predict(summ(F_, cav)); p2 = -rd2.predict(np.concatenate([summ(F_, cav), brk_summary(B_, mu, sd)], 1))
    scores = {"[tracker only] tracked cavity ratio": cav, "[ours] cavity heads": head, "[ours] circuits": circ, "[ours] heads + circuits fused": z(head) + z(circ), "[ours + tracker] heads + circuits + cavity ratio": z(head) + z(circ) + z(cav),
              "[supervised] EF ridge readout, tracker features": p1, "[supervised] EF ridge readout, tracker features + head breaks": p2}
    med = {nm: np.array([np.median(s[vid_ == i]) if (vid_ == i).any() else np.nan for i in range(n)]) for nm, s in scores.items()}; ok = ~np.isnan(med["[tracker only] tracked cavity ratio"]) & k; idx = np.arange(n); y = ef < 40
    au = lambda s, sel: roc_auc_score(y[sel & ok], s[sel & ok]); rng = np.random.default_rng(0); ii = np.nonzero(ok)[0]; rows = []; base = med["[tracker only] tracked cavity ratio"]
    for nm, s in med.items():
        d = [roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], base[j]) for j in (rng.choice(ii, len(ii)) for _ in range(500))]
        rows.append(dict(row=nm, dev=round(au(s, idx % 2 == 0), 3), check=round(au(s, idx % 2 == 1), 3), full=round(au(s, idx >= 0), 3), paired_vs_ratio=round(float(np.mean(d)), 3), lo=round(float(np.percentile(d, 2.5)), 3), hi=round(float(np.percentile(d, 97.5)), 3)))
    df = pd.DataFrame(rows); df.to_csv(f"reports/improve2/s3_tpn_{trk}_{segrun}.csv", index=False); pd.set_option("display.width", 220); print(df.to_string(index=False))
    np.savez(f"data/cache/s3_{trk}_{segrun}.npz", video=vid_, brk=B_, feats=F_, cavr=cav, head=head, circ=circ)


if __name__ == "__main__":
    main(*sys.argv[1:3])
