"""HMC-QU A4C regional test of Penrose-cycle timing / amplitude features (no new training). Per recording: v2 tracker chained fields on the ED->ES window, segment trajectories F (6,25,4) as in scripts.hmcqu_v2_regional; per segment (label order, septum left / base down): amplitude deficit = median over segments of the peak cavity shrinkage minus the segment's (ch3), peak-time delay = segment peak time minus the median, strain-along-u amplitude deficit and delay (ch1), logJ amplitude deficit (ch0). Regional AUROC = MI segment vs non-MI segments after removing the recording mean (as scripts.hmcqu_v2_regional). Output reports/hmcqu/dyssync_regional.json
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.hmcqu_dyssync"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from scripts.v2_hc_train import band_masks, tracker_v2  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0); trk = tracker_v2("adult"); P = part("a4c")
W = np.load("data/cache/hmcqu_windows.npz"); win, ed = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]; ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv")
E_ = np.zeros((n, 6, 25, 4), np.float32); HS = np.zeros((n, 6)); heads = []
for s_ in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s_}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/v2_adult_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
for i in range(n):
    m = ed[i]; x = torch.from_numpy(win[i]).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; E_[i] = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win[i], wedge, D.cpu().numpy()) for h in heads)]); HS[i] = -((brk - mu) / sd).mean((0, 2))
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
al = lambda s: np.take_along_axis(s, A, 1); F = np.take_along_axis(E_, A[:, :, None, None], 1)
np.savez("data/cache/hmcqu_F_v2.npz", F=F, L=L)
a3 = F[:, :, :, 3]; amp3 = -a3.min(2); t3 = a3.argmin(2) / 24.0; s1 = F[:, :, :, 1]; amp1 = -s1.min(2); t1 = s1.argmin(2) / 24.0; amp0 = np.abs(F[:, :, :, 0]).max(2)
def deficit(x): return np.median(x, 1, keepdims=True) - x
def delay(t): return t - np.median(t, 1, keepdims=True)
zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
S = {"v2 Noether heads (reference)": al(HS), "cavity-shrinkage amplitude deficit (ch3)": deficit(amp3), "peak-time delay (ch3)": delay(t3), "strain-along-u amplitude deficit (ch1)": deficit(amp1), "strain peak delay (ch1)": delay(t1), "logJ amplitude deficit (ch0)": deficit(amp0)}
S["timing composite: amp deficit + delay (ch3)"] = zs(S["cavity-shrinkage amplitude deficit (ch3)"]) + zs(S["peak-time delay (ch3)"]); S["composite: all four"] = zs(S["cavity-shrinkage amplitude deficit (ch3)"]) + zs(S["peak-time delay (ch3)"]) + zs(S["strain-along-u amplitude deficit (ch1)"]) + zs(S["strain peak delay (ch1)"])
S["heads + peak-time delay (ch3)"] = zs(al(HS)) + zs(S["peak-time delay (ch3)"]); S["heads + 0.5 x peak-time delay"] = zs(al(HS)) + 0.5 * zs(S["peak-time delay (ch3)"]); S["heads + timing composite"] = zs(al(HS)) + zs(S["timing composite: amp deficit + delay (ch3)"])
res = {}
for nm, SS in S.items():
    res[nm] = {}
    for sn, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef.iloc[:, 1].values[:n] >= 50)[0] if False else np.arange(n)}.items():
        Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []
        for _ in range(300):
            j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel()))
        res[nm][sn] = dict(regional=round(auc(Ld.ravel(), rel.ravel()), 3), ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)])
    print(f"{nm:46s} regional {res[nm]['all']['regional']} {res[nm]['all']['ci']}", flush=True)
json.dump(res, open("reports/hmcqu/dyssync_regional.json", "w"), indent=1)
