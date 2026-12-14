"""(scale spectrum) HMC-QU A4C regional test of fine-scale heterogeneity: 24 sectors, assigned to the nearest labelled segment. Based on: HMC-QU A4C regional test of Penrose-cycle timing / amplitude features (no new training). Per recording: v2 tracker chained fields on the ED->ES window, segment trajectories F (6,25,4) as in scripts.hmcqu_v2_regional; per segment (label order, septum left / base down): amplitude deficit = median over segments of the peak cavity shrinkage minus the segment's (ch3), peak-time delay = segment peak time minus the median, strain-along-u amplitude deficit and delay (ch1), logJ amplitude deficit (ch0). Regional AUROC = MI segment vs non-MI segments after removing the recording mean (as scripts.hmcqu_v2_regional). Output reports/hmcqu/dyssync_regional.json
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
from src.metrics.segfeatures import ring_segments  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402,F811
from src.models.local_noether import LocalHeads  # noqa: E402,F811
import json as _j
NS = 24; SF = np.zeros((n, NS, 3), np.float32); SC = np.zeros((n, NS, 2)); HS = np.zeros((n, 6)); heads = []
for s_ in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s_}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/v2_adult_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
for i in range(n):
    m = ed[i]; x = torch.from_numpy(win[i]).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    seg, U, V = ring_segments(m, band, NS); SF[i] = segment_features(D, seg, U, V)[:, -1]; wedge = P(m, m.astype(np.float32))[0]
    for s_ in range(NS):
        ys, xs = np.nonzero(seg[s_] > 0); SC[i, s_] = [xs.mean(), ys.mean()] if len(xs) else [np.nan, np.nan]
    sg, U6, V6 = P(m, band); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win[i], wedge, D.cpu().numpy()) for h in heads)]); HS[i] = -((brk - mu) / sd).mean((0, 2))
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
al = lambda s: np.take_along_axis(s, A, 1); zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
# assign sectors to the nearest labelled segment (label order via A)
feats = {k: np.zeros((n, 6)) for k in ("mean_rad_def", "mean_circ_def", "het_logJ", "het_rad", "het_circ", "jump_rad", "jump_circ")}
for r in range(n):
    c6 = cent[r][A[r]]; d = np.linalg.norm(SC[r][:, None, :] - c6[None], axis=2); asg = np.where(np.isnan(SC[r][:, 0]), -1, d.argmin(1)); means = np.full((6, 3), np.nan); stds = np.zeros((6, 3))
    for s in range(6):
        idx = asg == s
        if idx.sum() >= 1:
            means[s] = SF[r][idx].mean(0); stds[s] = SF[r][idx].std(0) if idx.sum() > 1 else 0
    med = np.nanmedian(means, 0)
    feats["mean_rad_def"][r] = np.nan_to_num(-(means[:, 1] - med[1])); feats["mean_circ_def"][r] = np.nan_to_num(-(means[:, 2] - med[2])); feats["het_logJ"][r] = stds[:, 0]; feats["het_rad"][r] = stds[:, 1]; feats["het_circ"][r] = stds[:, 2]
    for s in range(6):
        nb = [x for x in (s - 1, s + 1) if 0 <= x < 6 and (s // 3) == (x // 3)]; feats["jump_rad"][r, s] = np.nanmean([abs(means[s, 1] - means[x, 1]) for x in nb]) if nb else 0; feats["jump_circ"][r, s] = np.nanmean([abs(means[s, 2] - means[x, 2]) for x in nb]) if nb else 0
res = {}
S = {"v2 Noether heads (reference)": al(HS), **{k: v for k, v in feats.items()}}
S["fine-scale heterogeneity (logJ+rad+circ)"] = zs(feats["het_logJ"]) + zs(feats["het_rad"]) + zs(feats["het_circ"]); S["interface jump (rad+circ)"] = zs(feats["jump_rad"]) + zs(feats["jump_circ"]); S["heads + heterogeneity"] = zs(al(HS)) + zs(S["fine-scale heterogeneity (logJ+rad+circ)"]); S["heads + jump"] = zs(al(HS)) + zs(S["interface jump (rad+circ)"]); S["heads + het + jump"] = zs(al(HS)) + zs(S["fine-scale heterogeneity (logJ+rad+circ)"]) + zs(S["interface jump (rad+circ)"])
for nm, SS in S.items():
    Sd = SS; Ld = L; rel = Sd - Sd.mean(1, keepdims=True); b = []
    for _ in range(300):
        j = rng.integers(0, n, n); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel()))
    res[nm] = dict(regional=round(auc(Ld.ravel(), rel.ravel()), 3), ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)]); print(f"{nm:44s} regional {res[nm]['regional']} {res[nm]['ci']}", flush=True)
json.dump(res, open("reports/hmcqu/scale_regional.json", "w"), indent=1)
