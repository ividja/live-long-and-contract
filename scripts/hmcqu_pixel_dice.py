"""Pixel-level overlap (Dice) of each approach's predicted infarct region with the expert-annotated infarct segments (union of their wedge footprints at the ES frame), over ALL HMC-QU recordings with 1-5 annotated segments. Equal-size rule (oracle count, same for all):
region-based methods predict their top-k segments (k = annotated segments); ours at pixel level takes the top-N pixels of its per-pixel map inside the LV wedges, N = annotated area in pixels; Dice = 2|P&A|/(|P|+|A|). Geometry: footprints of the seed-0 tracker for every method.
Needs reports/hmcqu/headmap_maps_all.npz (scripts.hmcqu_headmaps_all). Usage: .venv/bin/python -m scripts.hmcqu_pixel_dice -> reports/hmcqu/pixel_dice.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from sklearn.linear_model import LogisticRegression

M = np.load("reports/hmcqu/headmap_maps_all.npz"); maps, foot, A, L = M["maps"], M["foot"].astype(np.float32), M["A"], M["L"].astype(int)  # maps (5,n,6,14,14)
raw = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True); fold = raw["fold"]; assert (raw["labels"].astype(int) == L).all()
use = np.where((L.sum(1) >= 1) & (L.sum(1) <= 5))[0]; H = foot.shape[-1]
inside = {r: foot[r].max(0) > .5 for r in use}; lab = {r: foot[r].argmax(0) for r in use}
ann = {r: np.any([foot[r][A[r][j]] > .5 for j in range(6) if L[r][j]], 0) for r in use}
dice = lambda p, a: 2 * (p & a).sum() / (p.sum() + a.sum() + 1e-9)


def pixel_map(z, r):  # z (6,14,14) -> map composed over the LV wedges
    zm = np.zeros((H, H), np.float32)
    for w in range(6):
        zw = Fn.interpolate(torch.from_numpy(z[w])[None, None], size=(H, H), mode="bilinear", align_corners=False)[0, 0].numpy(); sl = inside[r] & (lab[r] == w); zm[sl] = zw[sl]
    return zm


def region_dice(S):  # S (n,6) label-order scores -> mean pixel Dice of the top-k segments' footprints
    out = []
    for r in use:
        k = L[r].sum(); top = np.argsort(-S[r], kind="stable")[:k]; pred = np.any([foot[r][A[r][j]] > .5 for j in top], 0); out.append(dice(pred, ann[r]))
    return float(np.mean(out))


R = {}
def add(k, v): R.setdefault(k, []).append(v)
for s in range(5):
    pix = []
    for r in use:
        zm = pixel_map(maps[s][r], r); N = int(ann[r].sum()); thr = np.sort(zm[inside[r]])[::-1][min(N, inside[r].sum()) - 1]; pred = inside[r] & (zm >= thr); pix.append(dice(pred, ann[r]))
    add("ours: pixel map, top-N pixels", float(np.mean(pix)))
    S_map = np.stack([maps[s][r].mean((1, 2))[A[r]] for r in range(len(L))]); add("ours: wedges from the map (mean pooling), top-k", region_dice(S_map))
    z = np.load(f"reports/hmcqu/seeds/s{s}.npz"); add("ours: heads, 6 wedges (paper), top-k", region_dice(z["heads6"])); add("ours: heads, 12 wedges (paper), top-k", region_dice(z["heads12"]))
    c = Path("reports/hmcqu/ouyang_cv.csv" if s == 0 else f"reports/hmcqu/ouyang_cv_s{s}.csv"); add("EchoNet fine-tuned (CV), top-k", region_dice(pd.read_csv(c)[[f"seg{j}" for j in range(6)]].values))
    F = z["F"].reshape(len(L), 6, -1); mu, sd = F.reshape(-1, F.shape[-1]).mean(0), F.reshape(-1, F.shape[-1]).std(0) + 1e-6; Zf = (F - mu) / sd; oof = np.zeros(L.shape); eye = np.eye(6)
    for k in range(5):
        tr, te = fold != k, fold == k; X = lambda idx: np.concatenate([Zf[idx].reshape(-1, Zf.shape[-1]), np.tile(eye, (idx.sum(), 1))], 1); clf = LogisticRegression(C=0.05, max_iter=2000).fit(X(tr), L[tr].ravel()); oof[te] = clf.predict_proba(X(te))[:, 1].reshape(-1, 6)
    add("logistic regression, tracker trajectories (CV), top-k", region_dice(oof))
# ensemble map and chance baselines
ens = []; rng = np.random.default_rng(0)
for r in use:
    zm = pixel_map(maps[:, r].mean(0), r); N = int(ann[r].sum()); thr = np.sort(zm[inside[r]])[::-1][min(N, inside[r].sum()) - 1]; ens.append(dice(inside[r] & (zm >= thr), ann[r]))
rp, rs = [], []
for _ in range(20):
    a_ = []; b_ = []
    for r in use:
        idx = np.flatnonzero(inside[r].ravel()); N = int(ann[r].sum()); pm = np.zeros(H * H, bool); pm[rng.choice(idx, min(N, len(idx)), replace=False)] = True; a_.append(dice(pm.reshape(H, H), ann[r]))
        k = L[r].sum(); pred = np.any([foot[r][A[r][j]] > .5 for j in rng.permutation(6)[:k]], 0); b_.append(dice(pred, ann[r]))
    rp.append(np.mean(a_)); rs.append(np.mean(b_))
out = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n_runs=len(v)) for k, v in R.items()}; out["ours: pixel map (5-seed mean map), top-N pixels"] = dict(mean=float(np.mean(ens)))
out["chance: random pixels (same area)"] = dict(mean=float(np.mean(rp))); out["chance: random k segments"] = dict(mean=float(np.mean(rs))); out["n_recordings"] = int(len(use))
json.dump(out, open("reports/hmcqu/pixel_dice.json", "w"), indent=1)
for k, v in out.items(): print(f"{k:62s}", v)
