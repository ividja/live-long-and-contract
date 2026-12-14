"""Update paper/tables/hmcqu.json for Fig. 4c: optical flow regional = fixed-wedge read-out (reports/rev_baselines/fixed_wedge_hmcqu.npz), and add the U-Net trained on normal ED outlines (fixed wedge, five seeds; reports/rev_baselines/hmcqu_learned_s*.npz; patient AUROC = its global area change, entry 'Ours: segmenter area').
Usage: .venv/bin/python -m scripts.rev_hmcqu_json"""
import glob
import json

import numpy as np
from sklearn.metrics import roc_auc_score as AU

L = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["labels"].astype(int)
reg = lambda S: float(AU(L.ravel(), (S - S.mean(1, keepdims=True)).ravel()))
H = json.load(open("paper/tables/hmcqu.json"))
H["Ours: optical flow"]["regional"] = dict(mean=reg(np.load("reports/rev_baselines/fixed_wedge_hmcqu.npz")["flow"]), sd=0.0, n=1)
r = [reg(np.nan_to_num(p, nan=np.nanmean(p))) for p in (np.load(f)["unet_wedge"] for f in sorted(glob.glob("reports/rev_baselines/hmcqu_learned_s*.npz")))]
H["U-Net, normal ED outlines, fixed wedge"] = dict(regional=dict(mean=float(np.mean(r)), sd=float(np.std(r, ddof=1)), n=len(r)), patient=H["Ours: segmenter area"]["patient"])
json.dump(H, open("paper/tables/hmcqu.json", "w"), indent=1); print({k: round(H[k]["regional"]["mean"], 3) for k in ("Ours: optical flow", "U-Net, normal ED outlines, fixed wedge")})
