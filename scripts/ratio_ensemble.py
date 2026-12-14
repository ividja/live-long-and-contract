"""Ensembles of label-free trackers for the global contraction score (per-window scores saved by scripts.matrix_ratio_eval). Usage: python -m scripts.ratio_ensemble [R=0]
Per target: each tracker's minus-fractional-area-change is z-scored across the target's windows (label-free, transductive, as the matrix fusion), averaged over a set of trackers. Sets: single (the target's own source), the 5 old trackers, the 5 bigger ones, all 10, all 10 without the target's own source (pure cross-dataset). AUROC EF<40 vs >=50 (ACDC: group means). Output reports/phase3/ratio_matrix/ensembles_r{R}.csv"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = int(sys.argv[1]) if len(sys.argv) > 1 else 0; D = "reports/phase3/ratio_matrix"; SRC = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; NEW = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; OLD = {s: f"lf_{s}_trk" for s in SRC}
zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); rows = []; rng = np.random.default_rng(0)


def auc_cell(s, ef, g, tgt):
    ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=g[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(roc_auc_score(df.ef[k] < 40, df.s[k]))


for tgt in SRC:
    L = {}
    for s in SRC:
        for tag, M in (("old", OLD), ("new", NEW)):
            z = np.load(f"{D}/fac_{M[s]}_r{R}_{tgt}.npz", allow_pickle=True); L[(tag, s)] = zs(-z["fac"]); ef, g = z["ef"], z["group"]
    sets = {"own source, old": [("old", tgt)], "own source, new": [("new", tgt)], "5 old trackers": [("old", s) for s in SRC], "5 new trackers": [("new", s) for s in SRC], "all 10": [(t, s) for t in ("old", "new") for s in SRC], "all 10 without the target's own source": [(t, s) for t in ("old", "new") for s in SRC if s != tgt], "5 new without own source": [("new", s) for s in SRC if s != tgt]}
    for nm, keys in sets.items():
        rows.append(dict(target=tgt, ensemble=nm, auroc=round(auc_cell(np.mean([L[k] for k in keys], 0), ef, g, tgt), 3)))
d = pd.DataFrame(rows); d.to_csv(f"{D}/ensembles_r{R}.csv", index=False); print(d.pivot(index="ensemble", columns="target", values="auroc").assign(mean=lambda x: x.mean(1)).round(3).to_string())
