"""Aggregate the ring-width sweep: AUROC (EF<40 vs >=50) of the full method and of the tracker alone, mean +- sd over seeds, per ring width K and averaged over the four cells; K = 7 is the main run (reports/phase3/seeds). Usage: python -m scripts.ring_sweep_agg"""
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); rows = []
def cell(fac, circ, segf, dice, ef, gate_thr=0.85):
    ok = ~np.isnan(fac) & ~np.isnan(circ) & ((ef < 40) | (ef >= 50)); a = zs(fac[ok]); b = zs(-segf[ok]); b = np.where(np.isnan(b), 0, b); h = zs(circ[ok]); g = float(dice >= gate_thr); y = ef[ok] < 40
    return roc_auc_score(y, a + g * b + h), roc_auc_score(y, a)
for s in (0, 1, 2):
    for src in ("adult", "ped_a4c"):
        for tgt in ("adult", "ped_a4c"):
            z = np.load(f"reports/phase3/seeds/s{s}_{src}_{tgt}.npz", allow_pickle=True); f, t = cell(z["fac"], z["heads"], z["segf"], float(z["dice"]), z["ef"].astype(float)); rows.append(dict(k=7, seed=s, source=src, target=tgt, full=f, tracker=t))
import re
from pathlib import Path
Path("reports/ring_sweep").mkdir(parents=True, exist_ok=True)
for fn in sorted(glob.glob("reports/ring_sweep/k*_s*_*_*.npz")):
    m = re.match(r"k(\d+)_s(\d)_(adult|ped_a4c)_(adult|ped_a4c)\.npz", fn.split("/")[-1]); k, s, src, tgt = int(m[1]), int(m[2]), m[3], m[4]
    z = np.load(fn, allow_pickle=True); f, t = cell(z["fac"], z["circ"], z["segf"], float(z["dice"]), z["ef"].astype(float)); rows.append(dict(k=k, seed=s, source=src, target=tgt, full=f, tracker=t))
d = pd.DataFrame(rows); d.to_csv("reports/ring_sweep/ring_sweep.csv", index=False)
cellmean = d.groupby(["k", "seed"])[["full", "tracker"]].mean().reset_index(); g = cellmean.groupby("k").agg(full=("full", "mean"), full_sd=("full", "std"), tracker=("tracker", "mean"), tracker_sd=("tracker", "std"), n=("seed", "count"))
g["full_rel_to_7_%"] = 100 * (g.full / g.loc[7, "full"] - 1); print(g.round(3).to_string()); print(d.groupby(["k", "source", "target"]).full.mean().unstack([1, 2]).round(3).to_string())
