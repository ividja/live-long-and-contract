"""Compare, on the same test windows: (1) human outlines for training and test, (2) human-outline training with BiomedParse at test only, (3) training AND test on BiomedParse outlines (reports/outline_table_bp). AUROC (EF<40 vs >=50) of the full method, mean +- sd over seeds, adult/pediatric A4C cells. Usage: python -m scripts.outline_bp_agg"""
import glob
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); rows = []
def S(fac, segf, h, gate, ok):
    a = zs(fac[ok]); b = zs(-segf[ok]); b = np.where(np.isnan(b), 0, b); return a + gate * b + zs(h[ok])
for fn in sorted(glob.glob("reports/outline_table_bp/s*_*_*.npz")):
    m = re.match(r"s(\d)_(adult|ped_a4c|camus|ped_psax|acdc)_(adult|ped_a4c|camus|ped_psax|acdc)\.npz", fn.split("/")[-1]); seed, src, tgt = int(m[1]), m[2], m[3]
    e = np.load(fn, allow_pickle=True); M = np.load(f"reports/outline_table/s{seed}_{src}_{tgt}.npz", allow_pickle=True); ef = M["ef"].astype(float); k = (ef < 40) | (ef >= 50); y = ef < 40
    ok = k & ~np.isnan(M["fac_given"]) & ~np.isnan(M["fac_bp"]) & ~np.isnan(M["fac_seg"]) & ~np.isnan(M["h_given"]) & ~np.isnan(M["h_bp"]) & ~np.isnan(M["h_seg"]) & ~np.isnan(e["fac_bp"]) & ~np.isnan(e["h_bp"])
    grp = M["group"]
    for name, fac, h, segf, gate in (("human train + test", M["fac_given"], M["h_given"], M["segf"], float(M["gate"])), ("human train, BiomedParse test", M["fac_bp"], M["h_bp"], M["segf"], float(M["gate"])), ("BiomedParse train + test", e["fac_bp"], e["h_bp"], e["segf"], float(e["gate"]))):
        sc, ee = S(fac, segf, h, gate, ok), ef[ok]
        if tgt == "acdc":  # patient means
            t = pd.DataFrame(dict(s=sc, e=ee, g=grp[ok])).groupby("g").mean(); sc, ee = t.s.values, t.e.values
        kk = (ee < 40) | (ee >= 50)
        if kk.sum() < 5 or len(set(ee[kk] < 40)) < 2:
            continue
        rows.append(dict(seed=seed, source=src, target=tgt, setting=name, auroc=roc_auc_score(ee[kk] < 40, sc[kk]), n=int(ok.sum())))
d = pd.DataFrame(rows); d.to_csv("reports/outline_table_bp/e2e_table.csv", index=False)
order = ["human train + test", "human train, BiomedParse test", "BiomedParse train + test"]
g = d.groupby(["source", "target", "setting"]).auroc.agg(["mean", "std", "count"]).round(3); print(g.to_string())
c = d.groupby(["setting", "seed"]).auroc.mean().groupby("setting").agg(["mean", "std", "count"]).loc[order]; c["rel_to_human_%"] = 100 * (c["mean"] / c.loc[order[0], "mean"] - 1); print(c.round(3).to_string())
