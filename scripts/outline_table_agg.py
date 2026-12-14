"""Aggregate reports/outline_table/*.npz (all 25 source x target cells, 5 seeds, 3 outline sources) into reports/outline_table/outline_table.csv: Dice vs the human ED outline and AUROC of the full method (EF<40 vs >=50; ACDC: patient means), on the windows where every outline source gave an outline. Usage: python -m scripts.outline_table_agg"""
import glob
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); rows = []
for f in sorted(glob.glob("reports/outline_table/s*_*.npz")):
    m = re.match(r"reports/outline_table/s(\d)_(adult|ped_a4c|camus|ped_psax|acdc)_(adult|ped_a4c|camus|ped_psax|acdc)\.npz", f); seed, src, tgt = int(m[1]), m[2], m[3]
    d = np.load(f, allow_pickle=True); ef = d["ef"].astype(float); gate = float(d["gate"]); human = ~np.isnan(d["fac_given"]); grp = d["group"]
    common = ~np.isnan(d["fac_bp"]) & ~np.isnan(d["h_bp"]) & ~np.isnan(d["fac_seg"]) & ~np.isnan(d["h_seg"]) & ~np.isnan(d["fac_given"])  # same windows in every row
    for b in ("given", "seg", "bp"):
        ok = common; a = zs(d["fac_" + b][ok]); s_ = zs(-d["segf"][ok]); s_ = np.where(np.isnan(s_), 0, s_); hh = zs(d["h_" + b][ok]); S = a + gate * s_ + hh; e = ef[ok]
        if tgt == "acdc":
            t = pd.DataFrame(dict(S=S, ef=e, g=grp[ok])).groupby("g").mean(); S, e = t.S.values, t.ef.values
        k = (e < 40) | (e >= 50)
        rows.append(dict(seed=seed, source=src, target=tgt, outline=b, dice=1.0 if b == "given" else float(np.nanmean(d["dice_" + b][human])), auroc=float(roc_auc_score(e[k] < 40, S[k])), n=int(common.sum()), n_all=int(human.sum()), fail=int((human & ~common).sum())))
df = pd.DataFrame(rows); df.to_csv("reports/outline_table/outline_table.csv", index=False)
if __name__ == "__main__":
    g = df.groupby(["source", "target", "outline"]).agg(dice=("dice", "mean"), auroc=("auroc", "mean"), sd=("auroc", "std"), n=("seed", "count"), fail=("fail", "mean"), n_all=("n_all", "first")); print(g.round(3).to_string())
