"""Method v2 + Noether heads over the 25 source x target TEST cells. Usage: python -m scripts.v2plus_cells
Fused score (weights frozen on adult VAL only, reports/METHOD_V2.md): z(tracker area change) + gate * z(ED-trained segmenter) + 1.0 * z(Noether heads, retrained on the v2 tracker, chained fields) + 0.0 * z(Penrose circuits) [circuits lowered the adult-VAL AUROC (0.960 -> 0.937 at weight 1) with chained and with 20-step refined features]. gate = 1 iff the segmenter's train ED-Dice vs the given outline >= 0.85.
z-scores per cell over its test windows (as every cell so far). Output reports/phase3/v2hc/v2plus_cells.csv"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; TAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}; NEW = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
gate = pd.read_csv("reports/phase3/segED/gate_own.csv").set_index(["source", "target"]).train_ED_dice; M = pd.read_csv("reports/figures/matrix_long.csv"); sup = M[M.method == "Supervised"].set_index(["source", "target"]).auroc; supl = M[M.method == "Ours, supervised-level"].set_index(["source", "target"]).auroc; lf = M[M.method == "Ours, label-free (heads + circuits)"].set_index(["source", "target"]).auroc
zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9)


def auc(s, ef, g, tgt):
    ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=g[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(roc_auc_score(df.ef[k] < 40, df.s[k]))


rows = []
for s in DS:
    for t in DS:
        tr = np.load(f"reports/phase3/ratio_matrix/fac_{NEW[s]}_r0_{t}.npz", allow_pickle=True); sg = np.load(f"reports/phase3/segED/v2_{TAG[s]}_{t}.npz", allow_pickle=True); hc = np.load(f"reports/phase3/v2hc/{s}_{t}.npz", allow_pickle=True); ef = tr["ef"].astype(float); g = tr["group"]
        a = zs(-tr["fac"]); b = zs(-sg["fac_min"]); b = np.where(np.isnan(b), 0, b); h = zs(hc["heads"]); h = np.where(np.isnan(h), 0, h); on = float(gate[(s, t)] >= 0.85)
        rows.append(dict(source=s, target=t, gate_on=int(on), tracker=auc(a, ef, g, t), heads=auc(h, ef, g, t), tracker_plus_heads=auc(a + h, ef, g, t), v2=auc(a + on * b, ef, g, t), v2_plus_heads=auc(a + on * b + h, ef, g, t), old_labelfree=lf[(s, t)], supervised=sup[(s, t)], sup_level=supl[(s, t)], kind="in-domain" if s == t else ("same-view" if FAM[s] == FAM[t] else "cross-view")))
d = pd.DataFrame(rows); d.to_csv("reports/phase3/v2hc/v2plus_cells.csv", index=False); cols = ["tracker", "heads", "tracker_plus_heads", "v2", "v2_plus_heads", "old_labelfree", "supervised", "sup_level"]
print(d.pivot(index="source", columns="target", values="v2_plus_heads").round(2)); print(d.groupby("kind")[cols].mean().round(3).T); print("overall", d[cols].mean().round(3).to_dict()); print("v2+heads better than v2 in", int((d.v2_plus_heads > d.v2 + 1e-9).sum()), "cells, worse in", int((d.v2_plus_heads < d.v2 - 1e-9).sum()))
