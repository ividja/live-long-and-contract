"""Assemble the SOURCE x TARGET generalisation matrices (TEST splits; EF<40 vs >=50 AUROC) -> reports/MATRIX_TABLE.md. Usage: python -m scripts.make_matrix_table"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

M = Path("reports/phase4/matrix"); DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]; NAME = {"adult": "EchoNet adult A4C", "ped_a4c": "EchoNet-Ped A4C", "ped_psax": "EchoNet-Ped PSAX", "camus": "CAMUS A4C", "acdc": "ACDC cine MRI"}; FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
rng = np.random.default_rng(0)
def auc_ci(y, s, g, n=500):
    ok = ~np.isnan(s); y, s, g = y[ok], s[ok], np.asarray(g)[ok]; a = roc_auc_score(y, s); ug = np.unique(g); bs = []
    for _ in range(n):
        gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero(g == q)[0] for q in gg])
        if y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], s[j]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(ok.sum()), int(y[ok].sum())
def sup_cell(s, t):
    f = M / f"sup_{s}_{t}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f); e = d.ef.values.astype(float); k = (e < 40) | (e >= 50); return auc_ci((e < 40)[k], -d.pred.values.astype(float)[k], d.group.values[k])
def ours_cell(s, t, method):
    f = M / f"ours_{s}_auroc.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f); r = d[(d.target == t) & (d.method == method)]
    return None if r.empty else (r.auroc.iloc[0], r.lo.iloc[0], r.hi.iloc[0], int(r.n.iloc[0]), int(r.n_abn.iloc[0]), bool(r.readout.iloc[0]))
def lf_cell(s, t):
    f = M / f"lf_{s}_auroc.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f); r = d[(d.target == t) & (d.method == "fused")]
    return None if r.empty else (r.auroc.iloc[0], r.lo.iloc[0], r.hi.iloc[0], int(r.n.iloc[0]), int(r.n_abn.iloc[0]), FAM[s] == FAM[t])
methods = {"Supervised R(2+1)D-18 (EF labels; Kinetics init; adult = released EchoNet checkpoint)": lambda s, t: sup_cell(s, t), "Ours, supervised-level (ES-outline + EF-only trackers + EF readout)": lambda s, t: ours_cell(s, t, "supervised_level"),
           "Ours, weakly supervised (EF-only tracker + EF readout)": lambda s, t: ours_cell(s, t, "weak"),
           "Ours, label-free (heads + circuits fused; trained on NORMAL hearts only, EF >= 50% / ACDC NOR group; all 25 cells, cross-view cells marked †)": lambda s, t: lf_cell(s, t)}
L = ["# Source x target generalisation matrices (official TEST splits)", "", "AUROC [95% patient-cluster CI] for EF<40 vs EF>=50. Rows = dataset the method is TRAINED on, columns = dataset it is TESTED on; the diagonal is in-domain. "
     "Supervised = R(2+1)D-18 initialised from Kinetics-400 only (no echo/MRI pretraining), trained with EF labels on the row's training split, no outline needed; for the adult row it is the released EchoNet-Dynamic checkpoint. "
     "Ours = trackers + EF readout trained on the row's training split; every cell uses the TARGET's human ED outline (the supervised model needs none). Cells marked † are cross-view cells (A4C <-> short-axis): the readout does not apply, the tracked ratio of the respective tracker is used. "
     "ACDC: mean over a patient's mid-ventricular slices, EF from the human 3D masks (48 patients, 18 with EF<40); CAMUS: 34 patients (15 abnormal).", ""]
vals = {}
for mn, fn in methods.items():
    L += [f"## {mn}", "", "| Trained on \\ Tested on | " + " | ".join(NAME[t] for t in DS) + " | mean off-diagonal |", "| --- | " + " | ".join("---" for _ in DS) + " | --- |"]
    for s in DS:
        cells, off = [], []
        for t in DS:
            c = fn(s, t)
            if c is None:
                cells.append("pending"); continue
            txt = f"{c[0]:.3f} [{c[1]:.2f}, {c[2]:.2f}]" + ("" if (len(c) < 6 or c[5] or FAM[s] == FAM[t]) else " †"); txt = f"**{txt}**" if s == t else txt; cells.append(txt); vals[(mn, s, t)] = c[0]
            if s != t:
                off.append(c[0])
        L.append(f"| **{NAME[s]}** | " + " | ".join(cells) + f" | {np.mean(off):.3f} |" if len(off) == 4 else f"| **{NAME[s]}** | " + " | ".join(cells) + (f" | {np.mean(off):.3f} (same view only) |" if off and mn.startswith("Ours, label-free") else " | pending |"))
    L.append("")
# summary: per source, in-domain / generalisation / same-view generalisation, per method
L += ["## Summary: which method is best when trained on a dataset, and how well it generalises", "", "In-domain = diagonal; Generalisation = mean over the four other datasets; Same-view = mean over the other datasets of the same view family (A4C: adult, ped A4C, CAMUS; short-axis: ped PSAX, ACDC); Worst = lowest off-diagonal cell.", "",
      "| Trained on | Method | In-domain | Generalisation (mean of 4) | Same-view mean | Worst target |", "| --- | --- | --- | --- | --- | --- |"]
short = {k: ("Supervised" if k.startswith("Supervised") else "Ours supervised-level" if "supervised-level" in k else "Ours label-free" if "label-free" in k else "Ours weakly supervised") for k in methods}
for s in DS:
    best = None
    for mn in methods:
        row = {t: vals.get((mn, s, t)) for t in DS}
        if any(v is None for v in row.values()):
            L.append(f"| {NAME[s]} | {short[mn]} | pending | pending | pending | pending |"); continue
        off = {t: v for t, v in row.items() if t != s}; same = [v for t, v in off.items() if FAM[t] == FAM[s]]; worst = min(off, key=off.get)
        L.append(f"| {NAME[s]} | {short[mn]} | {row[s]:.3f} | {np.mean(list(off.values())):.3f} | {np.mean(same):.3f} | {off[worst]:.3f} ({NAME[worst]}) |")
Path("reports/MATRIX_TABLE.md").write_text("\n".join(L)); print("\n".join(L))
