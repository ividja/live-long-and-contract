"""Aggregates reports/phase2/{adult,psax}_results.csv into fig and table. Run: python -m scripts.make_phase2_report"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/phase2")
d = pd.concat([pd.read_csv(OUT / f"{n}_results.csv") for n in ("adult", "psax", "adultR", "adultRT", "psaxR")])
COL = {"independent": "#4C78A8", "shared": "#54A24B", "grown": "#E08A2E", "reduced_deformation": "#7F7F7F", "tracked_cavity_ratio": "#B279A2"}
sets = [("adultR_val", "Adult A4C val | refined tracker (current)"), ("pedA4CR_transfer", "Pediatric A4C transfer | refined tracker (current)"), ("psaxR_val", "Pediatric PSAX val | refined tracker (current)"),
        ("adult_val", "Adult A4C val | old tracker"), ("ped_a4c_transfer", "Pediatric A4C transfer | old tracker"), ("psax_val", "Pediatric PSAX val | old tracker")]
fig, axs = plt.subplots(2, 3, figsize=(15, 7.4), sharey=True); ax = axs.ravel()
for a, (ev, title) in zip(ax, sets):
    x = d[d["eval"] == ev]
    for m, c in COL.items():
        g = x[x.method == m]
        fr = sorted(g.frac.unique()); mu = [g[g.frac == f].auroc_q.mean() for f in fr]
        a.plot(fr, mu, "-o", c=c, label=m.replace("_", " "), ms=4)
        a.scatter(np.repeat(fr, 3) * (1 + 0.03 * list(COL).index(m)), [v for f in fr for v in g[g.frac == f].auroc_q], c=c, s=8, alpha=.5)
    a.axhline(.5, ls="--", c="gray", lw=.8); a.set_ylim(.3, 1.0); a.set_xscale("log"); a.set_xticks([.1, .25, .5, 1]); a.set_xticklabels(["10%", "25%", "50%", "100%"])
    a.set_title(title, fontsize=9); a.set_xlabel("fraction of normal training patients")
ax[0].set_ylabel("AUROC, EF<40% vs EF>=50%"); ax[3].set_ylabel("AUROC, EF<40% vs EF>=50%"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT / "fig_phase2_auroc.png", dpi=150)

rows = []
for ev, _ in sets:
    for m in COL:
        for col in ("auroc_q", "auroc_rec"):
            g = d[(d["eval"] == ev) & (d.method == m)]
            if g[col].isna().all():
                continue
            for f in sorted(g.frac.unique()):
                v = g[g.frac == f][col]
                rows.append(dict(eval=ev, method=m, score=col, frac=f, mean=v.mean(), std=v.std(), min=v.min(), max=v.max(), n_circuits=g[g.frac == f].n_circuits.mean()))
t = pd.DataFrame(rows); t.to_csv(OUT / "summary.csv", index=False)
print(t[t.score == "auroc_q"].pivot_table(index=["eval", "method"], columns="frac", values="mean").round(3).to_string())
print(t[t.score == "auroc_q"].pivot_table(index=["eval", "method"], columns="frac", values="std").round(3).to_string())
