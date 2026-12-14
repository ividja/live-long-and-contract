"""HMC-QU figure: do our segment predictions align with the segment labels? Usage: python -m scripts.make_hmcqu_figure -> reports/figures/fig11_hmcqu_alignment.png|pdf (from reports/hmcqu/results_r100.json)"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

r = json.load(open("reports/hmcqu/results_r100.json")); M = r["methods"]; DOM = json.load(open("reports/hmcqu/domain_heads_results.json"))["HMC-QU-normals: fused (heads + circuits retrained)"]; INK, INK2, MUTED, GRID, SURF, NEUTRAL = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb", "#f0efec"
CMAP = LinearSegmentedColormap.from_list("div", ["#a82a2a", "#e34948", "#f3b9b7", NEUTRAL, "#9ec5f4", "#256abf", "#0d366b"]); BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
LAB = ["SEG3\nbasal\nseptal", "SEG9\nmid\nseptal", "SEG14\napical\nseptal", "SEG16\napical\nlateral", "SEG12\nmid\nlateral", "SEG6\nbasal\nlateral"]; ROW = ["basal septal", "mid septal", "apical septal", "apical lateral", "mid lateral", "basal lateral"]
fig = plt.figure(figsize=(20, 6)); gs = fig.add_gridspec(1, 4, width_ratios=[0.8, 1.15, 1.45, 1.0], wspace=.5)
ax = fig.add_subplot(gs[0]); hyp = r["pooled_fused_by_hypothesis"]; names = ["septum R\nbase down", "septum L\nbase down", "septum R\nbase up", "septum L\nbase up"]; v = list(hyp.values()); cols = [GRAY, BLUE, GRAY, GRAY]
ax.bar(range(4), v, color=cols, width=.6); [ax.text(i, x + .005, f"{x:.2f}", ha="center", fontsize=8.5) for i, x in enumerate(v)]; nl = M["fused"]["random_assignment_null_mean_p97.5"]; ax.axhspan(nl[0], nl[1], color=ORANGE, alpha=.25, lw=0); ax.text(3.45, nl[1] + .004, "random\nassignment", color=ORANGE, fontsize=7.5, ha="right", va="bottom")
ax.set_ylim(.5, .74); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7.4); ax.set_ylabel("pooled segment AUROC (label-free fused)"); ax.set_title("A  Which way do our segments map\nto the labels?", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[1]); A = np.array(M["fused"]["alignment_matrix"]); ax.set_xlim(-.5, 5.5); ax.set_ylim(5.5, -.5)
for i in range(6):
    for j in range(6):
        c = CMAP((A[i, j] - .0) / 1.0 * 1.0); lum = .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=c, edgecolor=SURF, lw=2)); ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=INK if lum > .42 else "#fff", fontweight="bold" if i == j else "normal")
for k in range(6):
    ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, edgecolor=INK, lw=1.6))
ax.set_xticks(range(6)); ax.set_xticklabels(LAB, fontsize=6.8); ax.set_yticks(range(6)); ax.set_yticklabels(ROW, fontsize=7.8); ax.xaxis.tick_top(); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; ax.set_ylabel("our segment (geometry-assigned)"); ax.set_title("B  Our segment x label (AUROC, fused)", loc="left", fontsize=10, fontweight="bold", pad=52)
ax = fig.add_subplot(gs[2]); meths = [("fused", "Label-free fused (ours)", AQUA), ("strain_baseline", "Tracker strain baseline", GRAY), ("supervised_logreg_cv", "Supervised logreg on tracker features (CV)", "#8fb8ea"), ("ouyang_finetuned_cv", "EchoNet R(2+1)D (Ouyang) fine-tuned (CV)", BLUE)]; w = .2
for m, (k, lab, c) in enumerate(meths):
    ax.bar(np.arange(6) + (m - 1.5) * w, M[k]["per_label"], w, color=c, label=f"{lab}: pooled {M[k]['pooled_auroc']:.2f}")
ax.axhline(.5, color=MUTED, lw=1); ax.set_ylim(.35, 1.0); ax.set_xticks(range(6)); ax.set_xticklabels(LAB, fontsize=6.8); ax.set_ylabel("AUROC, MI vs non-MI segment"); ax.legend(frameon=False, fontsize=7.2, loc="upper left"); ax.set_title("C  Per label, with baselines", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[3]); P = [("ouyang_zeroshot_EF_global", "EchoNet R(2+1)D (Ouyang),\nzero-shot EF (no HMC-QU training)", BLUE), ("ouyang_finetuned_cv", "EchoNet R(2+1)D (Ouyang),\nfine-tuned (CV)", BLUE), ("supervised_logreg_cv", "Supervised logreg\non tracker features (CV)", "#8fb8ea"), ("strain_baseline", "Tracker strain\nbaseline", GRAY), ("domain", "Label-free fused, trained on\nHMC-QU non-MI recordings (CV)", "#6fd1ad"), ("fused", "Label-free fused, adult-trained\n(zero-shot)", AQUA)]
vals = [DOM["patient"] if k == "domain" else M[k]["patient_any_MI_auroc_mean_over_segments"] for k, _, _ in P]; cis = [DOM["patient_ci"] if k == "domain" else M[k]["patient_ci"] for k, _, _ in P]
for i, ((k, lab, c), v_, ci) in enumerate(zip(P, vals, cis)):
    ax.barh(i, v_, color=c, height=.6, hatch="//" if k == "ouyang_zeroshot_EF_global" else None, edgecolor=SURF); ax.plot(ci, [i, i], color=INK, lw=1.2); ax.text(1.0, i, f"{v_:.2f}", va="center", fontsize=8.5, fontweight="bold")
ax.set_yticks(range(len(P))); ax.set_yticklabels([lab for _, lab, _ in P], fontsize=7.6); ax.set_ylim(len(P) - .4, -.6); ax.set_xlim(.5, 1.07); ax.axvline(.5, color=MUTED, lw=1); ax.set_xlabel("patient-level AUROC, any MI segment (95% CI)"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_title("D  Patient level", loc="left", fontsize=10, fontweight="bold")
fig.suptitle(f"HMC-QU (A4C, n = {r['n_recordings']} recordings, {r['n_MI_patients']} with MI): segment-level alignment of label-free predictions", x=0.06, ha="left", y=1.08, fontsize=12, fontweight="bold")
fig.savefig("reports/figures/fig11_hmcqu_alignment.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig11_hmcqu_alignment.pdf", bbox_inches="tight")
