"""HMC-QU result as a figure (was Table 3): regional and patient AUROC, mean and sd over five seeds; panel (c): sensitivity of the two-sided flag to the distance (Mahalanobis vs Wasserstein / optimal transport) on the ACDC and adult echo TEST sets (reports/improve2/*_wasserstein_test*.csv). Usage: python -m scripts.paper_hmcqu_fig -> paper/figures/fig_hmcqu.{pdf,png}"""
import json

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, RED, NAVY, GRID = "#1f4e9e", "#c8202f", "#1c2b4a", "#e6e3da"
H = json.load(open("paper/tables/hmcqu.json"))
rows = [("Ours: heads, 6 wedges", "Heads $\\mathit{(Ours)}$", RED), ("Ours: segmenter area", "Segmenter area $\\mathit{(Ours)}$", RED),
        ("EchoNet R(2+1)D-18, zero-shot EF (fixed checkpoint)", "EchoNet, EF-supervised$^\\dagger$", BLUE), ("EchoNet R(2+1)D-18, fine-tuned (CV)", "EchoNet, fine-tuned", BLUE),
        ("Position prior (labels of other folds)", "Position prior", "#8a8a84")]  # fewer models for clarity; the 12-wedge heads and the logistic regression are in the text
NOBAR = {"regional": {"Ours: segmenter area", "EchoNet R(2+1)D-18, zero-shot EF (fixed checkpoint)"}, "patient": {"Position prior (labels of other folds)"}}  # one score per recording: cannot localise; the prior has no patient-level signal
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.metrics import roc_auc_score as AUC

fig = plt.figure(figsize=(5.4, 2.6)); W_, H_ = 5.4, 2.6; box = lambda x0, w: [x0 / W_, 0.42 / H_, w / W_, 1.6 / H_]  # explicit axes in inches: a | (labels of b) | b
from matplotlib.lines import Line2D
ax = fig.add_axes(box(0.5, 2.35)); ax.set_xlim(0.44, 1.0); ax.set_ylim(0.44, 0.76)
pts = [("Ours: heads, 6 wedges", "Heads $\\mathit{(Ours)}$", RED, "o", True, (0, 0.016), "center", "bottom"), ("Ours: segmenter area", "Segmenter area $\\mathit{(Ours)}$", RED, "o", True, (0, -0.016), "center", "top"),
       ("EchoNet R(2+1)D-18, zero-shot EF (fixed checkpoint)", "EchoNet, EF-supervised$^\\dagger$", BLUE, "s", True, (0.0, 0.016), "center", "bottom"), ("EchoNet R(2+1)D-18, fine-tuned (CV)", "EchoNet, fine-tuned", BLUE, "s", False, (-0.02, 0.0), "right", "center"),
       ("Position prior (labels of other folds)", "Position prior", "#8a8a84", "D", False, (0.012, -0.016), "left", "top")]
ax.axvline(0.5, color="#b8b8b0", lw=0.7, ls=(0, (3, 2))); ax.axhline(0.5, color="#b8b8b0", lw=0.7, ls=(0, (3, 2)))
for k, lab, c, mk, filled, (dx, dy), ha, va in pts:
    xp, sx = H[k]["patient"]["mean"], H[k]["patient"]["sd"]; yr, sy = H[k]["regional"]["mean"], H[k]["regional"]["sd"]
    ax.errorbar(xp, yr, xerr=sx, yerr=sy, fmt=mk, ms=6.5, mfc=c if filled else "white", mec=c, mew=1.4, color=c, ecolor=c, elinewidth=0.8, capsize=1.5, zorder=3)
    ax.text(xp + dx, yr + dy, lab, ha=ha, va=va, fontsize=6.4, color=NAVY)
ax.set_xlabel("Patient AUROC (any infarct?)", fontsize=6.6, color=NAVY); ax.set_ylabel("Regional AUROC (which segment?)", fontsize=6.6, color=NAVY)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_yticks([0.5, 0.6, 0.7]); ax.tick_params(labelsize=6.0, length=2.5, width=0.5)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="#555", mec="#555", ms=5, label="Source $\\neq$ target (zero-shot)"), Line2D([], [], marker="o", ls="", mfc="white", mec="#555", mew=1.2, ms=5, label="Source = target (HMC-QU)")], fontsize=5.8, frameon=False, loc="upper right", handletextpad=0.2, borderaxespad=0.1)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_title("Localisation vs. Detection", fontsize=6.6, loc="left", color=NAVY, fontweight="bold", pad=3); ax.text(-0.27, 1.14, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY, va="bottom")
# ---- (c) distance of the two-sided flag: ACDC test (5 seeds) and adult echo test (bootstrap sd over videos)
METH = [("maha", "Mahalanobis"), ("eucl", "Euclidean"), ("w1_sum", "Wasserstein-1"), ("w2_sum", "Wasserstein-2"), ("ot2d", "Optimal transport"), ("bures", "Gaussian Wasser.")]
D = pd.read_csv("reports/improve2/acdc_flag_wasserstein_test_seeds.csv"); tr = np.load("reports/phase3/ring/adult_train.npz", allow_pickle=True); te = np.load("reports/phase3/ring/adult_test.npz", allow_pickle=True)
IXd = [f"{n}_k{k}" for k in (4, 7, 10) for n in ("absdiv", "absJ1", "mag", "grad", "logJ", "int_mean", "int_std", "int_d")].index("absdiv_k7")
Xr = np.c_[tr["fac"], tr["F"][:, IXd]]; Xr = Xr[np.isfinite(Xr).all(1)]; Xv = np.c_[te["fac"], te["F"][:, IXd]]; ef = te["ef"].astype(float); okv = np.isfinite(Xv).all(1); Xv, ef = Xv[okv], ef[okv]
mu, sd = Xr.mean(0), Xr.std(0) + 1e-9; Zr, Zv = (Xr - mu) / sd, (Xv - mu) / sd; C = np.cov(Zr.T) * 0.7 + 0.3 * np.eye(2)
SE = {"maha": np.einsum("ij,ij->i", Zv @ np.linalg.inv(C), Zv), "eucl": (Zv ** 2).sum(1), "w1_sum": np.abs(Zv[:, None, :] - Zr[None]).mean(1).sum(1), "w2_sum": np.sqrt(((Zv[:, None, :] - Zr[None]) ** 2).mean(1).sum(1))}
SE["ot2d"] = SE["eucl"]; SE["bures"] = SE["eucl"]  # one point per video: transport to the reference cloud / Gaussian is a monotone function of the Euclidean distance
k = (ef < 40) | (ef >= 50); yl = (ef < 40)[k]; brng = np.random.default_rng(0); idxs = [brng.integers(0, k.sum(), k.sum()) for _ in range(300)]
ax = fig.add_axes(box(4.05, 0.9)); yy = np.arange(len(METH))[::-1]; wd = 0.36
ax.text(-1.05, 1.14, "b", transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY, va="bottom"); ax.set_title("Mahalanobis vs. Transport\nDistances (AUROC)", fontsize=6.6, loc="left", color=NAVY, fontweight="bold", pad=3)
for key, lab_, col, off in (("All", "MR (ACDC)", "#046a38", wd / 2), ("echo", "US (EchoNet)", "#e09a00", -wd / 2)):
    if key == "echo":
        v = [AUC(yl, SE[m_][k]) for m_, _ in METH]; e = [np.std([AUC(yl[i], SE[m_][k][i]) for i in idxs]) for m_, _ in METH]
    else:
        v = [D[f"{m_}|{key}"].mean() for m_, _ in METH]; e = [D[f"{m_}|{key}"].std(ddof=1) for m_, _ in METH]
    ax.barh(yy + off, np.array(v) - 0.5, left=0.5, height=wd, color=col, xerr=e, error_kw=dict(lw=0.6, capsize=1.2, ecolor=NAVY), label=lab_)
    for yi, vi, ei in zip(yy + off, v, e):
        ax.text(vi + ei + 0.008, yi, f"{vi:.2f}"[1:], va="center", fontsize=4.8, color=NAVY)
ax.set_xlim(0.5, 1.0); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=5.8); ax.set_yticks(yy); ax.set_yticklabels([l.replace("\n", " ") for _, l in METH], fontsize=5.6)
ax.legend(frameon=False, fontsize=5.2, loc="upper center", ncol=2, handlelength=1.0, columnspacing=0.8, bbox_to_anchor=(0.45, -0.17)); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=2.5, width=0.5)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.savefig("paper/figures/fig_hmcqu.pdf", bbox_inches="tight"); fig.savefig("paper/figures/fig_hmcqu.png", dpi=200, bbox_inches="tight")
