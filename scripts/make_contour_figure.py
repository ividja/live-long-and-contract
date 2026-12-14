"""fig14: contour-displacement profiles (src/metrics/contour_disp.py, scripts/contour_extract.py) on HMC-QU. Usage: python -m scripts.make_contour_figure -> reports/figures/fig14_contour_displacement.png|pdf"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan
tr = np.load("data/cache/contour_adult_train.npz"); hm = np.load("data/cache/contour_hmcqu.npz"); f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); L = f["labels"][f["ok"]]; n = len(L); ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; C0 = json.load(open("reports/hmcqu/regional.json")); prof = "normal_in"


def tmpl(P):
    X = P[np.isfinite(P).all(1)]; X = X / X.mean(1, keepdims=True); return gaussian_filter1d(np.median(X, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(X - np.median(X, 0)), 0), 2) + 1e-6


def seg(P, mu, sd):
    Q = P / np.nanmean(P, 1, keepdims=True); z = (mu[None] - Q) / sd[None]; idx = np.minimum((np.linspace(0, 1, P.shape[1]) * 6).astype(int), 5); return np.stack([z[:, idx == j].mean(1) for j in range(6)], 1)


mu, sd = tmpl(tr[prof]); S = seg(hm[prof], mu, sd); rel = S - S.mean(1, keepdims=True); M = np.array([[auc(L[:, k], rel[:, j]) for k in range(6)] for j in range(6)]); sub = np.nonzero(ef >= 50)[0]; ours = (auc(L.ravel(), rel.ravel()), auc(L[sub].ravel(), rel[sub].ravel()))
INK, INK2, MUTED, GRID, SURF, NEUTRAL = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb", "#f0efec"; CMAP = LinearSegmentedColormap.from_list("d", ["#a82a2a", "#e34948", "#f3b9b7", NEUTRAL, "#9ec5f4", "#256abf", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig = plt.figure(figsize=(18, 5.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.15, 0.95], wspace=.62)
ax = fig.add_subplot(gs[0]); s = np.linspace(0, 1, 120); mi = L.any(1); P = hm[prof]; Xn = tr[prof][np.isfinite(tr[prof]).all(1)]; q1, q3 = np.percentile(Xn, [25, 75], 0)
ax.fill_between(s, gaussian_filter1d(q1, 2), gaussian_filter1d(q3, 2), color="#1baf7a", alpha=.2, lw=0, label="adult normals (IQR)"); ax.plot(s, gaussian_filter1d(np.median(Xn, 0), 2), color="#1baf7a", lw=2, label="adult normals (median)")
ax.plot(s, gaussian_filter1d(np.nanmean(P[~mi], 0), 2), color="#2a78d6", lw=2, label="HMC-QU non-MI (mean)"); ax.plot(s, gaussian_filter1d(np.nanmean(P[mi], 0), 2), color="#eb6834", lw=2, label="HMC-QU MI (mean)")
for j, nm in enumerate(["SEG3", "SEG9", "SEG14", "SEG16", "SEG12", "SEG6"]):
    ax.axvline(j / 6, color=GRID, lw=.8); ax.text((j + .5) / 6, 0.02, nm, ha="center", va="bottom", fontsize=7.5, color=INK2, transform=ax.get_xaxis_transform())
ax.set_xlabel("arc length along the endocardial contour (left base → apex → right base)"); ax.set_ylabel("inward displacement at ES (px)"); ax.set_title("A  Displacement profile along the contour", loc="left", fontsize=10, fontweight="bold", pad=10); ax.legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2, bbox_to_anchor=(.5, -.16)); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[1]); g = lambda k: (C0["all"][k]["regional"], C0["EF>=50"][k]["regional"])
rows = [("label-free fused score (existing)", g("fused (adult-trained, existing)"), "#1baf7a"), ("regional normality model", g("regional_deficit"), "#6fd1ad"), ("contour displacement + template\n(ours, label-free)", ours, "#0d7a55"), ("EchoNet (Ouyang) fine-tuned (CV)", g("EchoNet fine-tuned (CV)"), "#2a78d6"), ("logreg on tracker features (CV)", g("supervised logreg on tracker features (CV)"), "#8fb8ea")]
for i, (nm, (a, b), c) in enumerate(rows):
    ax.barh(i - .2, a, height=.36, color=c); ax.barh(i + .2, b, height=.36, color=c, alpha=.55, hatch="//", edgecolor=SURF); ax.text(a + .004, i - .2, f"{a:.2f}", va="center", fontsize=7.8); ax.text(b + .004, i + .2, f"{b:.2f}", va="center", fontsize=7.8)
ax.axvline(.5, color=MUTED, lw=1); ax.set_xlim(.45, .75); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.8); ax.set_ylim(len(rows) - .4, -.6); ax.set_xlabel("regional-only AUROC (solid: all 160, hatched: EF ≥ 50 subset)"); ax.set_title("B  Regional localisation", loc="left", fontsize=10, fontweight="bold", pad=10); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[2]); ax.set_xlim(-.5, 5.5); ax.set_ylim(5.5, -.5)
for i in range(6):
    for j in range(6):
        c = CMAP(M[i, j]); lum = .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=c, edgecolor=SURF, lw=2)); ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=INK if lum > .42 else "#fff", fontweight="bold" if i == j else "normal")
for k in range(6):
    ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, edgecolor=INK, lw=1.6))
ax.set_xticks(range(6)); ax.set_xticklabels(["SEG3", "SEG9", "SEG14", "SEG16", "SEG12", "SEG6"], fontsize=7.5); ax.set_yticks(range(6)); ax.set_yticklabels(["arc 1/6", "2/6", "3/6", "4/6", "5/6", "6/6"], fontsize=7.5); ax.xaxis.tick_top(); ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_ylabel("contour sixth (left base → right base)"); ax.set_title("C  Contour sixth × label (centred AUROC)", loc="left", fontsize=10, fontweight="bold", pad=32)
fig.suptitle("HMC-QU: label-free contour-displacement profiles localise wall-motion abnormality better than our earlier label-free scores", x=0.06, ha="left", y=1.04, fontsize=11.5, fontweight="bold")
fig.savefig("reports/figures/fig14_contour_displacement.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig14_contour_displacement.pdf", bbox_inches="tight")
