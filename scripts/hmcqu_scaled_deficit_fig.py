"""Wedge deficit colours scaled by a recording-level anomaly weight, so that a recording without infarct shows (almost) no deficit. Weight w = anomaly percentile of the segmenter's area change (low contraction = anomalous) over all HMC-QU recordings: label-free, an existing score of the paper (patient AUROC 0.81 here).
Row 1: colour relative to the recording's mean (current figure: some wedge is always shown). Row 2: the same relative deficit x w. Same recordings as the paper's qualitative figure (4 with infarct, 2 without; fixed-seed draw). Wedge scores = 5-seed mean of the wedge head with the PEAK-break readout (reports/hmcqu/seeds, heads6_peak).
Usage: .venv/bin/python -m scripts.hmcqu_scaled_deficit_fig -> reports/hmcqu/scaled_deficit_peak.png"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

GOLD, NAVY = "#e09a00", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"])
M = np.load("reports/hmcqu/headmap_maps_all.npz"); maps, foot, A, L = M["maps"], M["foot"].astype(np.float32), M["A"], M["L"].astype(int); n = len(L)
W = np.load("data/cache/hmcqu_windows.npz"); win = W["win"]
Hp = np.mean([np.load(f"reports/hmcqu/seeds/s{s_}.npz")["heads6_peak"] for s_ in range(5)], 0); S = np.zeros((n, 6))  # peak-readout wedge scores (label order) -> wedge order
for r_ in range(n): S[r_, A[r_]] = Hp[r_]
sr = np.mean([np.load(f"reports/hmcqu/seeds/s{s}.npz")["seg_ratio"] for s in range(5)], 0); w_all = 1 - np.argsort(np.argsort(sr)) / (n - 1)  # anomaly percentile
rng = np.random.default_rng(3); mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)) + list(rng.choice(ctl, 2, replace=False))


def shade(ax, img, ft, s, scale):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); r = s - s.mean(); r = np.clip(r / (np.abs(r).max() + 1e-9), 0, 1) * scale; lab = ft.argmax(0); inside = ft.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    for w_ in range(6):
        sl = inside & (lab == w_); rgba[sl] = CM(0.15 + 0.85 * r[w_]) if r[w_] > 0.02 else (1, 1, 1, 0); rgba[sl, 3] = 0.62 * min(1, 0.25 + r[w_]) if r[w_] > 0.02 else 0
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


fig, axs = plt.subplots(2, 6, figsize=(7.4, 3.4)); fig.subplots_adjust(left=0.03, right=0.995, top=0.86, bottom=0.02, wspace=0.03, hspace=0.18)
for k, r in enumerate(sel):
    img = np.asarray(win[r])[-1]; ft = foot[r]; lab = L[r]
    for row, scale in ((0, 1.0), (1, w_all[r])):
        ax = axs[row, k]; shade(ax, img, ft, S[r], scale)
        for j in range(6):
            if lab[j]: ax.contour(ft[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.3)
    axs[0, k].set_title(("MI, %d of 6 segments" % lab.sum()) if lab.sum() else "no infarct", fontsize=6.0, color=NAVY, pad=2); axs[1, k].set_xlabel(f"w = {w_all[r]:.2f}", fontsize=6.0, color=NAVY, labelpad=1)
axs[0, 0].set_ylabel("relative", fontsize=6.4, color=NAVY); axs[1, 0].set_ylabel("scaled by w", fontsize=6.4, color=NAVY)
fig.suptitle("Wedge deficit, relative (top) and scaled by the recording's anomaly weight w (bottom); gold: expert infarct", fontsize=6.8, color=NAVY)
fig.savefig("reports/hmcqu/scaled_deficit_peak.png", dpi=220, bbox_inches="tight"); print("written", [(int(r), int(L[r].sum()), round(float(w_all[r]), 2)) for r in sel])
