"""Wedge deficit as an ABSOLUTE z-score against the 200 normal reference windows (peak break, 5-seed mean), drawn only above the fixed threshold z > 1.64 (one-sided 95 % of normal hearts); below it nothing is coloured, so a recording whose wedges stay within the normal range shows no deficit.
Row 1: current display (colour relative to the recording's mean, some wedge is always shown). Row 2: absolute z above 1.64 (colour scale 1.64 -> 4). Same six recordings as the paper's qualitative figure. Needs reports/hmcqu/headmap_qtraj_all.npz and headmap_maps_all.npz.
Usage: .venv/bin/python -m scripts.hmcqu_absolute_deficit_fig -> reports/hmcqu/absolute_deficit.png"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

GOLD, NAVY = "#e09a00", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"]); THR, ZMAX = 1.64, 4.0
Q = np.load("reports/hmcqu/headmap_qtraj_all.npz"); qt, qref = Q["qtraj"], Q["qref"]; M = np.load("reports/hmcqu/headmap_maps_all.npz"); foot, A, L = M["foot"].astype(np.float32), M["A"], M["L"].astype(int); n = len(L)
W = np.load("data/cache/hmcqu_windows.npz"); win = W["win"]
pk = lambda q: np.linalg.norm(q[..., 1:, :] - q[..., :1, :], axis=-1).max(-1)
Z = np.mean([-((pk(qt[s]) - pk(qref[s]).mean(0)) / (pk(qref[s]).std(0) + 1e-6)) for s in range(5)], 0)  # (n,6) wedge order, absolute z (+ = deficit)
rng = np.random.default_rng(3); mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)) + list(rng.choice(ctl, 2, replace=False))


def shade(ax, img, ft, vals, absolute):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); lab = ft.argmax(0); inside = ft.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    if absolute: r = np.clip((vals - THR) / (ZMAX - THR), 0, 1); on = vals > THR
    else: r0 = vals - vals.mean(); r = np.clip(r0 / (np.abs(r0).max() + 1e-9), 0, 1); on = r > 0
    for w_ in range(6):
        sl = inside & (lab == w_)
        if on[w_]: rgba[sl] = CM(0.25 + 0.75 * r[w_]); rgba[sl, 3] = 0.65
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


fig, axs = plt.subplots(2, 6, figsize=(7.4, 3.4)); fig.subplots_adjust(left=0.03, right=0.995, top=0.86, bottom=0.02, wspace=0.03, hspace=0.18)
for k, r in enumerate(sel):
    img = np.asarray(win[r])[-1]; ft = foot[r]; lab = L[r]
    for row, absolute in ((0, False), (1, True)):
        ax = axs[row, k]; shade(ax, img, ft, Z[r], absolute)
        for j in range(6):
            if lab[j]: ax.contour(ft[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.3)
    axs[0, k].set_title(("MI, %d of 6 segments" % lab.sum()) if lab.sum() else "no infarct", fontsize=6.0, color=NAVY, pad=2); axs[1, k].set_xlabel(f"max z = {Z[r].max():.1f}", fontsize=6.0, color=NAVY, labelpad=1)
axs[0, 0].set_ylabel("relative", fontsize=6.4, color=NAVY); axs[1, 0].set_ylabel(f"absolute z > {THR}", fontsize=6.4, color=NAVY)
fig.suptitle("Wedge deficit: relative colour (top) and absolute z against normal hearts, shown only above z = 1.64 (bottom); gold: expert infarct", fontsize=6.6, color=NAVY)
fig.savefig("reports/hmcqu/absolute_deficit.png", dpi=220, bbox_inches="tight"); print("written", [(int(r), int(L[r].sum()), round(float(Z[r].max()), 2), int((Z[r] > THR).sum())) for r in sel])
