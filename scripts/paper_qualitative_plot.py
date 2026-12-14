"""Draw the qualitative figure (paper Fig. 4) from the saved cache reports/hmcqu/fig4_cache.npz (written by scripts.paper_qualitative5 after training; no retraining needed for layout changes).
Usage: .venv/bin/python -m scripts.paper_qualitative_plot [out_stem]  -> paper/figures/fig_qualitative.{png,pdf}"""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as Fn
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

RED, GOLD, BLUE, GREEN, NAVY = "#c8202f", "#e09a00", "#1f4e9e", "#046a38", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"])


def overlay(ax, img, foot, s):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); r = s - s.mean(); r = np.clip(r / (np.abs(r).max() + 1e-9), 0, 1); lab = foot.argmax(0); inside = foot.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    for w_ in range(6):
        sl = inside & (lab == w_); rgba[sl] = CM(0.15 + 0.85 * r[w_]) if r[w_] > 0 else (1, 1, 1, 0); rgba[sl, 3] = 0.62 if r[w_] > 0 else 0
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


def number(ax, foot, order):  # wedge numbers on the frame (same numbers as the rows of the map)
    import matplotlib.patheffects as pe
    for j, w_ in enumerate(order):
        yy, xx = np.nonzero(foot[w_] > .5)
        if len(yy): ax.text(xx.mean(), yy.mean(), str(j + 1), fontsize=5.6, color="white", ha="center", va="center", fontweight="bold", path_effects=[pe.withStroke(linewidth=1.2, foreground=NAVY)])


def scheme(ax, kind):  # drawing of how the six wedges are counted (neutral greys: no colour of the legend)
    from matplotlib.patches import Polygon, Rectangle
    G1, G2, EDGE, TXT = "#f1f1f1", "#d6d6d6", "#555555", "#333333"; ax.set_xlim(-1.0, 1.0); ax.set_ylim(-1.45, 1.5); ax.set_aspect("equal"); ax.axis("off")
    ys = np.linspace(-1.0, 1.0, 80); hw = np.where(ys > -0.4, 0.66 * np.sqrt(np.clip(1 - ((ys + 0.4) / 1.4) ** 2, 0, 1)), 0.66)  # bullet-shaped LV, apex up, narrow towards the apex
    xs = np.r_[-hw, hw[::-1]]; yy = np.r_[ys, ys[::-1]]; shape = Polygon(np.c_[xs, yy], closed=True, fill=False, ec=EDGE, lw=1.0); ax.add_patch(shape)
    def put(patch, n, cx, cy):
        patch.set_clip_path(shape); ax.add_patch(patch); ax.text(cx, cy, str(n), fontsize=7.4, color=TXT, ha="center", va="center", fontweight="bold")
    cut = [-1.0, -0.33, 0.33, 1.05]  # three slabs along the long axis (base -> apex) x two walls: the wedges of the method (segment_masks)
    if kind == "h":  # annotation order: septum left, 1-3 from base to apex, 4-6 from apex to base
        left, right = [1, 2, 3], [6, 5, 4]
    else:  # tracked wedges: 1-3 and 4-6 run apex -> base on the two walls (right and left of the image)
        left, right = [6, 5, 4], [3, 2, 1]
    for a in range(3):
        put(Rectangle((-1, cut[a]), 1, cut[a + 1] - cut[a], fc=G1 if a % 2 == 0 else G2, ec=EDGE, lw=0.5), left[a], -0.33, (cut[a] + cut[a + 1]) / 2 + (-0.12 if a == 2 else 0))
        put(Rectangle((0, cut[a]), 1, cut[a + 1] - cut[a], fc=G2 if a % 2 == 0 else G1, ec=EDGE, lw=0.5), right[a], 0.33, (cut[a] + cut[a + 1]) / 2 + (-0.12 if a == 2 else 0))
    ax.text(0, 1.3, "apex", fontsize=6.0, color=TXT, ha="center", va="center"); ax.text(0, -1.3, "base", fontsize=6.0, color=TXT, ha="center", va="center")
    ax.set_title("HMC-QU Segments" if kind == "h" else "EchoNet Wedges", fontsize=7.0, color=NAVY, pad=1)


def tmap(ax, Z, lab=None):  # temporal break-deficit map: rows = wedges/segments, columns = frames ED..ES
    ax.imshow(np.clip(Z, 0, 3), cmap=CM, vmin=0, vmax=3, aspect="auto", interpolation="nearest", extent=(0.5, Z.shape[1] + 0.5, 5.5, -0.5))
    ax.set_yticks(range(6)); ax.set_yticklabels([str(j + 1) for j in range(6)], fontsize=6.4); ax.set_xticks([1, Z.shape[1]]); ax.set_xticklabels(["ED", "ES"], fontsize=6.4); ax.tick_params(length=2, width=0.5, pad=1)
    for sp in ax.spines.values(): sp.set_linewidth(0.5)
    if lab is None: return
    for j, t_ in enumerate(ax.get_yticklabels()):
        if lab[j]: t_.set_color(GOLD); t_.set_fontweight("bold")
    for j in range(6):
        if lab[j]: ax.add_patch(plt.Rectangle((0.5, j - 0.5), Z.shape[1], 1, fill=False, edgecolor=GOLD, linewidth=1.2))


def draw(stem="paper/figures/fig_qualitative", cache="reports/hmcqu/fig4_cache2.npz"):
    C = np.load(cache); kind, SC, FOOT, OUT, MASK, Zc = C["kind"], C["SC"].astype(np.float32), C["FOOT"].astype(np.float32), C["OUT"], C["MASK"], C["Z"]; info = []; nh = int((kind == "h").sum())
    fig = plt.figure(figsize=(5.6, 3.0)); R = [1, .22, 1, .30]
    gs_ = [fig.add_gridspec(1, 4 * 4 - 1, left=0.04, right=0.995, top=t_, bottom=b_, wspace=0, width_ratios=(R * 4)[:-1]) for t_, b_ in [(0.93, 0.66), (0.60, 0.33)]]
    for k_ in range(len(kind)):
        row, col = (0, k_) if kind[k_] == "h" else (1, k_ - nh); g = gs_[row]; ax = fig.add_subplot(g[0, 4 * col]); S5 = SC[k_]; lab = C["lab"][k_]; Ar = C["Arow"][k_]; overlay(ax, C["img"][k_], FOOT[k_], S5.mean(0)); ar_ = C["img"][k_].shape[0] / C["img"][k_].shape[1]
        if kind[k_] == "h":
            for j in range(6):
                if lab[j]: ax.contour(FOOT[k_][Ar[j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.6)
            if lab.sum() > 0:
                au = [roc_auc_score(lab, S5[s_][Ar]) for s_ in range(len(S5))]; info.append((int(C["idx"][k_]), float(np.mean(au)), float(np.std(au, ddof=1)))); ttl = "Infarct"
            else:
                ttl = "No Infarct"
            ax.set_title(ttl, fontsize=7.0, color=NAVY, pad=2); Zm = Zc[k_].mean(0)[Ar]; labm = lab; nm, yl = "Segment", ""
        else:
            ax.contour(OUT[k_], levels=[.5], colors=[BLUE], linewidths=1.3); ax.contour(MASK[k_], levels=[.5], colors=[GREEN], linewidths=1.0, linestyles="--"); ax.set_title("EF %.0f%%" % C["ef"][k_], fontsize=7.2, color=NAVY, pad=2); Zm = Zc[k_].mean(0); labm = None; nm, yl = "Wedge", ""
        if col == 0: ax.set_ylabel("Target HMC-QU\nZero-Shot" if kind[k_] == "h" else "Target EchoNet\nIn-Domain", fontsize=7.4, color=NAVY, fontweight="bold")
        am = fig.add_subplot(g[0, 4 * col + 2]); tmap(am, Zm, labm); am.set_box_aspect(ar_); am.set_title("Deficit Map", fontsize=7.0, color=NAVY, pad=2)
    for x0_, kd in [(0.04, "h"), (0.22, "e")]: scheme(fig.add_axes([x0_, -0.03, 0.16, 0.30]), kd)
    leg = fig.add_axes([0.42, 0.02, 0.575, 0.22]); leg.axis("off"); leg.set_xlim(0, 1); leg.set_ylim(0, 1)
    leg.imshow(np.linspace(0, 1, 100)[None], extent=(0.10, 0.34, 0.66, 0.84), cmap=CM, aspect="auto"); leg.text(0.09, 0.75, "Low", fontsize=7.0, color=NAVY, va="center", ha="right"); leg.text(0.35, 0.75, "High", fontsize=7.0, color=NAVY, va="center"); leg.text(0.44, 0.75, "Wedge Deficit", fontsize=7.0, color=NAVY, va="center", fontweight="bold")
    for y0, c_, lw, ls, t_ in [(0.46, GOLD, 1.6, "-", "Expert Infarct"), (0.28, BLUE, 1.3, "-", "Tracked ES Outline"), (0.10, GREEN, 1.0, "--", "Segmenter ES Mask")]:
        leg.plot([0.0, 0.07], [y0, y0], color=c_, lw=lw, ls=ls); leg.text(0.10, y0, t_, fontsize=7.0, color=NAVY, va="center")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.03)
    print(info); print("written")


if __name__ == "__main__":
    draw(*sys.argv[1:2])
