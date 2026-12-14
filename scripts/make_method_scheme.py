"""Publication scheme of method v2 + Noether heads: overview (a), tracker (b), Noether-Penrose heads (c), ED-trained segmenter + gate (d), results (e), replication evidence (f). Output reports/figures_v2/v2_fig0_method_scheme.{png,pdf}. Usage: .venv/bin/python -m scripts.make_method_scheme"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.4, "axes.linewidth": 0.6, "pdf.fonttype": 42})
BG = "white"; INK = "#1c2430"; MUT = "#7b7a74"; GRID = "#e6e3da"
TRK, HEAD, SEG, FUS, SUP = "#1f4e9e", "#c8202f", "#046a38", "#1c2b4a", "#1f4e9e"; TRKL, HEADL, SEGL = "#e3ebf7", "#fbe6e4", "#dff0e5"; RED = "#e09a00"; GOLD = "#e09a00"
FH = 4.95; IN = 1 / FH; HD = 2.17 * IN; YD = 0.04 * IN; HA = 1.80 * IN; YA = YD + HD + 0.36 * IN
fig = plt.figure(figsize=(7.4, FH), facecolor=BG)


def panel_letter(ax, t, x=0.0, y=1.0):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def lv(cx=0, cy=0, w=1.0, h=1.0, n=240):
    t = np.linspace(0, 2 * np.pi, n); return np.c_[cx + w * np.sin(t) * (0.62 + 0.38 * (-np.cos(t))), cy + h * np.cos(t)]


def arrow(ax, p, q, c=INK, lw=0.9, ms=7, rad=0.0, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.8, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))



from matplotlib.lines import Line2D


def title(x0, w, ytop, letter, text, color):
    fig.text(x0, ytop + 0.056 * IN, letter, fontsize=10, fontweight="bold", color=INK, va="bottom", ha="left"); fig.text(x0 + 0.022, ytop + 0.063 * IN, text, fontsize=7.8, fontweight="bold", color=INK, va="bottom", ha="left")
    fig.add_artist(Line2D([x0, x0 + w], [ytop + 0.028 * IN, ytop + 0.028 * IN], color=color, lw=1.8, solid_capstyle="round", transform=fig.transFigure))


# =============================== a  overview ===============================
A = fig.add_axes([0.02, YA, 0.96, HA]); A.set_xlim(0, 100); A.set_ylim(-0.8, 26); A.axis("off"); pass
A.text(2.0, 25.4, "No EF / ES Labels", fontsize=6.4, color=MUT, style="italic", va="top", linespacing=1.2)
for i, (x0, lab) in enumerate(((2.0, "ED"), (14.0, "ES"))):
    A.add_patch(FancyBboxPatch((x0, 8.0), 9.0, 9.0, boxstyle="round,pad=0,rounding_size=0.7", fc="#f4f3ee", ec="#9c9a92", lw=0.8, zorder=2))
    sc = 1.0 if i == 0 else 0.66; A.add_patch(Polygon(lv(x0 + 4.5, 12.5, 2.5 * sc, 3.4 * sc), closed=True, fc="#d5d3cb" if i == 0 else "#cfccc2", ec=INK if i == 0 else MUT, lw=1.4 if i == 0 else 0.8, ls="-" if i == 0 else (0, (2, 1.5)), zorder=3))
    A.text(x0 + 4.5, 6.4, lab, fontsize=6.8, color=INK if i == 0 else MUT, ha="center", fontweight="bold")
arrow(A, (11.5, 12.5), (13.5, 12.5), MUT, 0.8, 5); A.text(11.5, 18.6, "Frame Window ($T$)", fontsize=6.0, color=MUT, ha="center"); A.text(11.5, 3.9, "Given ED Outline", fontsize=6.0, color=MUT, ha="center")
ys = {"trk": 22.0, "seg": 13.5, "head": 5.0}; names = {"trk": "Optical Flow\n(No Training)", "head": "Penrose–Noether\nCircuits", "seg": "Learned Tracker\n(Normal Hearts)"}; fcs = {"trk": TRKL, "head": HEADL, "seg": SEGL}; ecs = {"trk": TRK, "head": HEAD, "seg": SEG}
for k in ys:
    rbox(A, 30, ys[k] - 3.5, 25, 7.0, fcs[k], ecs[k], 1.1); A.text(45.5, ys[k], names[k], fontsize=7.4, fontweight="bold", color=ecs[k], ha="center", va="center", linespacing=1.15)
    arrow(A, (24.5, 12.5), (29.5, ys[k]), ecs[k], 0.9, 6, rad={"trk": -0.12, "seg": 0.0, "head": 0.12}[k])
# mini icons inside boxes
for xi in np.linspace(31.2, 36.0, 3):
    for yi in (ys["trk"] - 1.4, ys["trk"], ys["trk"] + 1.4):
        A.add_patch(FancyArrowPatch((xi, yi), (xi + 1.2 * (0.9 if yi != ys["trk"] else 1.2), yi - 0.25 * (yi - ys["trk"])), arrowstyle="-|>", mutation_scale=4, color=TRK, lw=0.6, zorder=4))
for k in range(6):
    th0 = 60 * k + 30; A.add_patch(plt.matplotlib.patches.Wedge((33.6, ys["head"]), 2.8, th0, th0 + 60, fc=["#f4c9c4", "#e79d96"][k % 2], ec=HEAD, lw=0.4, zorder=4))
A.add_patch(Ellipse((33.6, ys["seg"]), 5.6, 4.2, fc="#c4e5d1", ec=SEG, lw=0.7, zorder=4)); A.add_patch(Ellipse((33.6, ys["seg"]), 3.4, 2.5, fc="white", ec=SEG, lw=0.6, zorder=5))
# learned tracker carries the wedges to the circuits
arrow(A, (55.3, ys["seg"] - 2.2), (55.3, ys["head"] + 2.2), SEG, 0.8, 5, rad=-0.55); A.text(59.0, (ys["seg"] + ys["head"]) / 2, "Tracked\nWedges", fontsize=5.6, color=SEG, ha="left", va="center", linespacing=1.05)
# outputs: one straight arrow per part
bx0, bx1 = 79.5, 99.5
arrow(A, (55.5, ys["trk"]), (bx0 - 1.0, ys["trk"]), TRK, 0.9, 6); A.text(67.5, ys["trk"] + 1.0, "$s_{flow}$", fontsize=7.2, color=TRK, ha="center", va="bottom")
arrow(A, (55.5, ys["seg"] + 1.2), (bx0 - 1.0, ys["seg"] + 1.2), SEG, 0.9, 6); A.text(67.5, ys["seg"] + 2.2, "$(a, \\delta)$ vs. normal", fontsize=6.4, color=SEG, ha="center", va="bottom")
arrow(A, (55.5, ys["head"] - 1.2), (bx0 - 1.0, ys["head"] - 1.2), HEAD, 0.9, 6); A.text(67.5, ys["head"] - 2.2, "$s_{circ}$ per wedge", fontsize=6.4, color=HEAD, ha="center", va="top")
from matplotlib.colors import LinearSegmentedColormap
# deficit score bar (one tail)
yb = ys["trk"] - 1.3
A.imshow(np.linspace(0, 1, 128)[None], extent=(bx0, bx1, yb, yb + 2.6), cmap=LinearSegmentedColormap.from_list("sg", [(0, "#e09a00"), (0.28, "#f7f2e4"), (0.55, "#046a38"), (1, "#046a38")]), aspect="auto", zorder=3); A.add_patch(Rectangle((bx0, yb), bx1 - bx0, 2.6, fc="none", ec=FUS, lw=0.8, zorder=4))
A.text(bx0, yb + 3.3, "Deficit Score (Global)", fontsize=7.2, color=FUS, ha="left", va="bottom", fontweight="bold")
A.text(bx0, yb - 0.6, "Reduced EF", fontsize=5.4, color="#a87200", ha="left", va="top"); A.text(bx1, yb - 0.6, "Normal", fontsize=5.4, color=SEG, ha="right", va="top")
# deviation score bar (both tails)
yd = ys["seg"]; tail = (bx1 - bx0) * 0.22
for xa, xb, col in ((bx0, bx0 + tail, GOLD), (bx0 + tail, bx1 - tail, "#9fd0b2"), (bx1 - tail, bx1, GOLD)):
    A.add_patch(Rectangle((xa, yd), xb - xa, 2.6, fc=col, ec="none", zorder=3))
A.add_patch(Rectangle((bx0, yd), bx1 - bx0, 2.6, fc="none", ec=INK, lw=0.8, zorder=4)); A.text(bx0, yd + 3.3, "Deviation Score", fontsize=7.2, color=INK, ha="left", va="bottom", fontweight="bold")
A.text(bx0, yd - 0.6, "Less", fontsize=5.4, color="#a87200", ha="left", va="top"); A.text((bx0 + bx1) / 2, yd - 0.6, "Normal", fontsize=5.4, color=SEG, ha="center", va="top"); A.text(bx1, yd - 0.6, "More", fontsize=5.4, color="#a87200", ha="right", va="top")
# regional map
hm = np.zeros((6, 12)); hm[4, 5:] = np.linspace(.2, 1, 7); hm += 0.06 * np.random.default_rng(1).random((6, 12))
A.imshow(hm, extent=(bx0, bx1, ys["head"] - 4.6, ys["head"] + 0.6), cmap="Reds", vmin=0, vmax=1.1, aspect="auto", zorder=3); A.add_patch(Rectangle((bx0, ys["head"] - 4.6), bx1 - bx0, 5.2, fc="none", ec=HEAD, lw=0.8, zorder=4))
A.text(bx0, ys["head"] + 1.3, "Regional Map", fontsize=7.2, color=HEAD, ha="left", va="bottom", fontweight="bold")

# =============================== b  tracker ===============================
B = fig.add_axes([0.02, YD, 0.30, HD]); B.set_xlim(0, 100); B.set_ylim(0, 100); B.axis("off")
# row 1: frame pair -> registration network -> displacement field (labels inside the boxes)
for i, (dx, sc) in enumerate(((3.0, 1.0), (0.0, 0.8))):
    B.add_patch(FancyBboxPatch((3 + dx, 74), 14, 14, boxstyle="round,pad=0,rounding_size=0.9", fc="#f4f3ee", ec="#9c9a92", lw=0.8, zorder=2 + i)); B.add_patch(Polygon(lv(10 + dx, 81, 3.4 * sc, 5.0 * sc), closed=True, fc="#d5d3cb", ec=INK if i == 0 else MUT, lw=1.1 if i == 0 else 0.7, ls="-" if i == 0 else (0, (2, 1.5)), zorder=3 + i))
B.text(10.5, 71.2, "Frame\nPair", fontsize=6.2, color=MUT, ha="center", va="top", linespacing=1.1)
arrow(B, (20.5, 81), (27.5, 81), TRK, 0.9, 6)
B.add_patch(FancyBboxPatch((28, 64.0), 29, 27.5, boxstyle="round,pad=0,rounding_size=1.0", fc=TRKL, ec=TRK, lw=1.2, zorder=2))
for k, (hh_, x_) in enumerate(((11, 33.2), (8, 37.4), (5, 41.6), (8, 45.8), (11, 50.0))):
    B.add_patch(Rectangle((x_, 84.2 - hh_ / 2), 2.6, hh_, fc=TRK, ec="none", alpha=0.35 + 0.1 * (2 - abs(k - 2)), zorder=3))
B.text(42.5, 76.4, "Classical\nOptical Flow", fontsize=5.6, color=TRK, ha="center", va="top", linespacing=1.1, fontweight="bold")
arrow(B, (57.5, 81), (62.5, 81), TRK, 0.9, 6)
B.add_patch(FancyBboxPatch((63, 64.0), 35, 27.5, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=TRK, lw=1.2, zorder=2))
for gx_ in (70, 80.5, 91):
    for gy_ in (80.5, 85.0, 89.0):
        vx = (80.5 - gx_) * 0.10; vy = (84 - gy_) * 0.20; arrow(B, (gx_ - 2.0 * np.sign(vx + 1e-9) * 0 - vx * 0.5, gy_ - vy * 0.5), (gx_ + vx * 0.5 + 1.6 * np.sign(vx + 1e-9), gy_ + vy * 0.5), TRK, 0.8, 5)
B.text(80.5, 76.4, "Displacement\nField $d_t$", fontsize=5.6, color=TRK, ha="center", va="top", linespacing=1.1, fontweight="bold")
# row 2: warped outline and area
cxb, cyb = 49, 31; ed_ = lv(cxb, cyb, 17.5, 22.0); ring = lv(cxb, cyb, 17.5 * 1.19, 22.0 * 1.09)
B.add_patch(Polygon(ed_, closed=True, fc="white", ec=INK, lw=1.5, zorder=2))
c0_ = np.array([cxb, cyb - 2.0]); es_ = c0_ + (ed_ - c0_) * np.array([0.66, 0.60]); B.add_patch(Polygon(es_, closed=True, fc="#cfdcf0", ec=TRK, lw=1.3, ls=(0, (3, 2)), zorder=3))
for i in range(0, len(ed_), 16):
    pt, qt = ed_[i], es_[i]; arrow(B, pt, pt + (qt - pt) * 0.88, TRK, 0.8, 6, z=4)
B.text(cxb, cyb - 3.0, "$A_{ES}$", fontsize=8.5, color=TRK, ha="center", va="center", zorder=6)
B.annotate("ED Outline  $A_{ED}$", xy=(cxb - 14.5, cyb + 6), xytext=(1, 56), fontsize=6.4, color=INK, fontweight="bold", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
B.annotate("Warped\nOutline", xy=(cxb + 8.0, cyb - 2), xytext=(91, 36), fontsize=6.4, color=TRK, fontweight="bold", va="center", ha="center", arrowprops=dict(arrowstyle="-", color=TRK, lw=0.5), linespacing=1.1)
B.text(14, 14, "No Training,\nNo Labels", fontsize=6.0, color=TRK, va="center", ha="center", linespacing=1.1, style="italic")
arrow(B, (80.5, 63.6), (63, 50.5), TRK, 0.9, 6, rad=-0.15); B.text(79.5, 56.5, "Warp", fontsize=6.4, color=TRK, ha="left", va="center", fontweight="bold")
B.text(50, 3.0, "$s_{flow}=-(1-A_{ES}/A_{ED})$", fontsize=8.0, color=TRK, ha="center", va="center")

# =============================== c  heads ===============================
C = fig.add_axes([0.345, YD, 0.315, HD]); C.set_xlim(0, 100); C.set_ylim(0, 100); C.axis("off"); pass
from matplotlib.path import Path as MPath


def wedge_lv(ax, cx, cy, w, h, colors, lw=1.2):
    poly = lv(cx, cy, w, h); lvp = Polygon(poly, closed=True, fc="white", ec=HEAD, lw=lw, zorder=3); ax.add_patch(lvp); bounds = [(cy + h / 3, cy + h + 1), (cy - h / 3, cy + h / 3), (cy - h - 1, cy - h / 3)]; cen = []; pth = MPath(poly)
    gx_, gy_ = np.meshgrid(np.linspace(cx - w - 1, cx + w + 1, 120), np.linspace(cy - h - 1, cy + h + 1, 160)); pts = np.c_[gx_.ravel(), gy_.ravel()]; inside = pth.contains_points(pts); k = 0
    for wall, (x0, x1) in enumerate(((cx - w - 1, cx), (cx, cx + w + 1))):
        for si, (y0, y1) in enumerate(bounds):
            r_ = Rectangle((x0, y0), x1 - x0, y1 - y0, fc=colors[k], ec=HEAD, lw=0.6, zorder=4); ax.add_patch(r_); r_.set_clip_path(lvp); sel = inside & (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1); cen.append(pts[sel].mean(0)); k += 1
    ax.add_patch(Polygon(poly, closed=True, fc="none", ec=HEAD, lw=lw, zorder=6)); return cen


cen = wedge_lv(C, 12, 76, 8.2, 11.0, ["#f8dedb", "#eeb3ac", "#f8dedb", "#eeb3ac", "#f8dedb", "#eeb3ac"]); C.text(12, 61.6, "$W$ Wedges", fontsize=6.2, color=MUT, ha="center", va="top")
hx = 30
for i, (ww, hh) in enumerate(((7.5, 14), (6, 10.5), (4.5, 7))):
    C.add_patch(FancyBboxPatch((hx + i * 9.2, 76 - hh / 2), ww, hh, boxstyle="round,pad=0,rounding_size=0.7", fc=HEADL, ec=HEAD, lw=1.0, zorder=3))
    if i < 2:
        arrow(C, (hx + i * 9.2 + ww + 0.2, 76), (hx + (i + 1) * 9.2 - 0.3, 76), HEAD, 0.6, 4)
for (px, py) in cen:
    arrow(C, (px + 0.5, py), (hx - 0.4, 76 + (py - 76) * 0.28), HEAD, 0.45, 4, z=2)
C.text(hx + 14, 61.6, "Shared Circuit $h$", fontsize=7.0, color=HEAD, ha="center", va="top", fontweight="bold")
def inset(x, y, w_, h_):
    return fig.add_axes([0.345 + x / 100 * 0.315, YD + y / 100 * HD, w_ / 100 * 0.315, h_ / 100 * HD])
t = np.linspace(0, 1, 40); rng = np.random.default_rng(0)
Q = inset(66, 60, 30, 28); Q.set_xlim(0, 1); Q.set_ylim(-1.4, 1.4)
for k in range(5):
    Q.plot(t, -0.9 + 0.35 * k + 0.9 * (0.8 + 0.1 * k) * t ** 0.8 + 0.02 * rng.standard_normal(40), color="#e8a8a1", lw=0.8)
Q.plot(t, 0.3 + 0.0 * t + 0.02 * rng.standard_normal(40), color=RED, lw=1.5)
for sp_ in ("top", "right"):
    Q.spines[sp_].set_visible(False)
Q.set_xticks([]); Q.set_yticks([]); Q.set_title("$q_{wt}$", fontsize=7.4, color=HEAD, pad=1.5, loc="left"); Q.set_xlabel("Time", fontsize=6.0, labelpad=0.5, color=MUT)
arrow(C, (hx + 21.5, 76), (64.5, 76), HEAD, 0.8, 5)
Mp = inset(66, 13, 30, 28); hm2 = 0.06 * rng.random((6, 24)); hm2[4, 8:] = np.linspace(.25, 1, 16); Mp.imshow(hm2, cmap="Reds", vmin=0, vmax=1.1, aspect="auto", origin="upper")
Mp.set_xticks([]); Mp.set_yticks([]); [sp_.set_edgecolor(HEAD) for sp_ in Mp.spines.values()]; Mp.set_xlabel("Time", fontsize=6.0, labelpad=0.5, color=MUT); Mp.set_title("Break Deficit Map", fontsize=7.0, color=HEAD, pad=1.5, loc="left")
arrow(C, (81, 56.5), (81, 46.0), HEAD, 0.8, 5); C.text(83.2, 51.4, "$\\|q_{wt}-q_{w0}\\|$", fontsize=6.4, color=HEAD, ha="left", va="center")
dark = ["#fbe9e7"] * 6; dark[4] = "#8e1b25"
wedge_lv(C, 22, 29, 8.2, 11.0, dark); C.text(22, 14.0, "Regional Localisation", fontsize=6.2, color=MUT, ha="center", va="top")
arrow(C, (62.5, 27), (34.5, 29), HEAD, 0.8, 5)
C.text(50, 3.0, "$s_{circ}=-\\overline{z(b)}$", fontsize=8.0, color=HEAD, ha="center", va="center")

# =============================== d  learned tracker + deviation ===============================
D = fig.add_axes([0.685, YD, 0.295, HD]); D.set_xlim(0, 100); D.set_ylim(0, 100); D.axis("off"); pass
cxd, cyd = 20, 74; edd = lv(cxd, cyd, 9.0, 12.0); rgd = lv(cxd, cyd, 9.0 * 1.35, 12.0 * 1.2)
D.add_patch(Polygon(rgd, closed=True, fc=SEGL, ec=SEG, lw=0.8, zorder=1)); D.add_patch(Polygon(edd, closed=True, fc="white", ec=INK, lw=1.3, zorder=2))
D.annotate("Ring $R_k$", xy=(cxd + 10.5, cyd + 6), xytext=(36, 92), fontsize=6.2, color=SEG, fontweight="bold", va="center", arrowprops=dict(arrowstyle="-", color=SEG, lw=0.5))
D.text(cxd, 56.5, "Registration Net,\nNormal Hearts,\nIncompressible Ring", fontsize=5.8, color=MUT, ha="center", va="top", linespacing=1.1)
arrow(D, (36, 74), (50, 74), SEG, 0.8, 5); D.text(43, 77.5, "$(a, \\delta)$", fontsize=6.4, color=SEG, ha="center")
ax3 = fig.add_axes([0.685 + 0.295 * 0.56, YD + HD * 0.42, 0.295 * 0.40, HD * 0.44]); rng_ = np.random.default_rng(3); P = rng_.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 60)
ax3.scatter(P[:, 0], P[:, 1], s=3, color=SEG, alpha=0.6); [ax3.add_patch(Ellipse((0, 0), 2 * r_ * 1.22, 2 * r_ * 0.71, angle=45, fc="none", ec=SEG, lw=0.8)) for r_ in (1.2, 2.2)]
ax3.scatter([2.6, -2.4], [-1.2, -2.6], s=16, color=GOLD, marker="D", zorder=4); ax3.set_xlim(-3.6, 3.6); ax3.set_ylim(-3.6, 3.6); ax3.set_xticks([]); ax3.set_yticks([])
ax3.set_xlabel("Area Change $a$", fontsize=5.8, labelpad=1, color=MUT); ax3.set_ylabel("Ring $\\delta$", fontsize=5.8, labelpad=1, color=MUT); [sp_.set_color(GRID) for sp_ in ax3.spines.values()]
ax3.set_title("Normal Hearts", fontsize=6.2, color=SEG, pad=1.5, loc="left")
D.text(50, 22, "Gold: Test Hearts Outside The Normal\nRange, Less Or More Motion", fontsize=6.0, color=MUT, ha="center", va="center", linespacing=1.15)
D.text(50, 4.0, "Deviation $=\\sqrt{(v-\\mu_v)^\\top\\Sigma_v^{-1}(v-\\mu_v)}$", fontsize=7.2, color=SEG, ha="center", va="center")

title(0.02, 0.96, YA + HA, "a", "Method Overview", FUS)
title(0.02, 0.30, YD + HD, "b", "Optical Flow: Deficit Score", TRK)
title(0.345, 0.315, YD + HD, "c", "Penrose–Noether Circuits", HEAD)
title(0.685, 0.295, YD + HD, "d", "Learned Tracker: Deviation Score", SEG)
for ext in ("png", "pdf"):
    fig.savefig(f"reports/figures_v2/v2_fig0_method_scheme.{ext}", dpi=300 if ext == "png" else None, facecolor=BG, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(f"paper/figures/fig_scheme.{ext}", dpi=300 if ext == "png" else None, facecolor=BG, bbox_inches="tight", pad_inches=0.08)  # Fig. 1 of the paper
print("written")
