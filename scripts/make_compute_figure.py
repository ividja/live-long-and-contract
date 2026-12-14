"""Compute figure (numbers from reports/COMPUTE.md, measured with scripts/cost_supervised.py and scripts/cost_ours.py). Usage: python -m scripts.make_compute_figure -> reports/figures/fig10_compute.png|pdf"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.42)); ax = axs[0]
rows = ["Supervised\nR(2+1)D-18", "★ Ours, whole pipeline\n(100-step refinement)", "◆ Ours, cheaper refinement\n(20 steps)", "Ours without\nrefinement", "Ours: Noether heads\n+ circuits only"]
ax.barh(0, 65.7, color=BLUE, height=.55); ax.text(65.7 + 4, 0, "65.7 GMACs · 3.6 ms · 31.3 M params", va="center", fontsize=8.5)
ax.barh(1, 10.7, color=GRAY, height=.55, label="tracker"); ax.barh(1, 240, left=10.7, color=ORANGE, height=.55, label="refinement (≥ lower bound)"); ax.barh(1, 3.45, left=250.7, color=AQUA, height=.55, label="head convolutions + circuits")
ax.text(254 + 8, 1, "≥ 254 GMACs · ~670 ms · 0.58 M params\n★ fig. 1 rows 1-4; Boolean fused (green) = Boolean\nread-out + circuits, all else stays floating", va="center", fontsize=8.5)
ax.barh(2, 10.7, color=GRAY, height=.55); ax.barh(2, 48, left=10.7, color=ORANGE, height=.55); ax.barh(2, 3.45, left=58.7, color=AQUA, height=.55); ax.text(62.2 + 8, 2, "≥ 62 GMACs · ~150 ms · 0.58 M params\n◆ fig. 1 last row: 4× cheaper, −0.01 to −0.02 AUROC", va="center", fontsize=8.5)
ax.barh(3, 10.7, color=GRAY, height=.55); ax.barh(3, 3.45, left=10.7, color=AQUA, height=.55); ax.text(14.1 + 4, 3, "14.1 GMACs · ~6 ms · 0.58 M params (no refinement: circuits fail)", va="center", fontsize=8.5)
ax.barh(4, 3.45, color=AQUA, height=.55); ax.text(3.45 + 4, 4, "3.45 GMACs · 0.09 M params", va="center", fontsize=8.5)
ax.annotate("lower is better\n(compute, parameters, latency)", xy=(0.66, 0.965), xytext=(0.99, 0.965), xycoords="axes fraction", textcoords="axes fraction", ha="right", va="center", fontsize=8.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
ax.set_yticks(range(5)); ax.set_yticklabels(rows, fontsize=8.5); ax.set_ylim(4.6, -.6); ax.set_xlim(0, 560); ax.set_xlabel("multiply-accumulates per video (GMACs), 25 frames × 112 × 112"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=3, bbox_to_anchor=(-0.02, -0.17)); ax.set_title("Inference per video", loc="left", fontsize=10.5, fontweight="bold")
ax = axs[1]; names = ["Sup.\nped A4C", "Sup.\nCAMUS", "Sup.\nACDC", "Sup.\nped PSAX", "Ours\nlabel-free\n(adult)"]; vals = [4.9, 3.2, 3.2, 6.0, 1.6]; cols = [BLUE] * 4 + [ORANGE]
ax.bar(range(5), vals, color=cols, width=.62)
for i, v in enumerate(vals):
    ax.text(i, v + .12, f"{v:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=7.8); ax.set_ylabel("training compute (10$^{15}$ MACs, estimate)"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_ylim(0, 7); ax.annotate("lower is better", xy=(0.97, 0.9), xytext=(0.97, 0.99), xycoords="axes fraction", textcoords="axes fraction", ha="right", va="top", fontsize=8.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
ax.set_title("Training (fwd + bwd = 3 × fwd)", loc="left", fontsize=10.5, fontweight="bold")
fig.suptitle("Compute: supervised baseline vs our label-free method", x=0.06, ha="left", y=1.03, fontsize=12.5, fontweight="bold")
fig.savefig("reports/figures/fig10_compute.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig10_compute.pdf", bbox_inches="tight")
