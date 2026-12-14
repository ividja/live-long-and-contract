"""Figures for the Turing (Boolean NAND) phase -> reports/figures/fig6_turing_dev, fig7_turing_test, fig8_turing_retention_cost (.png/.pdf). Usage: python -m scripts.make_turing_figures
Reads reports/phase3/turing_dev.csv and turing_test.csv. Same style rules as the matrix figures (slots 1-3 blue/orange/aqua for the three training methods, neutral gray for the untrained control, ink for the teacher, chance line, values printed)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/figures"); SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
M = {"hill": ("Hill climbing (flip one switch)", "#2a78d6", "o"), "es": ("Evolution strategy", "#eb6834", "s"), "diff": ("Differentiable relaxation, hardened", "#1baf7a", "^"), "none": ("Random switches, untrained (control)", "#52514e", "X")}
dev = pd.read_csv("reports/phase3/turing_dev.csv"); test = pd.read_csv("reports/phase3/turing_test.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def style(ax, ylab=True):
    ax.set_ylim(0.2, 1.0); ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(2.62, 0.505, "chance", color=MUTED, fontsize=7.5, va="bottom", ha="right"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
    if ylab:
        ax.set_ylabel("AUROC (EF<40 vs EF≥50)")


def teacher_marks(ax, tea, gate=True):
    for i, a in enumerate(tea):
        ax.scatter([i], [a], marker="D", s=62, color=INK, zorder=4, edgecolor=SURF, lw=1.2); ax.text(i - 0.34, a, f"{a:.2f}", fontsize=7.5, color=INK, va="center", ha="right")
        if gate:
            ax.plot([i - 0.3, i + 0.3], [0.8 * a] * 2, color="#a82a2a", lw=1.3, zorder=2)


def fig6():
    fig, ax = plt.subplots(figsize=(8.2, 5.4)); style(ax); ax.set_xlim(-0.55, 2.65); tea = [dev[dev.teacher == t].val_auroc_teacher.iloc[0] for t in range(3)]; teacher_marks(ax, tea)
    offs = {"hill": -0.18, "es": -0.06, "diff": 0.06, "none": 0.18}
    for m, (lab, col, mk) in M.items():
        for t in range(3):
            r = dev[(dev.method == m) & (dev.teacher == t) & (dev.N == 256)]
            if r.empty:
                continue
            v = r.val_auroc_student.iloc[0]; ax.scatter([t + offs[m]], [v], marker=mk, s=52, color=col, zorder=3, edgecolor=SURF, lw=.8); ax.text(t + offs[m], v + 0.018, f"{v:.2f}", fontsize=7, color=INK2, ha="center")
    for t in range(3):
        r = dev[(dev.method == "diff") & (dev.teacher == t) & (dev.N == 1024)]
        if len(r):
            ax.scatter([t + 0.30], [r.val_auroc_student.iloc[0]], marker="^", s=52, facecolor=SURF, edgecolor="#1baf7a", lw=1.6, zorder=3); ax.text(t + 0.30, r.val_auroc_student.iloc[0] + 0.018, f"{r.val_auroc_student.iloc[0]:.2f}", fontsize=7, color=INK2, ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"teacher circuit {t}\n(seed {t})" for t in range(3)])
    h = [plt.Line2D([], [], marker="D", color=INK, lw=0, markersize=7, label="Teacher (floating-point Penrose circuit)"), plt.Line2D([], [], color="#a82a2a", lw=1.5, label="80% of the teacher's AUROC (gate G3)")] + [plt.Line2D([], [], marker=mk, color=col, lw=0, markersize=7, label=lab) for m, (lab, col, mk) in M.items() for mk in [mk]] + [plt.Line2D([], [], marker="^", markerfacecolor=SURF, color="#1baf7a", lw=0, markersize=7, label="Differentiable relaxation, 1,024 units")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.17)); fig.suptitle("Boolean NAND network distilled from the Penrose circuit: development (adult validation)", x=0.08, ha="left", y=0.995, fontsize=12.5, fontweight="bold")
    ax.set_title("256 NAND units unless stated. Each teacher seed distilled separately (the three teachers differ strongly).", fontsize=8.5, color=INK2, loc="left", pad=8); save(fig, "fig6_turing_dev")


def fig7():
    targets = list(dict.fromkeys(test.target)); fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.0), sharey=True); fig.subplots_adjust(wspace=.08)
    for ax, tg in zip(axs, targets):
        d = test[test.target == tg].sort_values("teacher"); style(ax, ylab=ax is axs[0]); ax.set_xlim(-0.55, 2.65); teacher_marks(ax, d.auroc_teacher.values)
        for i, r in enumerate(d.itertuples()):
            ax.plot([i + 0.08] * 2, [r.student_ci_lo, r.student_ci_hi], color="#1baf7a", lw=1.3, zorder=2); ax.scatter([i + 0.08], [r.auroc_student], marker="^", s=58, color="#1baf7a", zorder=3, edgecolor=SURF, lw=.8); ax.text(i + 0.15, r.auroc_student, f"{r.auroc_student:.2f}", fontsize=7.5, color=INK2, va="center")
            ax.scatter([i + 0.24], [r.auroc_random_switch_control], marker="X", s=46, color="#52514e", zorder=3, edgecolor=SURF, lw=.8)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"teacher {t}" for t in range(3)]); n = d.n.iloc[0]; ax.set_title(f"{tg}  (n = {n}, {d.n_abn.iloc[0]} abnormal)", fontsize=10, fontweight="bold", loc="left")
    h = [plt.Line2D([], [], marker="D", color=INK, lw=0, markersize=7, label="Teacher"), plt.Line2D([], [], marker="^", color="#1baf7a", lw=0, markersize=7, label="Boolean student (95% CI)"), plt.Line2D([], [], marker="X", color="#52514e", lw=0, markersize=7, label="Random switches, untrained"), plt.Line2D([], [], color="#a82a2a", lw=1.5, label="80% of the teacher (gate G3)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.07)); fig.suptitle("Frozen Boolean network (differentiable relaxation, 256 units) on the test splits, run once", x=0.07, ha="left", y=1.03, fontsize=12.5, fontweight="bold"); save(fig, "fig7_turing_test")


def fig8():
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=.32)); ax = axs[0]; cols = {"adult TEST": ("#2a78d6", "o"), "ped A4C TEST": ("#eb6834", "s"), "CAMUS TEST": ("#1baf7a", "^")}
    lim = (0.5, 1.0); ax.set_xlim(*lim); ax.set_ylim(0.5, 1.0); xs = np.linspace(*lim, 10); ax.plot(xs, xs, color=MUTED, lw=1, ls=(0, (4, 3))); ax.plot(xs, 0.8 * xs, color="#a82a2a", lw=1.4); ax.text(0.985, 0.81 * 0.985, "gate: 80% of the teacher", color="#a82a2a", fontsize=7.5, ha="right", va="bottom", rotation=0); ax.text(0.62, 0.652, "student = teacher", color=MUTED, fontsize=7.5, rotation=34)
    for tg, (col, mk) in cols.items():
        d = test[test.target == tg]; ax.errorbar(d.auroc_teacher, d.auroc_student, yerr=[d.auroc_student - d.student_ci_lo, d.student_ci_hi - d.auroc_student], fmt="none", ecolor=col, elinewidth=1, zorder=1); ax.scatter(d.auroc_teacher, d.auroc_student, marker=mk, s=60, color=col, zorder=3, edgecolor=SURF, lw=.8, label=tg.replace(" TEST", ""))
    ax.set_xlabel("Teacher AUROC (floating-point Penrose circuit)"); ax.set_ylabel("Boolean student AUROC"); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.legend(frameon=False, fontsize=8.5, loc="upper left", title="test split (3 teachers each)", title_fontsize=8.5)
    ax.set_title("Retention: every student-teacher pair is above the 80% line", fontsize=10, fontweight="bold", loc="left")
    ax = axs[1]; labs = ["Multiply-accumulates /\nNAND evaluations", "Bit-operation\nequivalent (assumed)"]; teacher = [3328, 3328 * 1100]; student = [25600 + 800, 25600 + 800]; x = np.arange(2); w = 0.34
    b1 = ax.bar(x - w / 2 - .01, teacher, w, color=INK, label="Teacher (floating point)"); b2 = ax.bar(x + w / 2 + .01, student, w, color="#1baf7a", label="Boolean student")
    ax.set_yscale("log"); ax.set_ylim(1e3, 1e7); ax.set_xticks(x); ax.set_xticklabels(labs); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
    for rects, vals in ((b1, teacher), (b2, student)):
        for r, v in zip(rects, vals):
            ax.text(r.get_x() + r.get_width() / 2, v * 1.15, f"{v:,.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_ylabel("operations per 25-frame segment (log scale)"); ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_title("Cost per segment: more gate evaluations, far fewer bit operations", fontsize=10, fontweight="bold", loc="left")
    fig.text(0.07, -0.03, "Student: 256 NAND units x 4 ticks x 25 frames = 25,600 evaluations + 800 threshold comparisons. Teacher encoder: 100×32 + 32×4 = 3,328 multiply-accumulates; one 32-bit multiply-accumulate is assumed to be about 1,100 one-bit gate operations (an assumption, not a measurement).", fontsize=7.8, color=INK2, va="top", wrap=True)
    fig.suptitle("Boolean network: what it keeps and what it costs", x=0.07, ha="left", y=1.02, fontsize=12.5, fontweight="bold"); save(fig, "fig8_turing_retention_cost")


if __name__ == "__main__":
    fig6(); fig7(); fig8(); print("written", [p.name for p in sorted(OUT.glob("fig[678]*.png"))])
