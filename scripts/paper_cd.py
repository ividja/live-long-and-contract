"""Critical-difference diagram of the main comparison (mean rank over the 25 cells, Nemenyi CD at alpha 0.05). draw_cd(ax) is used for panel a of the comparison figure. Usage: PYTHONPATH=. .venv/bin/python -m scripts.paper_cd"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from scripts.cell_stats import compute
RED, NAVY, GREY, GREEN = "#c8202f", "#1c2b4a", "#8a8a84", "#046a38"


def draw_cd(ax, fs=6.2):
    r = compute(); nm = r["names"]; mr = np.array(r["mean_rank"]); cd = r["cd"]; K = len(nm); o = np.argsort(mr)
    ax.set_xlim(-1.5, K + 2.6); ax.set_ylim(-3.3, 1.9); ax.axis("off"); ax.plot([1, K], [0, 0], color=NAVY, lw=0.9)
    for t in range(1, K + 1): ax.plot([t, t], [0, 0.12], color=NAVY, lw=0.9); ax.text(t, 0.22, str(t), ha="center", va="bottom", fontsize=fs, color=NAVY)
    ax.text((1 + K) / 2, 1.25, "Mean Rank Over 25 Cells\n(Lower Is Better)", ha="center", va="bottom", fontsize=fs + 0.4, color=NAVY, fontweight="bold")
    half = (K + 1) // 2; left, right = o[:half], o[half:][::-1]
    for n, i in enumerate(left):
        y = -0.95 - 0.55 * n; c = RED if i == 0 else NAVY; ax.plot([mr[i], mr[i]], [0, y], color=c, lw=0.8); ax.plot([mr[i], 0.85], [y, y], color=c, lw=0.8); ax.text(0.8, y, (f"Optical flow, training-free ({mr[i]:.2f})" if i == 0 else f"{nm[i]} ({mr[i]:.2f})"), ha="right", va="center", fontsize=fs, color=c, fontweight="bold" if i == 0 else "normal")
    for n, i in enumerate(right):
        y = -0.95 - 0.55 * n; ax.plot([mr[i], mr[i]], [0, y], color=NAVY, lw=0.8); ax.plot([mr[i], K + 0.15], [y, y], color=NAVY, lw=0.8); ax.text(K + 0.2, y, f"({mr[i]:.2f}) {nm[i]}", ha="left", va="center", fontsize=fs, color=NAVY)
    H = np.array(r["pair_holm"]); s = mr[o]; groups = []
    for a in range(K):  # maximal runs (in rank order) whose members are all pairwise not different (Holm-corrected Wilcoxon, alpha 0.05)
        b = a
        while b + 1 < K and all(H[o[x], o[b + 1]] > 0.05 for x in range(a, b + 1)): b += 1
        if b > a and not any(a >= d0 and b <= d1 for d0, d1 in groups): groups.append((a, b))
    for k, (a, b) in enumerate(groups): ax.plot([s[a] - 0.04, s[b] + 0.04], [-0.28 - 0.18 * k] * 2, color=GREEN, lw=2.6, solid_capstyle="round")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42}); fig, ax = plt.subplots(figsize=(5.2, 1.9)); draw_cd(ax, 7)
    fig.savefig("paper/figures/fig_cd.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig("paper/figures/fig_cd.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
