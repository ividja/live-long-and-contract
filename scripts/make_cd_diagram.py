"""Critical-difference diagrams: our methods vs the supervised baseline over the source x target matrix. Usage: python -m scripts.make_cd_diagram
Blocks = the 25 (source, target) cells (test-split AUROC, EF<40 vs EF>=50); methods ranked within each block (rank 1 = best AUROC), average ranks, Friedman test, pairwise Wilcoxon signed-rank tests with Holm correction (alpha 0.05; cliques = groups
not significantly different), plus the Nemenyi critical difference for reference. Second panel: the 20 off-diagonal (generalisation) cells only. Cells are not independent (they share targets and sources), so p-values are descriptive.
Output reports/figures/fig9_critical_difference.png|pdf, reports/figures/cd_stats.csv"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.make_matrix_figures import BOOL, load_all  # noqa: E402

NAME = {"Supervised": "Supervised\n(R(2+1)D)", "Ours, supervised-level": "Ours,\nsupervised-level", "Ours, weakly supervised": "Ours,\nweakly supervised", "Ours, label-free (heads + circuits)": "Ours, label-free\n(floating)", BOOL[2]: "Ours, label-free\nBoolean (primary)", BOOL[3]: "Ours, label-free\nBoolean (score loss)", BOOL[4]: "Ours, label-free\nfloating (20-step)", BOOL[5]: "Ours, label-free Boolean\n(score loss, 20-step)"}
M = list(NAME); Q05 = {8: 3.031, 2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}
INK, MUTED = "#0b0b0b", "#898781"; COL = {"Supervised": "#2a78d6", "Ours, supervised-level": "#eb6834", "Ours, weakly supervised": "#1baf7a", "Ours, label-free (heads + circuits)": "#52514e", BOOL[2]: "#8a5cc2", BOOL[3]: "#c2569b", BOOL[4]: "#7a7a72", BOOL[5]: "#e08ab8"}


def analyse(P):  # P: cells x methods AUROC
    R = np.array([rankdata(-r) for r in P.values]); avg = R.mean(0); k = P.shape[1]; n = len(P); cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n)); fr = friedmanchisquare(*[P.values[:, j] for j in range(k)])
    pv = {}
    for i, j in itertools.combinations(range(k), 2):
        d = P.values[:, i] - P.values[:, j]; pv[(i, j)] = 1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue
    order = sorted(pv, key=pv.get); holm = {}; run = 0.0
    for r, key in enumerate(order):
        run = max(run, min(1.0, pv[key] * (len(order) - r))); holm[key] = run
    return avg, cd, fr, pv, holm


def draw(ax, P, title):
    avg, cd, fr, pv, holm = analyse(P); k = P.shape[1]; idx = np.argsort(avg); names = [P.columns[i] for i in idx]; ra = avg[idx]; lo, hi = 1, k; X = lambda r: (r - lo) / (hi - lo)
    ax.set_xlim(-.28, 1.28); ax.set_ylim(-0.6, 3.5); ax.axis("off"); ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK)
    ax.plot([0, 1], [3.0, 3.0], color=INK, lw=1.2)
    for r in range(lo, hi + 1):
        ax.plot([X(r)] * 2, [3.0, 3.12], color=INK, lw=1.2); ax.text(X(r), 3.22, str(hi + lo - r if False else r), ha="center", fontsize=8, color=INK)
    half = (k + 1) // 2
    for n_, (nm, r) in enumerate(zip(names, ra)):  # best on the left: ranks ascending (rank 1 = best)
        left = n_ < half; y = 2.5 - 0.42 * (n_ if left else k - 1 - n_); xe = -0.04 if left else 1.04
        ax.plot([X(r), X(r)], [3.0, y], color=COL[nm], lw=1.2); ax.plot([X(r), xe], [y, y], color=COL[nm], lw=1.2); ax.text(xe + (-0.01 if left else 0.01), y, f"{NAME[nm].replace(chr(10), ' ')}  ({r:.2f})", ha="right" if left else "left", va="center", fontsize=8, color=INK)
    # cliques: maximal groups of consecutive (by rank) methods with no significant pairwise difference (Holm p >= .05)
    pos = {m: i for i, m in enumerate(P.columns)}; groups = []
    for a in range(k):
        b = a
        while b + 1 < k and all(holm[tuple(sorted((pos[names[x]], pos[names[y_]])))] >= 0.05 for x in range(a, b + 2) for y_ in range(x + 1, b + 2)):
            b += 1
        if b > a and not any(a >= g0 and b <= g1 for g0, g1 in groups):
            groups.append((a, b))
    for gi, (a, b) in enumerate(groups):
        y = 3.0 - 0.17 * (gi + 1) - 0.05; ax.plot([X(ra[a]) - .01, X(ra[b]) + .01], [y, y], color=INK, lw=3.2, solid_capstyle="round")
    ax.text(0, -0.5, f"n = {len(P)} cells; Friedman chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.1g}; Nemenyi CD = {cd:.2f}; bars join methods not significantly different (Wilcoxon, Holm, alpha = .05)", fontsize=7.6, color=MUTED, ha="left")
    return avg, cd, fr, pv, holm


df = load_all(); P = df[df.method.isin(M)].pivot_table(index=["source", "target"], columns="method", values="auroc")[M].dropna(); off = P[[s != t for s, t in P.index]]
fig, axs = plt.subplots(2, 1, figsize=(10.5, 6.2)); fig.subplots_adjust(hspace=.15, top=.93)
stats = []
for ax, (nm, X_) in zip(axs, (("All 25 source x target cells", P), ("20 generalisation cells (source != target)", off))):
    avg, cd, fr, pv, holm = draw(ax, X_, nm)
    for (i, j), p in pv.items():
        stats.append(dict(blocks=nm, a=X_.columns[i], b=X_.columns[j], mean_diff=round(float((X_.iloc[:, i] - X_.iloc[:, j]).mean()), 3), a_wins=int((X_.iloc[:, i] > X_.iloc[:, j]).sum()), b_wins=int((X_.iloc[:, i] < X_.iloc[:, j]).sum()), p=round(p, 4), p_holm=round(holm[(i, j)], 4)))
    print(nm, {X_.columns[i][:22]: round(a, 2) for i, a in enumerate(avg)}, "Friedman p", round(fr.pvalue, 5), "CD", round(cd, 2))
fig.suptitle("Critical-difference diagram: our methods vs the supervised baseline (AUROC rank across cells, 1 = best)", x=0.04, ha="left", fontsize=12, fontweight="bold")
Path("reports/figures").mkdir(exist_ok=True); fig.savefig("reports/figures/fig9_critical_difference.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig9_critical_difference.pdf", bbox_inches="tight"); st = pd.DataFrame(stats); st.to_csv("reports/figures/cd_stats.csv", index=False)
print(st[st.a.eq("Supervised") | st.b.eq("Supervised")].to_string())
