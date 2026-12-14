"""Figures for the source x target generalisation study (reports/MATRIX_TABLE.md). Usage: python -m scripts.make_matrix_figures
Reads reports/phase4/matrix/{sup,ours,lf}_*.csv, writes reports/figures/fig{1..5}_*.png|pdf. Style follows the dataviz guidance: diverging blue<->red with a gray midpoint for AUROC (centre = chance 0.5) and for differences (centre 0),
categorical slots 1-3 (blue, orange, aqua; validated all-pairs) for the three main methods, neutral gray + a distinct marker for the fourth (label-free), selective direct labels, values printed in every heatmap cell (aqua is under 3:1 on white)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from sklearn.metrics import roc_auc_score

M = Path("reports/phase4/matrix"); OUT = Path("reports/figures"); DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]; LAB = {"adult": "EchoNet\nadult A4C", "ped_a4c": "EchoNet-Ped\nA4C", "ped_psax": "EchoNet-Ped\nPSAX", "camus": "CAMUS\nA4C", "acdc": "ACDC\ncine MRI"}
FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
SURF, INK, INK2, MUTED, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f0efec"
COL = {"Supervised": "#2a78d6", "Ours, supervised-level": "#eb6834", "Ours, weakly supervised": "#1baf7a", "Ours, label-free (heads + circuits)": "#52514e"}; MARK = {"Supervised": "o", "Ours, supervised-level": "s", "Ours, weakly supervised": "^", "Ours, label-free (heads + circuits)": "D"}
METHODS = list(COL); BOOL = ["Boolean circuits (NAND + switches)", "Boolean Noether heads (hybrid: float conv + NAND read-out)", "Boolean fused = heads + circuits (primary)", "Boolean fused (secondary: score-level loss)", "Label-free floating, cheaper refinement (20 steps)", "Boolean fused (secondary), cheaper refinement (20 steps)"]; rng = np.random.default_rng(0)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
CMAP = LinearSegmentedColormap.from_list("div", ["#a82a2a", "#e34948", "#f3b9b7", NEUTRAL, "#9ec5f4", "#256abf", "#0d366b"]); DCMAP = CMAP


def auc_ci(y, s, g, n=500):
    ok = ~np.isnan(s); y, s, g = y[ok], s[ok], np.asarray(g)[ok]; a = roc_auc_score(y, s); ug = np.unique(g); bs = []
    for _ in range(n):
        gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero(g == q)[0] for q in gg])
        if y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], s[j]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load_all():
    rows = []
    for s in DS:
        for t in DS:
            f = M / f"sup_{s}_{t}.csv"
            if f.exists():
                d = pd.read_csv(f); e = d.ef.values.astype(float); k = (e < 40) | (e >= 50); a = auc_ci((e < 40)[k], -d.pred.values.astype(float)[k], d.group.values[k]); rows.append(("Supervised", s, t, *a, False))
        f = M / f"ours_{s}_auroc.csv"
        if f.exists():
            d = pd.read_csv(f)
            for meth, key in (("Ours, supervised-level", "supervised_level"), ("Ours, weakly supervised", "weak")):
                for _, r in d[d.method == key].iterrows():
                    rows.append((meth, s, r.target, r.auroc, r.lo, r.hi, FAM[s] != FAM[r.target]))
        f = M / f"lf_{s}_auroc.csv"
        if f.exists():
            d = pd.read_csv(f)
            for _, r in d[d.method == "fused"].iterrows():
                rows.append(("Ours, label-free (heads + circuits)", s, r.target, r.auroc, r.lo, r.hi, FAM[s] != FAM[r.target]))
    fs = sorted(Path("reports/phase3").glob("y_test_*_N4096_*_r0_s1*.csv"))  # Boolean parts, frozen test runs (reports/phase3_better_PREREG.md): ensemble of the 3 students per component, fused = z(heads) + z(circuits); *_ref20 = the cheaper 20-step per-video refinement
    for f in fs:
        d = pd.read_csv(f); cfg = f.stem.split("_N4096_")[1].split("_")[0]; r20 = f.stem.endswith("ref20")
        for r in d[d.which.isin(["ensemble_student", "ensemble_teacher"])].itertuples():
            if r20:
                m = BOOL[5] if (r.which == "ensemble_student" and r.component == "fused" and cfg == "full") else (BOOL[4] if (r.which == "ensemble_teacher" and r.component == "fused" and cfg == "full") else None)
            else:
                m = {("circuit", "q"): BOOL[0], ("heads", "q"): BOOL[1], ("fused", "q"): BOOL[2], ("fused", "full"): BOOL[3]}.get((r.component, cfg)) if r.which == "ensemble_student" else None
            if m:
                rows.append((m, r.source, r.target, r.auroc, r.ci_lo, r.ci_hi, FAM[r.source] != FAM[r.target]))
    return pd.DataFrame(rows, columns=["method", "source", "target", "auroc", "lo", "hi", "cross"])


def cell_ink(v, vmin, vmax):  # dark ink on light cells, white ink on dark cells
    r, g, b, _ = CMAP((v - vmin) / (vmax - vmin)); lum = 0.2126 * r + 0.7152 * g + 0.0722 * b; return INK if lum > 0.42 else "#ffffff"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def heat(ax, df, method, vmin, vmax, cmap, fmt, title, diff=None):
    ax.set_facecolor(SURF); pending = not (df.method == method).any()
    for i, s in enumerate(DS):
        for j, t in enumerate(DS):
            r = df[(df.method == method) & (df.source == s) & (df.target == t)]
            if r.empty:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=SURF, edgecolor=GRID, hatch="////", lw=.8)); ax.text(j, i, "pending" if pending else "n/a", ha="center", va="center", color=MUTED, fontsize=8); continue
            v = r.auroc.iloc[0]; c = cmap((v - vmin) / (vmax - vmin)); ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=c, edgecolor=SURF, lw=2))
            lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; ink = INK if lum > 0.42 else "#ffffff"; txt = fmt(v) + ("†" if bool(r.cross.iloc[0]) and diff is None else ""); ax.text(j, i, txt, ha="center", va="center", color=ink, fontsize=9, fontweight="bold" if s == t else "normal")
    for k in range(len(DS)):
        ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, edgecolor=INK, lw=1.6))
    ax.set_xlim(-.5, 4.5); ax.set_ylim(4.5, -.5); ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels([LAB[d] for d in DS], fontsize=7.5); ax.set_yticklabels([LAB[d].replace("\n", " ") for d in DS], fontsize=7.5)
    ax.xaxis.tick_top(); ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_title(title, fontsize=10, color=INK, pad=34, loc="left", fontweight="bold")


def fig1(df):
    fig, axs = plt.subplots(5, 2, figsize=(11, 26)); fig.subplots_adjust(hspace=.38, wspace=.28, bottom=0.06)
    for ax, m in zip(axs.ravel(), METHODS + BOOL):
        heat(ax, df, m, 0.0, 1.0, CMAP, lambda v: f"{v:.2f}", m)
    axs[1, 0].set_xlabel(""); fig.text(0.07, 0.034, "AUROC for EF<40 vs EF≥50 on the official test splits. Rows: dataset the method is trained on; columns: dataset it is tested on; bold outlined diagonal = in-domain. Gray = chance (0.5), blue = better than chance, red = worse than chance.\n† = cross-view cell (A4C \u2194 short-axis): supervised-level and weakly supervised use the tracked ratio only,\nno readout; label-free uses the target's own segment partition. Ours uses the target's human ED outline.\nBoolean panels (bottom row): the label-free chain (normals only) with the circuit, resp. the Noether-head read-out,\nreplaced by a NAND network with trained switches, distilled from the floating-point component (ensemble of the 3 students).\nEach Boolean fused panel is z(heads) + z(circuits), to be compared with the floating label-free panel. The heads panel is a hybrid: the frozen convolutions stay floating point, only the read-out is Boolean.\nPrimary = MSE distillation (frozen by the pre-registered rule); secondary = + score-level and ranking loss, declared in advance.\nLast row: the same pipelines with the cheaper per-video refinement (20 instead of 100 optimiser steps per blur level).", fontsize=7.8, color=INK2, va="top")
    cax = fig.add_axes([0.38, 0.047, 0.24, 0.0035]); sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1)); cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_ticks([0, .25, .5, .75, 1]); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=7.5); cb.set_label("AUROC", fontsize=8, color=INK2)
    fig.suptitle("Trained on one dataset, tested on every dataset: supervised vs our method", x=0.07, ha="left", y=0.995, fontsize=13, fontweight="bold", color=INK); save(fig, "fig1_matrices")


def fig2(df):
    ms = [m for m in METHODS[1:] if m in set(df.method)]; fig, axs = plt.subplots(1, len(ms), figsize=(4.9 * len(ms), 5.8)); fig.subplots_adjust(wspace=.3, top=0.74); axs = np.atleast_1d(axs); base = df[df.method == "Supervised"].set_index(["source", "target"]).auroc
    for ax, m in zip(axs, ms):
        d = df[df.method == m].copy(); d["auroc"] = [r.auroc - base.get((r.source, r.target), np.nan) for r in d.itertuples()]; d = d.dropna(subset=["auroc"])
        heat(ax, d.assign(method=m), m, -0.5, 0.5, DCMAP, lambda v: f"{v:+.2f}", f"{m}\nminus supervised", diff=True)
    fig.text(0.05, 0.06, "Difference in AUROC, ours minus the supervised R(2+1)D trained on the same source and tested on the same target (blue = ours better, red = supervised better, gray = equal). Bold outlined diagonal = in-domain.", fontsize=7.8, color=INK2, va="top")
    fig.suptitle("Where our method is better or worse than supervised", x=0.05, ha="left", y=0.97, fontsize=13, fontweight="bold", color=INK); save(fig, "fig2_difference_vs_supervised")


def summary(df):
    out = []
    for m in METHODS:
        for s in DS:
            d = df[(df.method == m) & (df.source == s)]; a = d[d.target == s].auroc
            if a.empty:
                continue
            off = d[d.target != s]; same = off[[FAM[t] == FAM[s] for t in off.target]]; out.append(dict(method=m, source=s, indomain=a.iloc[0], gen_all=off.auroc.mean() if len(off) == 4 else np.nan, gen_same=same.auroc.mean() if len(same) else np.nan))
    return pd.DataFrame(out)


def fig3(df):
    S = summary(df); fig, axs = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True); fig.subplots_adjust(wspace=.08)
    panels = (("Generalisation to ALL four other datasets", "gen_all", METHODS), ("Generalisation to the other datasets of the SAME view", "gen_same", METHODS))
    for ax, (ttl, col, ms) in zip(axs, panels):
        ax.set_xlim(0.2, 1.02); ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(0.505, -1.05, "chance", color=MUTED, fontsize=7.5, va="bottom")
        for i, s in enumerate(DS):
            ax.axhline(i + 0.5, color=GRID, lw=.8) if i < 4 else None
            for k, m in enumerate(ms):
                r = S[(S.method == m) & (S.source == s)]
                if r.empty or np.isnan(r[col].iloc[0]):
                    continue
                y = i + (k - (len(ms) - 1) / 2) * 0.17; a, b = r.indomain.iloc[0], r[col].iloc[0]; ax.plot([a, b], [y, y], color=COL[m], lw=1.4, zorder=1); ax.scatter([a], [y], s=46, color=COL[m], marker=MARK[m], zorder=3, edgecolor=SURF, lw=1.2); ax.scatter([b], [y], s=46, facecolor=SURF, marker=MARK[m], edgecolor=COL[m], lw=1.6, zorder=3)
                ax.text(b + (-.012 if b < a else .012), y, f"{b:.2f}", fontsize=7, color=INK2, va="center", ha="right" if b < a else "left")
        ax.set_yticks(range(5)); ax.set_yticklabels([f"trained on\n{LAB[d].replace(chr(10), ' ')}" for d in DS], fontsize=8); ax.set_ylim(4.6, -1.2); ax.tick_params(length=0); ax.set_xlabel("AUROC (EF<40 vs EF≥50)"); ax.set_title(ttl, fontsize=10, loc="left", fontweight="bold", color=INK)
        [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker=MARK[m], color=COL[m], lw=0, markersize=7, label=m) for m in METHODS] + [plt.Line2D([], [], marker="o", color=INK2, lw=0, markersize=7, label="filled = in-domain"), plt.Line2D([], [], marker="o", markerfacecolor=SURF, color=INK2, lw=0, markersize=7, label="open = mean on other datasets")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06)); fig.suptitle("How much performance is kept when the test set is not the training set", x=0.06, ha="left", y=0.99, fontsize=13, fontweight="bold", color=INK); save(fig, "fig3_in_domain_vs_generalisation")


def fig4(df):
    fig, axs = plt.subplots(1, 5, figsize=(16, 4.6), sharey=True); fig.subplots_adjust(wspace=.06)
    for ax, t in zip(axs, DS):
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
        for i, s in enumerate(DS):
            ax.axvspan(i - .5, i + .5, color=GRID if s == t else SURF, alpha=.55, lw=0)
            for k, m in enumerate(METHODS):
                r = df[(df.method == m) & (df.source == s) & (df.target == t)]
                if r.empty:
                    continue
                x = i + (k - 1.5) * 0.17; r = r.iloc[0]; ax.plot([x, x], [r.lo, r.hi], color=COL[m], lw=1.2, zorder=1); ax.scatter([x], [r.auroc], s=30, color=COL[m], marker=MARK[m], zorder=3, edgecolor=SURF, lw=.8)
        ax.set_xticks(range(5)); ax.set_xticklabels([LAB[d].replace("\n", " ") for d in DS], rotation=60, ha="right", fontsize=7.5); ax.set_xlim(-.5, 4.5); ax.set_ylim(0.15, 1.04); ax.set_title(f"Tested on {LAB[t].replace(chr(10), ' ')}", fontsize=9.5, fontweight="bold", loc="left"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("AUROC (EF<40 vs EF≥50), 95% CI"); axs[2].set_xlabel("trained on (shaded column = in-domain)", labelpad=6)
    fig.legend(handles=[plt.Line2D([], [], marker=MARK[m], color=COL[m], lw=0, markersize=7, label=m) for m in METHODS], loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.33)); fig.suptitle("Every training source, for each test dataset", x=0.07, ha="left", y=1.02, fontsize=13, fontweight="bold", color=INK); save(fig, "fig4_by_test_dataset")


def fig5(df):
    ms = METHODS[:3]; fig, ax = plt.subplots(figsize=(7.4, 6.4)); n = 0
    for i, s in enumerate(DS):
        for j, t in enumerate(DS):
            r = {m: df[(df.method == m) & (df.source == s) & (df.target == t)] for m in ms}
            if any(v.empty for v in r.values()):
                continue
            a = {m: r[m].auroc.iloc[0] for m in ms}; best = max(a, key=a.get); second = sorted(a.values())[-2]; tie = a[best] - second < 0.02
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=("#c3c2b7" if tie else COL[best]), edgecolor=SURF, lw=2)); ax.text(j, i, f"{a[best]:.2f}" + ("\n(tie)" if tie else ""), ha="center", va="center", fontsize=8, color=INK if tie else "#ffffff", fontweight="bold" if s == t else "normal")
    for k in range(5):
        ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, edgecolor=INK, lw=1.6))
    ax.set_xlim(-.5, 4.5); ax.set_ylim(4.5, -.5); ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels([LAB[d] for d in DS], fontsize=7.5); ax.set_yticklabels([LAB[d].replace("\n", " ") for d in DS], fontsize=8); ax.xaxis.tick_top(); ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title("Best of the three main methods in each cell (trained on row, tested on column)", fontsize=10.5, fontweight="bold", loc="left", pad=36); ax.set_ylabel("trained on", color=INK2)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[m], label=m) for m in ms] + [plt.Rectangle((0, 0), 1, 1, color="#c3c2b7", label="tie (best two within 0.02)")], loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.07)); save(fig, "fig5_best_method_map")


if __name__ == "__main__":
    df = load_all(); df.to_csv(OUT / "matrix_long.csv", index=False); print(df.groupby("method").size())
    fig1(df); fig2(df); fig3(df); fig4(df); fig5(df); print("figures written to", OUT)
