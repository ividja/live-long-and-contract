"""Figure set for method v2 (replaces the v1 set; the old figures stay in reports/figures). Usage: python -m scripts.make_v2_figures [which...]   -> reports/figures_v2/*.png|pdf
Data: reports/phase3/v2_matrix_long.csv (scripts.build_v2_matrix), segED / holdout / strict-LOO / cost / Boolean files, HMC-QU json files. Style as the v1 figures: diverging blue-red AUROC scale centred at 0.5, direct labels, values printed in cells."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = Path("reports/figures_v2"); OUT.mkdir(exist_ok=True); DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]; LAB = {"adult": "EchoNet\nadult A4C", "ped_a4c": "EchoNet-Ped\nA4C", "ped_psax": "EchoNet-Ped\nPSAX", "camus": "CAMUS\nA4C", "acdc": "ACDC\ncine MRI"}; FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
SURF, INK, INK2, MUTED, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f0efec"; CMAP = LinearSegmentedColormap.from_list("div", ["#a82a2a", "#e34948", "#f3b9b7", NEUTRAL, "#9ec5f4", "#256abf", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
M = pd.read_csv("reports/phase3/v2_matrix_long.csv"); M["kind"] = ["in-domain" if s == t else ("same-view" if FAM[s] == FAM[t] else "cross-view") for s, t in zip(M.source, M.target)]
NM = {"sup": "Supervised", "suplevel": "Ours, supervised-level", "weak": "Ours, weakly supervised", "v1": "Ours, label-free v1 (heads + circuits)", "v2": "Ours v2: tracker + ED-trained segmenter", "v2h": "Ours v2 + Noether heads", "v2b": "Ours v2 + Boolean Noether heads", "bh": "Boolean Noether heads (hybrid read-out, v2)", "trk": "Ours v2: tracker only", "heads": "Noether heads (floating, v2)"}
COL = {NM["sup"]: "#2a78d6", NM["suplevel"]: "#eb6834", NM["weak"]: "#1baf7a", NM["v1"]: "#a7a69f", NM["v2"]: "#0d7a55", NM["v2h"]: "#8a5cc2", NM["v2b"]: "#c2569b", NM["bh"]: "#e08ab8", NM["trk"]: "#52514e", NM["heads"]: "#6b4a99"}
SHORT = {NM["sup"]: "Supervised", NM["suplevel"]: "Ours supervised-level", NM["weak"]: "Ours weakly supervised", NM["v1"]: "Ours label-free v1\n(heads + circuits)", NM["v2"]: "Ours v2\n(tracker + ED-trained segmenter)", NM["v2h"]: "Ours v2 + Noether heads", NM["v2b"]: "Ours v2 + Boolean\nNoether heads", NM["bh"]: "Boolean Noether heads\n(hybrid read-out)", NM["trk"]: "Tracker only", NM["heads"]: "Noether heads (floating)"}
have = set(M.method)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def heat(ax, method, title, vmin=0.0, vmax=1.0, diff=None):
    d = M[M.method == method]; pending = d.empty
    for i, s in enumerate(DS):
        for j, t in enumerate(DS):
            r = d[(d.source == s) & (d.target == t)]
            if r.empty:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=SURF, edgecolor=GRID, hatch="////", lw=.8)); ax.text(j, i, "pending" if pending else "n/a", ha="center", va="center", color=MUTED, fontsize=8); continue
            v = r.auroc.iloc[0] - (diff.get((s, t), np.nan) if diff is not None else 0); c = CMAP((v - vmin) / (vmax - vmin)); ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=c, edgecolor=SURF, lw=2)); lum = .2126 * c[0] + .7152 * c[1] + .0722 * c[2]
            ax.text(j, i, (f"{v:+.2f}" if diff is not None else f"{v:.2f}") + ("†" if bool(r.cross.iloc[0]) and diff is None else ""), ha="center", va="center", color=INK if lum > .42 else "#fff", fontsize=9, fontweight="bold" if s == t else "normal")
    for k in range(5):
        ax.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, edgecolor=INK, lw=1.6))
    ax.set_xlim(-.5, 4.5); ax.set_ylim(4.5, -.5); ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels([LAB[d_] for d_ in DS], fontsize=7.5); ax.set_yticklabels([LAB[d_].replace("\n", " ") for d_ in DS], fontsize=7.5); ax.xaxis.tick_top(); ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_title(title, fontsize=10, pad=34, loc="left", fontweight="bold")


def fig_matrices():
    order = [NM["sup"], NM["suplevel"], NM["weak"], NM["v1"], NM["v2"], NM["v2h"]] + ([NM["bh"], NM["v2b"]] if NM["v2b"] in have else []); rows = (len(order) + 1) // 2
    fig, axs = plt.subplots(rows, 2, figsize=(11, 5.4 * rows)); fig.subplots_adjust(hspace=.38, wspace=.28, bottom=.07)
    for ax, m in zip(axs.ravel(), order):
        heat(ax, m, SHORT[m].replace("\n", " "))
    cax = fig.add_axes([0.38, 0.045, 0.24, 0.004]); cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal"); cb.set_ticks([0, .25, .5, .75, 1]); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=7.5); cb.set_label("AUROC", fontsize=8, color=INK2)
    fig.text(0.07, 0.03, "AUROC for EF<40 vs EF≥50 on the official test splits. Rows: dataset the method is trained on; columns: dataset it is tested on; bold outlined diagonal = in-domain; † = cross-view.\nv2 = label-free tracker + a segmenter trained on human ED outlines only, used when it agrees with the given outline (gate); no ES / EF labels, no per-video refinement. Noether heads = one shared head copied to 6 wedges (3 seeds, fast recipe); Boolean heads are distilled from the earlier production heads.", fontsize=7.8, color=INK2, va="top")
    fig.suptitle("Trained on one dataset, tested on every dataset: supervised vs our methods", x=0.07, ha="left", y=0.995, fontsize=13, fontweight="bold"); save(fig, "v2_fig1_matrices")


def fig_diff():
    base = M[M.method == NM["sup"]].set_index(["source", "target"]).auroc; ms = [m for m in (NM["v2"], NM["v2h"], NM["v2b"], NM["suplevel"]) if m in have]; fig, axs = plt.subplots(1, len(ms), figsize=(4.9 * len(ms), 5.8)); fig.subplots_adjust(wspace=.3, top=.74); axs = np.atleast_1d(axs)
    for ax, m in zip(axs, ms):
        heat(ax, m, SHORT[m].replace("\n", " ") + "\nminus supervised", vmin=-.5, vmax=.5, diff=base.to_dict())
    fig.text(0.05, 0.06, "Difference in AUROC, ours minus the supervised R(2+1)D trained on the same source and tested on the same target (blue = ours better, red = supervised better).", fontsize=7.8, color=INK2, va="top"); fig.suptitle("Where our methods are better or worse than supervised", x=0.05, ha="left", y=0.97, fontsize=13, fontweight="bold"); save(fig, "v2_fig2_difference_vs_supervised")


def fig_kinds():
    ms = [m for m in (NM["sup"], NM["suplevel"], NM["weak"], NM["v1"], NM["trk"], NM["v2"], NM["v2h"], NM["v2b"]) if m in have]; kinds = ["in-domain", "same-view", "cross-view"]; fig, ax = plt.subplots(figsize=(10.5, 4.6)); w = .8 / len(ms)
    for i, m in enumerate(ms):
        v = [M[(M.method == m) & (M.kind == k)].auroc.mean() for k in kinds]; ax.bar(np.arange(3) + (i - (len(ms) - 1) / 2) * w, v, w, color=COL[m], label=SHORT[m].replace("\n", " "))
        for j, x in enumerate(v):
            ax.text(j + (i - (len(ms) - 1) / 2) * w, x + .004, f"{x:.2f}", ha="center", fontsize=6.8, rotation=90, va="bottom")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}\n(n = {int(((M.method == NM['sup']) & (M.kind == k)).sum())} cells)" for k in kinds]); ax.set_ylim(.5, 1.03); ax.set_ylabel("mean AUROC over the cells"); ax.legend(frameon=False, fontsize=7.4, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.16)); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_title("In-domain vs transfer: supervised is best only in-domain", loc="left", fontsize=11, fontweight="bold"); save(fig, "v2_fig3_in_domain_vs_transfer")


def fig_cd():
    import itertools
    from scipy.stats import friedmanchisquare, rankdata, wilcoxon
    ms = [m for m in (NM["sup"], NM["suplevel"], NM["weak"], NM["v1"], NM["v2"], NM["v2h"], NM["v2b"]) if m in have]; Q05 = {7: 2.949, 6: 2.850, 5: 2.728}
    def analyse(P):
        R = np.array([rankdata(-r) for r in P.values]); avg = R.mean(0); k = P.shape[1]; n = len(P); cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n)); fr = friedmanchisquare(*[P.values[:, j] for j in range(k)]); pv = {}
        for i, j in itertools.combinations(range(k), 2):
            d = P.values[:, i] - P.values[:, j]; pv[(i, j)] = 1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue
        order = sorted(pv, key=pv.get); holm = {}; run = 0.0
        for r, key in enumerate(order):
            run = max(run, min(1.0, pv[key] * (len(order) - r))); holm[key] = run
        return avg, cd, fr, holm
    P_all = M[M.method.isin(ms)].pivot_table(index=["source", "target"], columns="method", values="auroc")[ms]; gen = P_all[[s != t for s, t in P_all.index]]; fig, axs = plt.subplots(2, 1, figsize=(11, 5.8)); fig.subplots_adjust(hspace=.18, top=.9); k = len(ms)
    for ax, (ttl, P) in zip(axs, (("All 25 source x target cells", P_all), ("20 generalisation cells (source != target)", gen))):
        avg, cd, fr, holm = analyse(P); idx = np.argsort(avg); names = [P.columns[i] for i in idx]; ra = avg[idx]; X = lambda r: (r - 1) / (k - 1); ax.set_xlim(-.45, 1.45); ax.set_ylim(-.75, 3.8); ax.axis("off"); ax.set_title(ttl, loc="left", fontsize=10.5, fontweight="bold"); ax.plot([0, 1], [3.0, 3.0], color=INK, lw=1.2); half = (k + 1) // 2
        for r in range(1, k + 1):
            ax.plot([X(r)] * 2, [3.0, 3.12], color=INK, lw=1.2); ax.text(X(r), 3.22, str(r), ha="center", fontsize=8)
        for n_, (nm, r) in enumerate(zip(names, ra)):
            left = n_ < half; y = 2.5 - 0.42 * (n_ if left else k - 1 - n_); xe = -0.04 if left else 1.04; ax.plot([X(r), X(r)], [3.0, y], color=COL[nm], lw=1.2); ax.plot([X(r), xe], [y, y], color=COL[nm], lw=1.2); ax.text(xe + (-.01 if left else .01), y, f"{SHORT[nm].replace(chr(10), ' ')}  ({r:.2f})", ha="right" if left else "left", va="center", fontsize=8)
        pos = {m: i for i, m in enumerate(P.columns)}; groups = []
        for a in range(k):
            b = a
            while b + 1 < k and all(holm[tuple(sorted((pos[names[x]], pos[names[y_]])))] >= 0.05 for x in range(a, b + 2) for y_ in range(x + 1, b + 2)):
                b += 1
            if b > a and not any(a >= g0 and b <= g1 for g0, g1 in groups):
                groups.append((a, b))
        for gi, (a, b) in enumerate(groups):
            y = 3.0 - 0.17 * (gi + 1) - 0.05; ax.plot([X(ra[a]) - .01, X(ra[b]) + .01], [y, y], color=INK, lw=3.2, solid_capstyle="round")
        ax.text(-.45, -.65, f"n = {len(P)} cells; Friedman chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.1g}; Nemenyi CD = {cd:.2f}; bars join methods not significantly different (Wilcoxon, Holm, alpha = .05); cells share sources / targets, so p-values are descriptive", fontsize=7.2, color=MUTED, ha="left")
    fig.suptitle("Critical-difference diagram: ranks of the methods across the cells (1 = best)", x=0.04, ha="left", y=0.97, fontsize=12, fontweight="bold"); save(fig, "v2_fig4_critical_difference")


def fig_loo_holdout():
    loo = pd.read_csv("reports/phase3/segED/strict_loo.csv"); pooled = pd.read_csv("reports/phase3/segED/pooled_final.csv"); hold = pd.read_csv("reports/phase3/holdout_fast.csv"); hold = hold[~hold.component.isin(["Noether heads", "v2 + Noether heads"])].replace({"Noether heads (fast)": "Noether heads", "v2 + Noether heads (fast)": "v2 + Noether heads"}); fig, axs = plt.subplots(1, 2, figsize=(15, 5.2)); fig.subplots_adjust(wspace=.22)
    ax = axs[0]; w = .16; series = [("Supervised\n(mean over the other sources)", loo.supervised_mean_over_other_sources, NM["sup"]), ("Ours supervised-level\n(mean over the other sources)", loo.suplevel_mean_over_other_sources, NM["suplevel"]), ("Ours label-free v1\n(mean over the other sources)", loo.old_labelfree_mean_over_other_sources, NM["v1"]), ("v2 tracker ensemble\n(target dataset unseen)", loo.strict_LOO_tracker_ens4, NM["trk"]), ("v2 + segmenter\n(target dataset unseen)", loo.strict_LOO_fused, NM["v2"])]; x = np.arange(len(loo))
    for i, (lab, v, key) in enumerate(series):
        ax.bar(x + (i - 2) * w, v, w, color=COL[key], label=lab)
        for j, val in enumerate(v):
            ax.text(j + (i - 2) * w, val + .005, f"{val:.2f}", ha="center", fontsize=6.6, rotation=90, va="bottom")
    ax.set_xticks(x); ax.set_xticklabels([LAB[t] for t in loo.target], fontsize=8); ax.set_ylim(.4, 1.06); ax.set_ylabel("AUROC"); ax.legend(frameon=False, fontsize=7.2, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16)); ax.set_title("A  Strict leave-one-dataset-out: target never seen", loc="left", fontsize=10.5, fontweight="bold", pad=16); ax.tick_params(length=0); [ax.spines[k_].set_visible(False) for k_ in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.text(0.99, 1.01, f"mean: supervised {loo.supervised_mean_over_other_sources.mean():.2f} | v1 {loo.old_labelfree_mean_over_other_sources.mean():.2f} | v2 + seg {loo.strict_LOO_fused.mean():.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    ax = axs[1]; comps = [("Noether heads", NM["heads"]), ("tracker", NM["trk"]), ("segmenter", NM["v2"]), ("v2 (gated fusion)", NM["v2"]), ("v2 + Noether heads", NM["v2h"])]; names = ["Noether heads", "tracker", "segmenter", "v2 (gated fusion)", "v2 + Noether heads"]; cols = ["#6b4a99", "#52514e", "#8fb8ea", "#0d7a55", "#8a5cc2"]; ds = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; w = .16
    for i, (nm, c) in enumerate(zip(names, cols)):
        v = [hold[(hold.dataset == d) & (hold.component == nm)].auroc_fresh_positives.iloc[0] for d in ds]; lo = [hold[(hold.dataset == d) & (hold.component == nm)].ci_lo.iloc[0] for d in ds]; hi = [hold[(hold.dataset == d) & (hold.component == nm)].ci_hi.iloc[0] for d in ds]; xs = np.arange(5) + (i - 2) * w; ax.bar(xs, v, w, color=c, label=nm); ax.errorbar(xs, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", ecolor=INK, lw=.8)
    ax.set_xticks(range(5)); ax.set_xticklabels([LAB[d] for d in ds], fontsize=8); ax.set_ylim(.4, 1.05); ax.set_ylabel("AUROC, fresh abnormal hearts vs test normals"); ax.legend(frameon=False, fontsize=7.2, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.16)); ax.set_title("B  Held-out: abnormal hearts no component ever saw", loc="left", fontsize=10.5, fontweight="bold", pad=16); ax.tick_params(length=0); [ax.spines[k_].set_visible(False) for k_ in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    m_ = hold.groupby("component").auroc_fresh_positives.mean(); ax.text(0.99, 1.01, f"mean over datasets: v2 {m_['v2 (gated fusion)']:.3f} | v2 + heads {m_['v2 + Noether heads']:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2); save(fig, "v2_fig5_strict_loo_and_holdout")


def fig_ladder():
    steps = [("raw label-free tracker (v1), chained", .856, "#a7a69f"), ("+ 100-step per-video refinement (v1 pipeline)", .912, "#a7a69f"), ("bigger tracker, ED-only penalty (v2), chained", .889, "#52514e"), ("+ 20-step refinement", .906, "#52514e"), ("ED-trained segmenter, last frame", .941, "#1baf7a"), ("ED-trained segmenter, ES = minimal area (v2)", .958, "#0d7a55"), ("v2 tracker + segmenter", .950, "#0d7a55"), ("+ Noether heads  (v2 + heads)", .960, "#8a5cc2"), ("+ Penrose circuits (weight 1)", .937, "#c2569b"), ("self-trained segmenter (tracker pseudo-labels)", .841, "#e34948")]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, (lab, v, c) in enumerate(steps):
        ax.barh(i, v, color=c, height=.62); ax.text(v + .004, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(steps))); ax.set_yticklabels([s[0] for s in steps], fontsize=8.5); ax.set_ylim(len(steps) - .4, -.6); ax.set_xlim(.75, 1.0); ax.set_xlabel("AUROC on adult VALIDATION (development split)"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_title("How v2 was built: each step on the adult validation split", loc="left", fontsize=11, fontweight="bold"); save(fig, "v2_fig6_development_ladder")


def fig_compute():
    c = json.load(open("reports/phase3/cost_v2.json")); trk, seg25, seg2, hd = c["tracker (24 pairs)"][0], c["segmenter, 25 frames"][0], c["segmenter, ED + ES frames only"][0], c["Noether heads (floating, 3)"][0] if "Noether heads (floating, 3)" in c else c["Noether heads (3, floating)"][0]
    rows = [("Supervised R(2+1)D-18", [(65.7, "#2a78d6", "R(2+1)D")], "31.3 M params · 3.6 ms"), ("Label-free v1 (100-step refinement)", [(10.7, "#52514e", "tracker"), (240, "#eb6834", "refinement"), (3.45, "#8a5cc2", "heads")], "≥ 254 GMACs · ~670 ms · 0.58 M params"), ("v2 tracker only", [(trk, "#52514e", "tracker")], f"{trk:.0f} GMACs"), ("v2 tracker + segmenter (ES = min area)", [(trk, "#52514e", ""), (seg25, "#1baf7a", "segmenter, 25 frames")], f"{trk + seg25:.0f} GMACs"), ("v2 + Noether heads", [(trk, "#52514e", ""), (seg25, "#1baf7a", ""), (hd, "#8a5cc2", "heads")], f"{trk + seg25 + hd:.0f} GMACs · 25.3 M params"), ("v2 + heads, 2-frame segmenter (last-frame readout)", [(trk, "#52514e", ""), (seg2, "#1baf7a", ""), (hd, "#8a5cc2", "")], f"{trk + seg2 + hd:.0f} GMACs (adult VAL 0.945 vs 0.958)")]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    for i, (lab, parts, note) in enumerate(rows):
        left = 0
        for v, col, tag in parts:
            ax.barh(i, v, left=left, color=col, height=.58, label=tag if tag and i < 6 else None); left += v
        ax.text(left + 4, i, note, va="center", fontsize=8.3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.set_ylim(len(rows) - .4, -.6); ax.set_xlim(0, 420); ax.set_xlabel("multiply-accumulates per video (GMACs), 25 frames x 112 x 112; counted for convolutions and matrix products only"); h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h)); ax.legend(d.values(), d.keys(), frameon=False, fontsize=7.8, loc="lower right"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True); ax.annotate("lower is better", xy=(0.99, 1.02), xycoords="axes fraction", ha="right", fontsize=8.5, fontweight="bold"); ax.set_title("Inference compute: v2 has no per-video optimisation", loc="left", fontsize=11, fontweight="bold", pad=14); save(fig, "v2_fig7_compute")


def fig_hmcqu():
    r4 = json.load(open("reports/hmcqu/results_r100.json"))["methods"]; reg = json.load(open("reports/hmcqu/regional.json")); sg = json.load(open("reports/hmcqu/seg_eval.json")); v2r = json.load(open("reports/hmcqu/v2_regional.json")); a2 = json.load(open("reports/hmcqu/a2c_results.json"))["methods"]; ws = json.load(open("reports/hmcqu/weaksup2.json"))
    # A2C zero-shot regional AUROC of the v2 heads (score = minus the mean z-break; label order by the septum-left assignment)
    f2 = np.load("data/cache/hmcqu_a2c_feats.npz", allow_pickle=True); v2f = np.load("data/cache/hmcqu_v2feats_a2c.npz"); L2 = f2["labels"]; cent = f2["cent"]; n = len(L2); A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
    from sklearn.metrics import roc_auc_score as ra
    Sh = np.take_along_axis(-v2f["Hz"].mean(2), A, 1); a2_heads_reg = ra(L2.ravel(), (Sh - Sh.mean(1, keepdims=True)).ravel()); a2_heads_pat = ra(L2.any(1), Sh.mean(1))
    fig, axs = plt.subplots(1, 4, figsize=(21, 5.4), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1, 1], wspace=.62))
    def bars(ax, items, title, xlabel):
        for i, (lab, vals, col) in enumerate(items):
            for j, v in enumerate(vals):
                if v is None:
                    continue
                ax.barh(i + (j - .5) * .38, v, height=.36, color=col, alpha=1 if j == 0 else .5, hatch=None if j == 0 else "//", edgecolor=SURF); ax.text(v + .004, i + (j - .5) * .38, f"{v:.2f}", va="center", fontsize=7.4)
        ax.axvline(.5, color=MUTED, lw=1); ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items], fontsize=7.8); ax.set_ylim(len(items) - .4, -.6); ax.set_xlim(.45, 1.0 if "Patient" in title else .75); ax.set_xlabel(xlabel); ax.set_title(title, loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    pat = [("EchoNet zero-shot EF", [r4["ouyang_zeroshot_EF_global"]["patient_any_MI_auroc_mean_over_segments"], a2["EchoNet (Ouyang) zero-shot EF (global)"]["all"]["patient_mean"]], "#2a78d6"), ("EchoNet fine-tuned (CV)", [r4["ouyang_finetuned_cv"]["patient_any_MI_auroc_mean_over_segments"], a2["EchoNet (Ouyang) fine-tuned (CV)"]["all"]["patient_mean"]], "#5b95de"), ("Ours v1 (heads + circuits)", [r4["fused"]["patient_any_MI_auroc_mean_over_segments"], a2["label-free fused (heads + circuits)"]["all"]["patient_mean"]], "#a7a69f"), ("Ours v2: segmenter area", [sg["a4c"]["methods"]["segmenter area change (global)"]["all"]["patient"], sg["a2c"]["methods"]["segmenter area change (global)"]["all"]["patient"]], "#0d7a55"), ("Ours v2: Noether heads", [v2r["v2 Noether heads (per segment)"]["all"]["patient"], a2_heads_pat], "#8a5cc2")]
    bars(axs[0], pat, "A  Patient level (any MI), zero-shot", "AUROC (solid: A4C, hatched: A2C)")
    regi = [("EchoNet fine-tuned (CV)", [reg["all"]["EchoNet fine-tuned (CV)"]["regional"], a2["EchoNet (Ouyang) fine-tuned (CV)"]["all"]["regional"]], "#2a78d6"), ("Ours v1 fused", [reg["all"]["fused (adult-trained, existing)"]["regional"], a2["label-free fused (heads + circuits)"]["all"]["regional"]], "#a7a69f"), ("Ours: contour + template", [0.625, a2["contour displacement + template, shape-only normal_in (ours)"]["all"]["regional"]], "#52514e"), ("Ours v2: segmenter profile", [sg["a4c"]["methods"]["segmenter radial profile + adult template (regional)"]["all"]["regional"], sg["a2c"]["methods"]["segmenter radial profile + adult template (regional)"]["all"]["regional"]], "#0d7a55"), ("Ours v2: Noether heads", [v2r["v2 Noether heads (per segment)"]["all"]["regional"], a2_heads_reg], "#8a5cc2")]
    bars(axs[1], regi, "B  Localisation (regional-only AUROC), zero-shot", "AUROC (solid: A4C, hatched: A2C)")
    for ax, view, ttl in ((axs[2], "a4c", "C  A4C: regional AUROC with few labels"), (axs[3], "a2c", "D  A2C: regional AUROC with few labels")):
        for name, col in (("heads", "#8a5cc2"), ("contour", "#52514e"), ("circuits", "#c2569b"), ("EchoNet (Ouyang) fine-tuned, segment labels", "#2a78d6")):
            d = ws[view][name]; xs = sorted(d, key=int); mean = np.array([d[x]["regional"][0] for x in xs]); sdv = np.array([d[x]["regional"][1] for x in xs]); ax.plot([int(x) for x in xs], mean, "-o", color=col, lw=2, ms=4, label={"heads": "Noether-head latents + logistic", "contour": "contour displacement + logistic", "circuits": "Penrose-circuit latents + logistic"}.get(name, "EchoNet fine-tuned")); ax.fill_between([int(x) for x in xs], mean - sdv, mean + sdv, color=col, alpha=.12, lw=0)
        ax.axhline(.5, color=MUTED, lw=1); ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 80]); ax.set_xticklabels(["5", "10", "20", "40", "80"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("labelled recordings"); ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    axs[2].legend(frameon=False, fontsize=7.2, loc="lower right"); fig.suptitle("HMC-QU (myocardial infarction, per-segment labels): v2 components zero-shot and with a few labels", x=0.06, ha="left", y=1.0, fontsize=12, fontweight="bold"); save(fig, "v2_fig8_hmcqu")


def fig_turing():
    import glob
    d = pd.concat([pd.read_csv(f) for f in glob.glob("reports/phase3/y_test_*_N4096_full_r0_s1_refv2_cv2.csv")]); e = d[d.which.str.startswith("ensemble")].copy(); e["kind"] = ["in-domain" if s_ == t_ else ("same-view" if FAM[s_] == FAM[t_] else "cross-view") for s_, t_ in zip(e.source, e.target)]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1.05], wspace=.3)); ax = axs[0]; kinds = ["in-domain", "same-view", "cross-view", "all"]; cols = {"ensemble_teacher": "#52514e", "ensemble_student": "#8a5cc2", "ensemble_random": "#e1e0d9"}; lab = {"ensemble_teacher": "floating", "ensemble_student": "Boolean (trained switches)", "ensemble_random": "Boolean, random switches (control)"}; w = .17; x0 = 0; ticks = []; names = []
    for ci, (comp, cname) in enumerate((("heads", "Noether heads\n(hybrid: float convolutions + NAND read-out)"), ("circuit", "Penrose circuits\n(pure NAND network)"))):
        for ki, k in enumerate(kinds):
            for wi, wh in enumerate(("ensemble_teacher", "ensemble_student", "ensemble_random")):
                dd = e[(e.component == comp) & (e.which == wh)]; v = dd.auroc.mean() if k == "all" else dd[dd.kind == k].auroc.mean(); xx = x0 + ki + (wi - 1) * w * 1.1; ax.bar(xx, v, w, color=cols[wh], label=lab[wh] if (ci == 0 and ki == 0) else None, edgecolor=MUTED if wh == "ensemble_random" else None, lw=.6); ax.text(xx, v + .006, f"{v:.2f}", ha="center", fontsize=5.6, rotation=90, va="bottom")
        ticks += [x0 + i for i in range(4)]; names += kinds; ax.text(x0 + 1.5, 1.02, cname, ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK2); x0 += 5
    ax.set_xticks(ticks); ax.set_xticklabels(names, fontsize=7.6, rotation=30, ha="right"); ax.set_ylim(0, 1.0); ax.set_ylabel("AUROC (EF<40 vs ≥50), mean over cells"); ax.legend(frameon=False, fontsize=7.4, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=1); ax.set_title("A  Boolean students vs their floating teachers (v2, TEST cells)", loc="left", fontsize=10, fontweight="bold", pad=34); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = axs[1]
    for comp, col, mk in (("heads", "#8a5cc2", "o"), ("circuit", "#c2569b", "s")):
        t_ = e[(e.component == comp) & (e.which == "ensemble_teacher")].set_index(["source", "target"]).auroc; s_ = e[(e.component == comp) & (e.which == "ensemble_student")].set_index(["source", "target"]).auroc; ax.scatter(t_.values, s_.reindex(t_.index).values, color=col, marker=mk, s=34, label={"heads": "Noether heads", "circuit": "Penrose circuits"}[comp], alpha=.85, edgecolor=SURF)
    ax.plot([.2, 1], [.2, 1], color=MUTED, lw=1); ax.plot([.2, 1], [.16, .8], color=MUTED, lw=.8, ls="--"); ax.text(.98, .78, "80% retention (gate)", fontsize=7, color=MUTED, ha="right"); ax.set_xlim(.2, 1.0); ax.set_ylim(.2, 1.0); ax.set_xlabel("floating teacher AUROC"); ax.set_ylabel("Boolean student AUROC"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title("B  Per cell: retention of the floating AUROC", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = axs[2]; ax.axis("off"); m2 = M.groupby("method").auroc.mean(); fh = m2.get(NM["v2h"], np.nan); fb = m2.get(NM["v2b"], np.nan)
    txt = ["C  What the Boolean parts cost and give", "", "Noether heads, per video (3 heads x 150 segment-frames):", "  floating:  3.45 GMACs convolutions + 0.12 MMACs read-out", "  hybrid Boolean: the 3.45 GMACs stay floating point;", "  the read-out becomes 11.1 M NAND evaluations + 0.9 M comparators", "  (24.6 k switch bits instead of 71 k weights)", "", "Penrose circuits, per video (3 circuits x 6 segments x 25 frames):", "  floating: 0.12 MMACs;  Boolean: 0.46 M NAND evaluations + 14 k comparators", "  (1.5 k switch bits)", "", f"mean over the 25 cells:  v2 + floating heads {fh:.3f}  |  v2 + Boolean heads {fb:.3f}", "", "A random-switch Boolean read-out already reaches nearly the same AUROC for the heads:", "the frozen floating convolutions carry the signal; the trained switches add little there.", "The circuits' students beat their teachers (a regularising effect of the distillation),", "random switches fall below chance (0.42), so the trained switches matter for the circuits."]
    for i, t in enumerate(txt):
        ax.text(0, 1 - i * .052, t, va="top", fontsize=8.6 if i else 10, fontweight="bold" if i == 0 else "normal", color=INK)
    fig.suptitle("Turing substrate: Boolean (NAND + switches) versions of the v2 Noether heads and Penrose circuits", x=0.06, ha="left", y=1.02, fontsize=12, fontweight="bold"); save(fig, "v2_fig9_turing_boolean")


def fig_wall():
    from scripts.hcm_tables import table
    Tr, Te = table("train"), table("test"); Tr["thick_mean_g"] = Tr.thickening; Te["thick_mean_g"] = Te.thickening; gs = ["HCM", "DCM", "MINF", "RV"]
    def ring(split, T):
        R = np.load(f"reports/phase3/hcm/acdc_ring_{split}.npz"); df = pd.DataFrame({"absdiv_k7": R["F"][:, list(R["names"]).index("absdiv_k7")], "p": R["patient"]}).groupby("p").mean(); return T.join(df)
    Tr, Te = ring("train", Tr), ring("test", Te)
    def dens(cols, T, shrink=.3):
        nor = Tr[Tr.g == "NOR"][cols].values; mu = nor.mean(0); sd = nor.std(0) + 1e-9; C = np.cov(((nor - mu) / sd).T) * (1 - shrink) + shrink * np.eye(len(cols)) if len(cols) > 1 else np.eye(1); Z = (T[cols].values - mu) / sd; return np.einsum("ij,ij->i", Z @ np.linalg.inv(C), Z)
    from sklearn.metrics import roc_auc_score as AU
    S = {"one-sided v2 score (tracker area change)": Te.fac.values, "EF-proxy normal-range density": dens(["fac"], Te), "A  EF proxy + static wall ratio": dens(["fac", "h_over_r_ed"], Te), "B  EF proxy + tracked thickening + wall divergence": dens(["fac", "thickening", "div_myo"], Te), "B + regional thickness spread": dens(["fac", "thickening", "div_myo", "h_std"], Te), "RING  EF proxy + field divergence in a ring around the outline (no annotation)": dens(["fac", "absdiv_k7"], Te)}
    cols = ["#9c9a92", "#bdb9a8", "#6aa6d8", "#2f6fb0", "#1b3f73", "#d0743c"]; fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.25)); ax = axs[0]; w = .13
    for ki, (k, sc) in enumerate(S.items()):
        v = []
        for g in gs:
            m = Te.g.isin([g, "NOR"]).values; v.append(AU((Te.g[m] == g).values.astype(int), sc[m]))
        v.append(AU((Te.g != "NOR").values.astype(int), sc)); xs = np.arange(5) + (ki - 2.5) * w * 1.08; ax.bar(xs, v, w, color=cols[ki], label=k)
        for x_, v_ in zip(xs, v):
            ax.text(x_, v_ + .008, f"{v_:.2f}", ha="center", fontsize=6.2, rotation=90, va="bottom")
    ax.axhline(.5, color=MUTED, lw=.8, ls="--"); ax.set_xticks(range(5)); ax.set_xticklabels(["HCM\n(high EF)", "DCM", "MINF", "RV", "all abnormal"], fontsize=9); ax.set_ylim(.4, 1.12); ax.set_ylabel("AUROC vs normal hearts (patient level)"); ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2); ax.set_title("A  ACDC test, 10 patients per group", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[q].set_visible(False) for q in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = axs[1]; gc = {"NOR": "#2f6fb0", "HCM": "#d0743c", "DCM": "#7a7a7a", "MINF": "#5aa17f", "RV": "#c2569b"}
    for g in ("NOR", "DCM", "MINF", "RV", "HCM"):
        d = Te[Te.g == g]; ax.scatter(-d.fac, d.h_over_r_ed, s=46, color=gc[g], label=g, alpha=.9, edgecolor=SURF)
    ax.set_xlabel("tracked cavity shrinkage (EF proxy; right = stronger contraction)"); ax.set_ylabel("ED wall thickness / cavity radius"); ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(.5, -.14)); ax.set_title("B  Why high EF is separable here: wall thickness", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[q].set_visible(False) for q in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    fig.suptitle("Wall-based two-sided flag (ACDC cine MRI; normals-only density; B / A use the given ED myocardium annotation, RING does not)", x=0.06, ha="left", y=1.02, fontsize=12, fontweight="bold"); save(fig, "v2_fig10_wall_flag")


def fig_lvh():
    from sklearn.metrics import roc_auc_score as AU
    from scripts.lvh_est import e_argmax, e_steep
    Z = np.load("reports/phase3/lvh/profiles.npz"); m = pd.read_csv("reports/phase3/lvh/profiles_meta.csv"); m["est_sept"] = e_steep(Z["sept"]); m["est_post"] = e_argmax(Z["post"]); t = pd.read_csv("reports/phase3/lvh/track2.csv"); to = pd.read_csv("reports/phase3/lvh/track.csv"); ec = np.load("reports/phase3/lvh/echoclip.npz"); S = pd.DataFrame(ec["S"], index=ec["names"]); m = m.merge(t.drop(columns=["split", "IVSd", "LVPWd", "LVIDd", "LVIDs"]), on="name", how="left"); m = m.merge(to[["name", "FS_pred"]].rename(columns={"FS_pred": "FS_old"}), on="name", how="left")
    Sr = S.reindex(m.name); m["eclip"] = (Sr[0] - Sr[3]).values; D_, S_ = m.LVIDd, m.LVIDs; m["EFt"] = (7 * D_ ** 3 / (2.4 + D_) - 7 * S_ ** 3 / (2.4 + S_)) / (7 * D_ ** 3 / (2.4 + D_)) * 100; tr = m[(m.split == "train") & (m.IVSd <= 1.1) & (m.LVPWd <= 1.1) & (m.EFt >= 50)]
    def dens(cols, T, sh=.3):
        X = tr[cols].dropna().values; mu = X.mean(0); sd = X.std(0) + 1e-9; C = np.cov(((X - mu) / sd).T) * (1 - sh) + sh * np.eye(len(cols)) if len(cols) > 1 else np.eye(1); Zs = (T[cols].values - mu) / sd; return np.einsum("ij,ij->i", Zs @ np.linalg.inv(C), Zs)
    def task(T, kind):
        if kind == "LVH":
            return (T.IVSd >= 1.3).values, (T.IVSd <= 1.0).values
        if kind == "severe":
            return (T.IVSd >= 1.5).values, (T.IVSd <= 1.0).values
        return ((T.EFt >= 75) | ((T.LVIDd - T.LVIDs) / T.LVIDd >= .45)).values, ((T.IVSd <= 1.1) & (T.LVPWd <= 1.1) & (T.EFt >= 50) & (T.EFt < 70)).values
    meth = {"static septal estimate": (["est_sept"], "#2f6fb0"), "static septum + posterior": (["est_sept", "est_post"], "#1b3f73"), "+ tracked motion (PLAX-trained tracker)": (["est_sept", "est_post", "sept_absdiv", "sept_thick", "FS_pred"], "#d0743c")}
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[1, 1.5, 1], wspace=.3)); ax = axs[0]; v = m[m.split == "val"]; ax.scatter(v.IVSd, v.est_sept, s=8, color="#2f6fb0", alpha=.45, edgecolor="none"); ax.set_xlim(.3, 2.2); ax.set_ylim(0, 3); ax.set_xlabel("measured septal thickness IVSd (cm)"); ax.set_ylabel("image-based estimate (cm, steepest drop)"); ax.text(.02, .96, f"VAL n={len(v)}   r = {np.corrcoef(v.IVSd, v.est_sept)[0,1]:.2f}\nposterior wall r = {np.corrcoef(v.LVPWd, v.est_post)[0,1]:.2f}", transform=ax.transAxes, va="top", fontsize=9); ax.set_title("A  Wall thickness from the image (no training)", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = axs[1]; kinds = [("LVH", "LVH\nIVSd >= 1.3"), ("severe", "severe LVH\nIVSd >= 1.5"), ("hyperdyn", "hyperdynamic\nFS >= .45 or EF >= 75")]; w = .085; names = list(meth) + ["EchoCLIP zero-shot (LVH prompt)"]; cols = [meth[k][1] for k in meth] + ["#9c9a92"]
    for ki, (kind, _) in enumerate(kinds):
        for mi, nme in enumerate(names):
            for si, sp in enumerate(("val", "test")):
                T = m[m.split == sp].reset_index(drop=True); pos, neg = task(T, kind); kk = pos | neg
                if nme.startswith("EchoCLIP"):
                    if kind == "hyperdyn":
                        continue
                    sc = T.eclip.values
                else:
                    sc = dens(meth[nme][0], T)
                x = ki * 1.35 + (mi - 1.5) * w * 2.2 + (si - .5) * w * 1.02; kk = kk & ~np.isnan(sc); a_ = AU(pos[kk], sc[kk]); ax.bar(x, a_, w, color=cols[mi], alpha=1 if sp == "test" else .45, label=nme if (ki == 0 and sp == "test") else None); ax.text(x, a_ + .006, f"{a_:.2f}", ha="center", fontsize=6, rotation=90, va="bottom")
    ax.axhline(.5, color=MUTED, lw=.8, ls="--"); ax.set_xticks([0, 1.35, 2.7]); ax.set_xticklabels([k[1] for k in kinds], fontsize=8.5); ax.set_ylim(.4, 1.12); ax.set_ylabel("AUROC (normal-range density, normals only)"); ax.legend(frameon=False, fontsize=7.4, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2); ax.set_title("B  EchoNet-LVH (PLAX): light = VAL, dark = TEST", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = axs[2]; v = m[(m.split == "val")].dropna(subset=["FS_pred", "FS_old"]); fs = (v.LVIDd - v.LVIDs) / v.LVIDd; ax.scatter(fs, v.FS_old, s=7, color="#9c9a92", alpha=.4, label=f"A4C-trained tracker  r = {np.corrcoef(fs, v.FS_old)[0,1]:.2f}", edgecolor="none"); ax.scatter(fs, v.FS_pred, s=7, color="#d0743c", alpha=.45, label=f"PLAX-trained tracker  r = {np.corrcoef(fs, v.FS_pred)[0,1]:.2f}", edgecolor="none"); ax.set_xlabel("measured fractional shortening"); ax.set_ylabel("tracked fractional shortening (LVID endpoints)"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title("C  Tracked contraction on PLAX (VAL)", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    fig.suptitle("PLAX echo with measured wall thickness (EchoNet-LVH): the wall estimate detects hypertrophy, tracked motion adds nothing", x=0.06, ha="left", y=1.02, fontsize=12, fontweight="bold"); save(fig, "v2_fig11_lvh_plax")


def fig_highef():
    rows = [("one-sided score: tracker + gated segmenter + heads", .849, .683), ("+ ED cavity eccentricity (two-sided rule)", .882, .710), ("+ image-based wall thickness", .638, .569), ("+ ring divergence", .665, .532), ("full-cycle Penrose circuit, temporal contrast", .680, .555), ("full-cycle Penrose circuit, reconstruction error", .677, None), ("heart rate / systolic timing (CV)", .54, None), ("EchoCLIP zero-shot EF (judge)", .759, .752)]
    fig, axs = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=.55)); ax = axs[0]; y = np.arange(len(rows))[::-1]
    for yi, (n, v, t) in zip(y, rows):
        ax.plot([v, t] if t else [v, v], [yi, yi], color=GRID, lw=2, zorder=1); ax.scatter([v], [yi], s=60, facecolor="none", edgecolor="#2f6fb0", lw=1.6, zorder=3)
        if t:
            ax.scatter([t], [yi], s=60, color="#d0743c", zorder=3)
    ax.axvline(.85, color=MUTED, lw=1, ls="--"); ax.text(.856, 3.6, "A4C single-plane\nceiling ~0.85\n(perfect masks, CAMUS)", fontsize=7.5, color=MUTED, va="center"); ax.axvline(.5, color=MUTED, lw=.8, ls=":"); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.set_xlim(.45, 1.0); ax.set_xlabel("AUROC, EF >= 70 vs EF 50-65, adult echo"); ax.scatter([], [], s=60, facecolor="none", edgecolor="#2f6fb0", lw=1.6, label="VAL (design chosen here)"); ax.scatter([], [], s=60, color="#d0743c", label="TEST (run once)"); ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.set_title("A  High EF alone on echo (adult)", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = axs[1]; R = [("ACDC HCM (high EF)\none-sided score", .76), ("ACDC HCM\nring-divergence flag", .92), ("ACDC all abnormal\nring-divergence flag", .958), ("PLAX LVH (IVSd>=1.3)\nstatic wall estimate, VAL", .856), ("PLAX LVH\nstatic wall estimate, TEST", .905), ("PLAX severe LVH\nstatic + posterior, TEST", .959)]; y = np.arange(len(R))[::-1]; ax.barh(y, [r[1] for r in R], color=["#9c9a92", "#d0743c", "#d0743c", "#2f6fb0", "#2f6fb0", "#1b3f73"], height=.6)
    for yi, (n, v) in zip(y, R):
        ax.text(v + .008, yi, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in R], fontsize=8.5); ax.set_xlim(.4, 1.05); ax.axvline(.5, color=MUTED, lw=.8, ls=":"); ax.set_xlabel("AUROC vs normal hearts"); ax.set_title("B  Structural abnormality with high EF: detectable", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    fig.suptitle("High EF as abnormal: where the method stands", x=0.02, ha="left", y=1.02, fontsize=12, fontweight="bold"); save(fig, "v2_fig12_high_ef_status")


def fig_penrose():
    import json
    from sklearn.metrics import roc_auc_score as AU
    J = json.load(open("reports/phase3/penrose_heads.json")); fr = [0.1, 0.25, 1.0]; cols = {"shared": "#2f6fb0", "independent": "#9c9a92", "grown": "#d0743c"}; lab = {"shared": "one shared head copied to every wedge (replication)", "independent": "6 independent heads", "grown": "grown replication (split if held-out loss improves)"}
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1], wspace=.32))
    for ai, (key, ttl) in enumerate((("val_auroc", "A  Global: adult VAL AUROC (EF<40 vs >=50)"), ("hmcqu_regional", "B  Regional: HMC-QU MI segments"))):
        ax = axs[ai]
        for kind in cols:
            ax.plot([int(f * 100) for f in fr], [J[f"{kind}|{f}"][key] for f in fr], "-o", color=cols[kind], label=lab[kind], lw=2, ms=6)
            for f in fr:
                ax.text(int(f * 100) + 2, J[f"{kind}|{f}"][key], f"{J[f'{kind}|{f}'][key]:.2f}", fontsize=7, color=cols[kind], va="center")
        ax.axhline(.5, color=MUTED, lw=.8, ls=":"); ax.set_xlabel("% of the 300 normal training windows"); ax.set_xscale("log"); ax.set_xticks([10, 25, 100]); ax.set_xticklabels(["10", "25", "100"]); ax.set_ylabel("AUROC"); ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
        if ai == 0:
            ax.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax = axs[2]; rng = np.random.default_rng(0); vals = []
    for nl in (3, 6, 12):
        d = np.load(f"reports/phase3/penrose_heads_scores_NL{nl}.npz"); efv, L = d["efv"], d["L"]; m = (efv < 40) | (efv >= 50); v = d["val"].mean(0); hm = d["hm"].mean(0); n = len(L); b = [AU(L[j].ravel(), (hm[j] - hm[j].mean(1, keepdims=True)).ravel()) for j in (rng.integers(0, n, n) for _ in range(200))]; vals.append((2 * nl, AU(efv[m] < 40, v[m]), AU(L.ravel(), (hm - hm.mean(1, keepdims=True)).ravel()), np.percentile(b, 2.5), np.percentile(b, 97.5)))
    x = np.arange(3); ax.bar(x - .18, [v[1] for v in vals], .34, color="#2f6fb0", label="adult VAL (global)"); ax.bar(x + .18, [v[2] for v in vals], .34, color="#1b3f73", label="HMC-QU regional", yerr=[[v[2] - v[3] for v in vals], [v[4] - v[2] for v in vals]], capsize=3, ecolor="#52514e")
    for xi, v in zip(x, vals):
        ax.text(xi - .18, v[1] + .008, f"{v[1]:.3f}", ha="center", fontsize=8); ax.text(xi + .18, v[4] + .008, f"{v[2]:.3f}", ha="center", fontsize=8)
    ax.axhline(.5, color=MUTED, lw=.8, ls=":"); ax.set_xticks(x); ax.set_xticklabels([f"{v[0]} wedges" for v in vals]); ax.set_ylim(.4, 1.0); ax.set_ylabel("AUROC (3-seed ensemble of one shared head)"); ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.set_title("C  More copies, finer wedges", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    fig.suptitle("Penrose replication on the Noether heads: one shared head copied around the wall is what works", x=0.06, ha="left", y=1.02, fontsize=12, fontweight="bold"); save(fig, "v2_fig13_penrose_replication")


def fig_baselines():
    import matplotlib.colors as mcolors
    m = pd.read_csv("reports/phase3/v2_matrix_long.csv"); b = pd.read_csv("reports/phase4/matrix_bl/baseline_cells_long.csv"); FAMd = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
    keep = {"Supervised": "EchoNet R(2+1)D-18 (Ouyang)", "Ours v2 + Noether heads": "Ours: v2 + Noether heads"}; m = m[m.method.isin(keep)].assign(method=lambda d: d.method.map(keep))[["method", "source", "target", "auroc", "lo", "hi"]]; D = pd.concat([m, b[["method", "source", "target", "auroc", "lo", "hi"]]], ignore_index=True); D["kind"] = ["in-domain" if s_ == t_ else ("same-view" if FAMd[s_] == FAMd[t_] else "cross-view") for s_, t_ in zip(D.source, D.target)]
    meth = list(D.groupby("method").auroc.mean().sort_values().index); ours = "Ours: v2 + Noether heads"; col = {k: "#9c9a92" for k in meth}; col.update({"EchoNet R(2+1)D-18 (Ouyang)": "#1f4e9e", ours: "#c8202f", "EchoCLIP encoder + head": "#f0c14b", "EchoFM encoder + head": "#e09a00", "ResNet-18 + Transformer": "#046a38", "3D ResNet-18 (Kinetics)": "#6fae8a", "Supervised U-Net (ED/ES masks)": "#1c2b4a", "Video Swin-T (Kinetics)": "#8a8a84"})
    rng = np.random.default_rng(0); fig = plt.figure(figsize=(14.5, 9.0)); gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], width_ratios=[1.1, 1.0, 1.0], hspace=.42, wspace=.32)
    ax = fig.add_subplot(gs[0, 0]); yy = np.arange(len(meth))
    for yi, k in zip(yy, meth):
        v = D[D.method == k].auroc.values; mu = v.mean(); bs = [rng.choice(v, len(v)).mean() for _ in range(500)]; lo, hi = np.percentile(bs, [2.5, 97.5]); ax.plot([lo, hi], [yi, yi], color=col[k], lw=2.2, alpha=.6); ax.scatter([mu], [yi], s=70 if k == ours else 48, color=col[k], zorder=3, edgecolor="white"); ax.text(hi + .01, yi, f"{mu:.3f}", va="center", fontsize=8, fontweight="bold" if k == ours else "normal", color=col[k] if k in (ours,) else INK)
    ax.set_yticks(yy); ax.set_yticklabels(meth, fontsize=8.4); ax.set_xlim(.55, 1.0); ax.axvline(.5, color=MUTED, lw=.6, ls=":"); ax.set_xlabel("mean AUROC over the 25 source x target test cells (95% CI over cells)"); ax.set_title("A  All methods, all cells", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax = fig.add_subplot(gs[0, 1:]); kinds = ["in-domain", "same-view", "cross-view"]; wd = .8 / len(meth)
    for mi, k in enumerate(meth):
        v = [D[(D.method == k) & (D.kind == kd)].auroc.mean() for kd in kinds]; ax.bar(np.arange(3) + (mi - (len(meth) - 1) / 2) * wd, v, wd * .92, color=col[k], label=k, alpha=1 if k in (ours, "EchoNet R(2+1)D-18 (Ouyang)") else .85)
        for xi, vi in zip(np.arange(3) + (mi - (len(meth) - 1) / 2) * wd, v):
            ax.text(xi, vi + .006, f"{vi:.2f}".lstrip("0"), ha="center", fontsize=6.2, rotation=90, va="bottom")
    ax.set_xticks(range(3)); ax.set_xticklabels(["in-domain (5 cells)", "same view (8 cells)", "cross view (12 cells)"], fontsize=9); ax.set_ylim(.5, 1.2); ax.set_ylabel("mean AUROC"); ax.legend(frameon=False, fontsize=6.8, ncol=4, loc="upper center"); ax.set_title("B  In-domain vs transfer", loc="left", fontsize=10, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    order = [ours, "EchoNet R(2+1)D-18 (Ouyang)"] + [k for k in meth[::-1] if k not in (ours, "EchoNet R(2+1)D-18 (Ouyang)")]; sub = gs[1, :].subgridspec(2, 4, wspace=.12, hspace=.55); names = {"adult": "Adult\nA4C", "ped_a4c": "Ped\nA4C", "ped_psax": "Ped\nPSAX", "camus": "CAMUS", "acdc": "ACDC"}; DSo = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]
    for i, k in enumerate(order[:8]):
        a = fig.add_subplot(sub[i // 4, i % 4]); M = np.full((5, 5), np.nan)
        for r_, s_ in enumerate(DSo):
            for c_, t_ in enumerate(DSo):
                q = D[(D.method == k) & (D.source == s_) & (D.target == t_)]
                if len(q):
                    M[r_, c_] = q.auroc.values[0]
        a.imshow(M, cmap=mcolors.LinearSegmentedColormap.from_list("pt", [(0, "#e09a00"), (0.5, "#f7f2e4"), (1, "#1f4e9e")]), vmin=0, vmax=1); a.set_xticks(range(5)); a.set_yticks(range(5)); a.set_xticklabels([names[d][:6].replace("\n", "") for d in DSo], fontsize=5.8, rotation=40, ha="right"); a.set_yticklabels([names[d].replace("\n", " ") for d in DSo] if i % 4 == 0 else [], fontsize=6); a.tick_params(length=0)
        for r_ in range(5):
            for c_ in range(5):
                if not np.isnan(M[r_, c_]):
                    a.text(c_, r_, f"{M[r_, c_]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.2, color="white" if M[r_, c_] > .8 else INK, fontweight="bold" if r_ == c_ else "normal")
        a.set_title(k + f"  ({np.nanmean(M):.3f})", fontsize=7.4, fontweight="bold", color=col[k] if k == ours else INK, loc="left")
    fig.text(0.07, 0.512, "C  Source x target matrices (rows: trained on, columns: tested on; AUROC EF<40 vs >=50; official test splits)", fontsize=10, fontweight="bold", color=INK); save(fig, "v2_fig14_baselines")


if __name__ == "__main__":
    which = sys.argv[1:] or ["matrices", "diff", "kinds", "cd", "loo", "ladder", "compute", "hmcqu", "turing", "wall", "lvh", "highef", "penrose", "baselines"]
    for w in which:
        {"matrices": fig_matrices, "diff": fig_diff, "kinds": fig_kinds, "cd": fig_cd, "loo": fig_loo_holdout, "ladder": fig_ladder, "compute": fig_compute, "hmcqu": fig_hmcqu, "turing": fig_turing, "wall": fig_wall, "lvh": fig_lvh, "highef": fig_highef, "penrose": fig_penrose, "baselines": fig_baselines}[w]()
    print("written to", OUT)
