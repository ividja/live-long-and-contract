"""Paper figures in the Portuguese palette (azulejo blue, flag red, flag green, gold, navy): fig_sensitivity (gate threshold, head weight, replication vs data, number of wedges, outline / noise / frame-rate robustness) and fig_extension (structural abnormality with high EF: ACDC flag, PLAX wall estimate). Usage: .venv/bin/python -m scripts.paper_figures -> paper/figures/*.{png,pdf}"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, RED, GREEN, GOLD, NAVY, GREY, GRID = "#1f4e9e", "#c8202f", "#046a38", "#e09a00", "#1c2b4a", "#8a8a84", "#e6e3da"; PT = LinearSegmentedColormap.from_list("pt", [(0, "#e09a00"), (0.5, "#f7f2e4"), (1, "#1f4e9e")])



def clean(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.tick_params(length=2.5, width=0.5); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)


def letter(ax, t):
    ax.text(-0.14, 1.12, t, transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY, va="bottom")


import glob
from sklearn.metrics import roc_auc_score as AU2
SEEDS = range(5); DSs = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; zs_ = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); nz_ = lambda a: np.where(np.isnan(a), 0, a)


def cell_auc(sc, ef, g, tgt):
    ok = ~np.isnan(sc); df = pd.DataFrame(dict(s=sc[ok], ef=ef[ok], g=g[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(AU2(df.ef[k] < 40, df.s[k]))


def sweep(fn):
    """fn(a, b, h, dice) -> score; returns per-seed 25-cell mean AUROC"""
    out = []
    for sd in SEEDS:
        v = []
        for s_ in DSs:
            for t_ in DSs:
                z = np.load(f"reports/phase3/seeds/s{sd}_{s_}_{t_}.npz", allow_pickle=True); v.append(cell_auc(fn(zs_(z["fac"]), nz_(zs_(-z["segf"])), nz_(zs_(z["heads"])), float(z["dice"])), z["ef"], z["group"], t_))
        out.append(np.mean(v))
    return np.array(out)


def band(ax, x, ys, color, label=None, marker="o"):
    ys = np.array(ys); m_, s_ = ys.mean(0), ys.std(0, ddof=1); ax.fill_between(x, m_ - s_, m_ + s_, color=color, alpha=0.18, lw=0); ax.plot(x, m_, "-" + marker, color=color, lw=1.6, ms=4.2, label=label)


import pandas as pd
from scripts.paper_hmcqu_panels import draw_dist, draw_scatter  # noqa: E402
fig = plt.figure(figsize=(7.4, 3.6)); gs = fig.add_gridspec(2, 6, wspace=1.0, hspace=0.85, left=0.07, right=0.995, top=0.93, bottom=0.12)
FT = pd.read_csv("reports/rev_flow/flow_table.csv"); FA = FT[FT.metric == "auc"].groupby("variant").value.mean(); FPT = FT[FT.metric == "auc"].pivot_table(index="variant", columns="target", values="value")
ax = fig.add_subplot(gs[0, 0:2]); wv = [("win9", 9), ("human", 15), ("win21", 21), ("win31", 31)]; ax.plot(range(4), [FA[v] for v, _ in wv], "-o", color=GREEN, lw=1.6, ms=4.2)
[ax.plot(range(4), [FPT.loc[v, t_] for v, _ in wv], "-", color=GREEN, lw=0.6, alpha=0.35) for t_ in FPT.columns]; ax.scatter([1], [FA["human"]], s=60, facecolor="none", edgecolor=RED, lw=1.4, zorder=5); ax.set_xticks(range(4)); ax.set_xticklabels([str(k) for _, k in wv]); ax.set_ylabel("AUROC"); ax.set_xlabel(r"Flow window size $\omega$ (px)"); ax.set_ylim(0.8, 1.0); clean(ax); letter(ax, "a"); ax.set_xlim(-0.2, 3.2)
ax = fig.add_subplot(gs[0, 2:4]); lv = [("human", "Farneback"), ("dis_ultrafast", "DIS\nultrafast"), ("dis_fast", "DIS\nfast"), ("dis_medium", "DIS\nmedium")]; xs_ = np.arange(len(lv))
ax.bar(xs_, [FA[v] for v, _ in lv], 0.6, color=[RED] + [BLUE] * (len(lv) - 1)); [ax.scatter([x_] * len(FPT.columns), [FPT.loc[v, t_] for t_ in FPT.columns], s=16, facecolor="white", edgecolor=NAVY, linewidths=0.8, zorder=4, clip_on=False) for x_, (v, _) in zip(xs_, lv)]
[ax.text(x_, 0.757, f"{FA[v]:.3f}"[1:], ha="center", va="bottom", fontsize=5.8, color="white", fontweight="bold") for x_, (v, _) in zip(xs_, lv)]; ax.set_xticks(xs_); ax.set_xticklabels([n_ for _, n_ in lv], fontsize=5.8); ax.set_xlabel("Classical flow algorithm (no training)"); ax.set_ylim(0.75, 1.0); clean(ax); letter(ax, "b")
#
RJ = {s_: {nl: json.load(open(f"reports/phase3/penrose_heads_NL{nl}_s{s_}.json")) for nl in (3, 6, 12)} for s_ in SEEDS}; fr = [0.1, 0.25, 1.0]
ax = fig.add_subplot(gs[0, 4:6])
for kind, c, lab in (("shared", RED, "Shared circuit $\\mathit{(Ours)}$"), ("grown", GOLD, "Grown circuits"), ("independent", GREY, "Six separate circuits")):
    band(ax, range(3), [[RJ[s_][3][f"{kind}|{f}|{s_}"]["val_auroc"] for f in fr] for s_ in SEEDS], c, lab)
ax.set_xticks(range(3)); ax.set_xticklabels(["10%", "25%", "100%"]); ax.set_xlim(-0.2, 2.2); ax.set_ylim(0.55, 1.42); ax.set_yticks([0.6, 0.8, 1.0]); ax.set_ylabel("AUROC"); ax.set_xlabel("Normal training windows"); ax.legend(frameon=False, fontsize=5.6, loc="upper right"); clean(ax); letter(ax, "c")
ax = fig.add_subplot(gs[1, 0:2]); x = np.arange(3); gv = np.array([[RJ[s_][nl][f"shared|1.0|{s_}"]["val_auroc"] for nl in (3, 6, 12)] for s_ in SEEDS]); _L = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["labels"].astype(int); from sklearn.metrics import roc_auc_score as _A; _reg = lambda S: _A(_L.ravel(), (S - S.mean(1, keepdims=True)).ravel()); hv = np.array([[_reg(np.load(f"reports/hmcqu/seeds/s{s_}{suf}.npz")[k_]) for k_, suf in (("heads6_peak", ""), ("heads12_peak", ""), ("heads24_peak", "_w24"))] for s_ in SEEDS])  # HMC-QU regional AUROC, peak-break readout, 5 seeds
ax.bar(x - 0.19, gv.mean(0), 0.36, color=BLUE, yerr=gv.std(0, ddof=1), capsize=2, ecolor=NAVY, label="Target adult VAL (global)"); ax.bar(x + 0.19, hv.mean(0), 0.36, color=GOLD, yerr=hv.std(0, ddof=1), capsize=2, ecolor=NAVY, label="Target HMC-QU (regional, zero-shot)")
for i in range(3):
    ax.text(i - 0.19, gv.mean(0)[i] + gv.std(0, ddof=1)[i] + 0.01, f"{gv.mean(0)[i]:.2f}"[1:], ha="center", fontsize=5.8); ax.text(i + 0.19, hv.mean(0)[i] + hv.std(0, ddof=1)[i] + 0.01, f"{hv.mean(0)[i]:.2f}"[1:], ha="center", fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels(["6", "12", "24"]); ax.set_xlabel(r"Wedges $W$ (copies of the circuit)"); ax.set_ylim(0.5, 1.42); ax.set_yticks([0.6, 0.8, 1.0]); ax.set_ylabel("AUROC"); ax.legend(frameon=False, fontsize=5.6, loc="upper right"); clean(ax); letter(ax, "d")
ax = fig.add_subplot(gs[1, 2:4]); pv = [("dilate2", "Dilate 2"), ("erode2", "Erode 2"), ("shift4", "Shift 4"), ("noise0.25", "Noise .25"), ("noise0.5", "Noise .5"), ("every2", "Every 2nd"), ("every3", "Every 3rd")]
FD = FT.pivot_table(index=["variant", "target"], columns="metric", values="value"); FD = (FD["auc"] - FD["auc_human_common"]).groupby(level=0).mean(); dv = [FD[v] for v, _ in pv]; ax.barh(range(len(pv)), dv, color=[BLUE if d_ >= 0 else GOLD for d_ in dv], height=0.6); ax.axvline(0, color=NAVY, lw=0.6); ax.set_yticks(range(len(pv))); ax.set_yticklabels([n_ for _, n_ in pv], fontsize=5.8); ax.invert_yaxis()
[ax.text(d_ + (0.002 if d_ >= 0 else -0.002), i_, f"{d_:+.3f}".replace("0.", "."), va="center", ha="left" if d_ >= 0 else "right", fontsize=5.4, color=NAVY) for i_, d_ in enumerate(dv)]; ax.set_xlabel("AUROC change (mean of 5 targets)"); ax.set_xlim(min(dv) - 0.012, 0.012); clean(ax); ax.grid(axis="x", color=GRID, lw=0.5); ax.grid(axis="y", visible=False); letter(ax, "e")
#
#
ax = fig.add_subplot(gs[1, 4:6]); draw_dist(ax); ax.text(-0.42, 1.2, "f", transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY, va="bottom")
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_sensitivity.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
# ---------------- extension: structural abnormality with high EF (ACDC flag over five seeds; PLAX wall estimate is training-free)
AJ = json.load(open("paper/tables/acdc_flag_seeds.json")); grp = ["HCM", "DCM", "MINF", "RV", "All"]; fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[1.3, 1, 1.25], wspace=0.72)); ax = axs[0]; x = np.arange(5)
pos_ = axs[0].get_position(); axs[0].remove(); ax = fig.add_axes([pos_.x0 + 0.03, pos_.y0 + 0.07, pos_.width - 0.06, pos_.height - 0.04], projection="polar"); gl = ["Hypertrophic\n(HCM)", "Dilated\n(DCM)", "Infarct\n(MINF)", "Right ventricle\n(RV)"]; th = np.linspace(0, 2 * np.pi, 4, endpoint=False); thc = np.r_[th, th[:1]]
FJ = json.load(open("reports/rev_flow/acdc_deviation_k7.json"))
for k_, c, lab in (("one-sided", BLUE, "Deficit score, optical flow (training-free)"), ("flag", RED, "Deviation score, learned tracker $\\mathit{(Ours)}$")):
    V = np.array([[(FJ["deficit"][g_] if k_ == "one-sided" else AJ[str(s_)][k_][g_]) for g_ in grp[:4]] for s_ in SEEDS]); m_ = np.r_[V.mean(0), V.mean(0)[:1]]; sd_ = np.r_[V.std(0, ddof=1), V.std(0, ddof=1)[:1]]
    ax.plot(thc, m_, color=c, lw=1.4, marker="o", ms=3, label=lab); ax.fill(thc, m_, color=c, alpha=0.14); ax.fill_between(thc, m_ - sd_, np.minimum(m_ + sd_, 1.0), color=c, alpha=0.25, lw=0)
    if k_ == "flag": FL = V.mean(0)
    else: OS = V.mean(0)
ax.set_theta_offset(np.pi / 2 - np.pi / 4); ax.set_theta_direction(-1); ax.set_xticks(th); ax.set_xticklabels(gl, fontsize=6.0, color=NAVY); ax.set_ylim(0.3, 1.0); ax.set_yticks([0.5, 0.75, 1.0]); ax.set_yticklabels([".5", ".75", "1.0"], fontsize=5.0, color=GREY); ax.set_rlabel_position(45); ax.grid(color="#cfd3dc", lw=0.5); ax.spines["polar"].set_color("#cfd3dc"); ax.tick_params(pad=7)
for q_ in range(4): ax.text(th[q_], 1.12, "", fontsize=5)
ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, handlelength=1.4); pb_ = axs[1].get_position(); pa_ = ax.get_position(); fig.text(pa_.x0 - 0.01, pb_.y0 + 1.12 * pb_.height, "a", fontsize=9, fontweight="bold", color=NAVY, va="bottom"); fig.text(pa_.x0 + 0.045, pb_.y1 + 3 / 180, "Target ACDC Cine MRI\n(In-Domain)", fontsize=6.6, color=NAVY, fontweight="bold", ha="left", va="baseline")
ax.text(0.5, -0.55, "All abnormal groups: %.2f (deficit), %.2f (deviation)" % (FJ["deficit"]["All"], np.mean([AJ[str(s_)]["flag"]["All"] for s_ in SEEDS])), transform=ax.transAxes, ha="center", fontsize=5.6, color=NAVY)
LV = json.load(open("paper/tables/lvh_numbers.json")); ax = axs[1]; lab = ["LVH", "Severe LVH"]; x = np.arange(2)
for dx, nm, sp, c, lb in ((-0.3, "wall", "val", GREEN, "Wall est. $\\mathit{(Ours)}$, VAL"), (-0.1, "wall", "test", NAVY, "Wall est. $\\mathit{(Ours)}$, TEST"), (0.1, "echoclip", "val", GOLD, "EchoCLIP, VAL"), (0.3, "echoclip", "test", "#f0c14b", "EchoCLIP, TEST")):
    v = [LV[f"{nm}|{k}|{sp}"]["auroc"] for k in ("LVH", "severe")]; e = [LV[f"{nm}|{k}|{sp}"]["sd"] for k in ("LVH", "severe")]; ax.bar(x + dx, v, 0.19, color=c, label=lb, yerr=e, capsize=1.5, ecolor=NAVY, error_kw=dict(lw=0.7))
    for i in range(2):
        ax.text(i + dx, v[i] + e[i] + 0.008, f"{v[i]:.2f}"[1:], ha="center", fontsize=5.0, rotation=90, va="bottom")
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.4); ax.set_ylim(0.5, 1.3); ax.set_yticks([0.5, 0.75, 1.0]); ax.legend(frameon=False, fontsize=4.7, loc="upper left", bbox_to_anchor=(0.03, 1.0), ncol=2, columnspacing=0.7, handlelength=1.2); ax.set_title("Target EchoNet-LVH (PLAX)\n(Zero-Shot)", fontsize=6.6, loc="left", color=NAVY, fontweight="bold", pad=3); clean(ax); letter(ax, "b")
from scripts.paper_hr_fig import draw_hr  # noqa: E402
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_extension.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
ax = axs[2]; draw_scatter(ax); letter(ax, "c")
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_extension.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
fig, ax = plt.subplots(figsize=(3.0, 2.5)); draw_hr(ax, 5.2); ax.set_title("Target HMC-QU, Heart Rate\n(Zero-Shot)", fontsize=6.6, loc="left", color=NAVY, fontweight="bold", pad=3)
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_hr.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
# ---------------- main comparison, five seeds
SD = json.load(open("paper/tables/seeds.json")); order5 = ["Ours (v2 + heads)", "EchoFM encoder + head", "EchoCLIP encoder + head", "3D ResNet-18", "EchoNet R(2+1)D-18", "ResNet-18 + Transformer", "U-Net, ED/ES masks"]; lab5 = {"Ours (v2 + heads)": "Ours", "EchoFM encoder + head": "EchoFM + head", "EchoCLIP encoder + head": "EchoCLIP + head", "3D ResNet-18": "3D ResNet-18", "EchoNet R(2+1)D-18": "EchoNet R(2+1)D-18", "ResNet-18 + Transformer": "ResNet-18 + Transformer", "U-Net, ED/ES masks": "U-Net (ED/ES masks)"}
col5 = {"Ours": RED, "EchoNet R(2+1)D-18": BLUE, "EchoCLIP + head": "#f0c14b", "EchoFM + head": GOLD, "ResNet-18 + Transformer": GREEN, "3D ResNet-18": "#6fae8a", "U-Net (ED/ES masks)": NAVY}
fig = plt.figure(figsize=(9.0, 2.5)); gs = fig.add_gridspec(1, 3, width_ratios=[1.9, 1, 0.92], wspace=0.78, left=0.005, right=0.995); ax = fig.add_subplot(gs[0, 0])
from scripts.paper_cd import draw_cd  # noqa: E402
draw_cd(ax, 6.4); ax.text(0.0, 1.08, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY)
DSo = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]; nm_ = ["Adult A4C", "Ped. A4C", "Ped. PSAX", "CAMUS", "ACDC"]
OT = pd.read_csv("reports/outline_table/outline_table.csv"); OTm = OT.groupby(["source", "target", "outline"])["auroc"].mean()


RG = LinearSegmentedColormap.from_list("rg", [RED, "#f3b8b0", "#f7f4ee", "#9ccdb0", GREEN])  # red: worse than the reference, green: better


def matrix_panel(ax, Df, title, letter, ylab=True, labels=None):
    labels = labels or nm_; n_ = len(Df); ax.imshow(Df, cmap=PT, vmin=-0.45, vmax=0.45, aspect="auto")
    for i_ in range(n_):
        for j_ in range(n_):
            if np.isnan(Df[i_, j_]):
                continue
            ax.text(j_, i_, f"{Df[i_, j_]:+.2f}".replace("+0.", "+.").replace("-0.", "-."), ha="center", va="center", fontsize=6.8, color="white" if abs(Df[i_, j_]) > 0.3 else NAVY, fontweight="bold" if i_ == j_ else "normal")
    ax.set_xticks(range(n_)); ax.set_xticklabels(labels, fontsize=6.6, rotation=25, ha="right"); ax.set_yticks(range(n_)); ax.set_yticklabels(labels, fontsize=6.6); ax.set_xlabel("Target dataset (diagonal: in-domain)", fontsize=6.6); ax.set_ylabel("Source dataset" if ylab else "", fontsize=7); ax.set_xticks(np.arange(-.5, n_), minor=True); ax.set_yticks(np.arange(-.5, n_), minor=True); ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="both", length=0)
    [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_title(title, fontsize=7, loc="left", color=NAVY, pad=3, fontweight="bold"); ax.text(-0.3, 1.1, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=NAVY)


Df = np.array([[SD["Optical flow (Ours)"]["cell_means"][str((s_, t_))] - SD["EchoNet R(2+1)D-18"]["cell_means"][str((s_, t_))] for t_ in DSo] for s_ in DSo])
matrix_panel(fig.add_subplot(gs[0, 1]), Df, "Optical Flow (Training-Free) Minus\nEchoNet (AUROC Difference)", "b")
FT = pd.read_csv("reports/rev_flow/flow_table.csv"); ax = fig.add_subplot(gs[0, 2]); xs = np.arange(len(DSo))
hu = [FT[(FT.variant == "bp") & (FT.target == t_) & (FT.metric == "auc_human_common")].value.iloc[0] for t_ in DSo]; bp = [FT[(FT.variant == "bp") & (FT.target == t_) & (FT.metric == "auc")].value.iloc[0] for t_ in DSo]; miss = [FT[(FT.variant == "bp") & (FT.target == t_)].n_missing.iloc[0] for t_ in DSo]
ax.bar(xs - 0.2, hu, 0.38, color=NAVY, label="Human outline"); ax.bar(xs + 0.2, bp, 0.38, color=GOLD, label="BiomedParse outline")
for x_, h_, b_, m_ in zip(xs, hu, bp, miss):
    ax.text(x_ + 0.2, b_ + 0.006, (f"{b_:.2f}"[1:] if b_ < 0.995 else "1.0"), ha="center", fontsize=5.6, color=NAVY); ax.text(x_, 0.712, f"{100 * m_:.0f}%", ha="center", fontsize=5.4, color=GREY, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
ax.set_xticks(xs); ax.set_xticklabels(nm_, fontsize=6.6, rotation=25, ha="right"); ax.set_ylim(0.7, 1.07); ax.set_ylabel("AUROC (EF < 40 % vs ≥ 50 %)", fontsize=6.6); ax.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=2); clean(ax)
ax.set_title("ED Outline From Human Or BiomedParse\n(Grey: Videos Without Outline)", fontsize=7, loc="left", color=NAVY, pad=3, fontweight="bold"); ax.text(-0.3, 1.1, "c", transform=ax.transAxes, fontsize=10, fontweight="bold", color=NAVY)
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_comparison.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
print("comparison written")
