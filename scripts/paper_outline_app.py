"""Appendix figure: ED outline from the source-trained segmenter (own) or BiomedParse instead of the human outline. (a) AUROC change with the own-segmenter outline, (b-c) Dice against the human outline. Needs reports/outline_table/outline_table.csv (python -m scripts.outline_table_agg). Usage: python -m scripts.paper_outline_app"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

NAVY, GOLD, RED = "#1c2b4a", "#e09a00", "#c8202f"
PT = LinearSegmentedColormap.from_list("pt", [GOLD, "#f6efe0", "#1f4e9e"])  ; SEQ = LinearSegmentedColormap.from_list("sq", ["#f6efe0", "#9fb4d6", "#1f4e9e"])  # gold: worse, blue: better; SEQ = LinearSegmentedColormap.from_list("sq", ["#f6efe0", "#9fb4d6", "#1f4e9e"])
DSo = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]; nm = ["Adult A4C", "Ped. A4C", "Ped. PSAX", "CAMUS", "ACDC"]
OT = pd.read_csv("reports/outline_table/outline_table.csv"); G = OT.groupby(["source", "target", "outline"]); AU = G["auroc"].mean(); DI = G["dice"].mean()


def panel(ax, M, title, letter, cmap, vmin, vmax, fmt, thr):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(5):
        for j in range(5):
            if not np.isnan(M[i, j]):
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=6, color="white" if thr(M[i, j]) else NAVY, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5)); ax.set_xticklabels(nm, fontsize=5.8, rotation=25, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(nm, fontsize=5.8); ax.set_xlabel("Target dataset (diagonal: in-domain)", fontsize=5.8); ax.set_ylabel("Source dataset", fontsize=6.2)
    ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True); ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="both", length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title(title, fontsize=6.2, loc="left", color=NAVY, pad=3, fontweight="bold"); ax.text(-0.3, 1.1, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY)


fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.2), gridspec_kw=dict(wspace=0.55, hspace=0.75, left=0.1, right=0.985, bottom=0.14, top=0.93)); f1 = lambda v: f"{v:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
for ax, o, ttl, let in ((axs[0, 0], "bp", "AUROC, BiomedParse At Test Only Minus Human", "a"), (axs[0, 1], "seg", "AUROC, Own Segmenter Minus Human", "b")):
    d1 = np.array([[AU.get((s, t, o), np.nan) - AU.get((s, t, "given"), np.nan) for t in DSo] for s in DSo]); panel(ax, d1, ttl, let, PT, -0.45, 0.45, f1, lambda v: abs(v) > 0.3)
d = np.array([[DI.get((s, t, "seg"), np.nan) for t in DSo] for s in DSo]); panel(axs[1, 0], d, "Dice, Own Segmenter", "c", SEQ, 0, 1, lambda v: f"{v:.2f}"[1:], lambda v: v > 0.6)
ax = axs[1, 1]; bd = np.array([DI.groupby(level=[1, 2]).mean().get((t, "bp"), np.nan) for t in DSo]); fl = []
for t in DSo:  # share of test videos (with a human outline) for which BiomedParse gave no outline (same for every source)
    z = np.load(f"reports/outline_table/s0_adult_{t}.npz", allow_pickle=True); h = ~np.isnan(z["fac_given"]); fl.append(float((h & np.isnan(z["fac_bp"])).sum() / h.sum()))
fl = np.array(fl)
ax.bar(range(5), bd, color="#1f4e9e", width=0.6)
for i_ in range(5):
    ax.text(i_, bd[i_] + 0.02, f"{bd[i_]:.2f}"[1:] + f"\n{100 * fl[i_]:.0f} %", ha="center", va="bottom", fontsize=5.8, color=NAVY)
ax.set_xticks(range(5)); ax.set_xticklabels(nm, fontsize=5.8, rotation=25, ha="right"); ax.set_ylim(0, 1.25); ax.set_yticks([0, .5, 1]); ax.tick_params(labelsize=5.8); ax.set_ylabel("Dice (second line: no outline)", fontsize=5.8); ax.set_xlabel("Target dataset", fontsize=5.8)
[ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.set_title("Dice, BiomedParse", fontsize=6.2, loc="left", color=NAVY, pad=3, fontweight="bold"); ax.text(-0.3, 1.1, "d", transform=ax.transAxes, fontsize=9, fontweight="bold", color=NAVY)
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_outline_app.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
print("written")
