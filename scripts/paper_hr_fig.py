"""Small bar chart for the paper: heart-rate error by component on HMC-QU (160 A4C clips), aligned and with strong probe drift (error bars = bootstrap sd over clips). Usage: PYTHONPATH=. .venv/bin/python -m scripts.paper_hr_fig"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Patch
BLUE, RED, GREEN, GOLD, NAVY, GREY = "#1f4e9e", "#c8202f", "#046a38", "#e09a00", "#1c2b4a", "#8a8a84"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
def draw_hr(ax, fs=6.8):
    R = pd.read_csv("reports/hr/hr_robust_hmcqu.csv"); H = pd.read_csv("reports/hr/hr_heads_det.csv")
    items = [("Frame\nsimilarity", "ss", GREY), ("Seg-\nmenter\n$\\mathit{(Ours)}$", "seg_ac", GREEN), ("Tracker\n$\\mathit{(Ours)}$", "trk_spd", GREEN), ("Wedge\ncircuits\n$\\mathit{(Ours)}$", "hd", RED)]
    rng = np.random.default_rng(0); W = 0.38
    def bar(x, e, c, hatch=None, alpha=1):
        sd = np.std([rng.choice(e, len(e)).mean() for _ in range(1000)])
        ax.bar(x, e.mean(), W, color=c, alpha=alpha, hatch=hatch, edgecolor="white" if hatch else c, lw=0, yerr=sd, error_kw=dict(lw=0.8, capsize=1.5, ecolor=NAVY)); ax.text(x, e.mean() + sd + 0.8, f"{e.mean():.1f}", ha="center", va="bottom", fontsize=fs - 0.4, color=NAVY, fontweight="bold")
    for i, (lb, k, c) in enumerate(items):
        if k == "hd":
            for j, (kk, h, al) in enumerate([("hd_det_none", None, 1), ("hd_det_strong", "////", 0.55)]): bar(i + (j - .5) * W, (H[kk] - H.ref).abs().dropna().values, c, h, al)
            continue
        for j, (lv, h, al) in enumerate([("none", None, 1), ("strong", "////", 0.55)]):
            d = R[R.level == lv]; bar(i + (j - .5) * W, (d[k] - d.ref).abs().dropna().values, c, h, al)
    ax.set_xticks(range(4)); ax.set_xticklabels([t[0] for t in items], fontsize=fs); ax.set_ylabel("MAE (bpm)", fontsize=fs + 0.6, color=NAVY); ax.set_ylim(0, 34)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", labelsize=fs, colors=NAVY); ax.yaxis.grid(True, color="#e6e3da", lw=0.6); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(fc=NAVY, label="Aligned"), Patch(fc="#9aa3b5", hatch="////", ec="white", label="Strong Drift")], fontsize=fs - 0.4, frameon=False, loc="upper left", handlelength=1.2)



if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(3.4, 1.8)); draw_hr(ax)
    fig.savefig("paper/figures/fig_hr.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig("paper/figures/fig_hr.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
