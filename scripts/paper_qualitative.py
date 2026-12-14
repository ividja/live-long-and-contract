"""Qualitative figure: where the heads find the deficit. Row 1: HMC-QU A4C recordings (4 with myocardial infarction, 2 without), ES frame with the tracked wedges coloured by the wedge score of the shared head (relative to the recording's mean; white = not above average) and the expert-labelled infarcted segments outlined in gold. Row 2: EchoNet adult test windows (2 normal, 2 low EF) with the same wedge overlay, the ED outline warped by the tracker (blue) and the segmenter's minimum-area mask (green). Selection: fixed random seed, no ranking.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.paper_qualitative -> paper/figures/fig_qualitative.{png,pdf}"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.v2_hc_train as T  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

T.P = T.part("a4c"); P = T.P; trk = T.tracker_v2("adult"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/v2_adult_circ.pt", weights_only=False); MU, SD = ck["mu"], ck["sd"]; seg = load_model("adult_b48e40_c50")
RED, GOLD, BLUE, GREEN, NAVY = "#c8202f", "#e09a00", "#1f4e9e", "#046a38", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"]); rng = np.random.default_rng(3)


@torch.no_grad()
def analyse(win, m):
    x = torch.from_numpy(np.asarray(win, np.float32)).cuda(); D = chain_fields(predict_fields(trk, x)); wedge = P(m, m.astype(np.float32))[0]; Dn = D.cpu().numpy()
    brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, np.asarray(win, np.float32), wedge, Dn) for h in heads)]); s = -((brk - MU) / SD).mean((0, 2))
    foot = sector_footprints(torch.from_numpy(wedge).cuda(), D)[:, -1].cpu().numpy(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); warped = warp(e, D[-1:])[0, 0].cpu().numpy(); a = (torch.sigmoid(seg(x[:, None]))[:, 0] > .5); k = int(a.sum((1, 2)).argmin()); return s, foot, warped, a[k].cpu().numpy(), float(1 - warped.sum() / m.sum()), float(1 - a[k].sum().item() / max(a[0].sum().item(), 1))


def overlay(ax, img, foot, s):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); r = s - s.mean(); r = np.clip(r / (np.abs(r).max() + 1e-9), 0, 1); lab = foot.argmax(0); inside = foot.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    for w in range(6):
        sel = inside & (lab == w); rgba[sel] = CM(0.15 + 0.85 * r[w]) if r[w] > 0 else (1, 1, 1, 0); rgba[sel, 3] = 0.62 if r[w] > 0 else 0
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


fig, axs = plt.subplots(2, 6, figsize=(7.4, 3.35)); fig.subplots_adjust(left=0.015, right=0.995, top=0.9, bottom=0.02, wspace=0.03, hspace=0.2)
W = np.load("data/cache/hmcqu_windows.npz"); win, ed = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; cent = f["cent"][ok]; n = len(L)
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)) + list(rng.choice(ctl, 2, replace=False)); info = []
for c, r in enumerate(sel):
    s, foot, warped, mask, fac_t, fac_s = analyse(win[r], ed[r]); ax = axs[0, c]; overlay(ax, win[r][-1], foot, s)
    for j in range(6):
        if L[r, j]:
            ax.contour(foot[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.6)
    sl = s[A[r]]; au = roc_auc_score(L[r], sl) if 0 < L[r].sum() < 6 else None; ax.set_title(("MI, %d of 6 segments" % L[r].sum() if L[r].sum() else "No infarct") + ("\nAUROC %.2f" % au if au is not None else "\n"), fontsize=6.2, color=NAVY, pad=2); info.append((int(r), L[r].tolist(), None if au is None else round(au, 2)))
te = get("adult", "test"); cy, em, ef, _ = te; okw = em.sum((1, 2)) > 50; pick = list(rng.choice(np.where(okw & (ef >= 58) & (ef <= 70))[0], 2, replace=False)) + list(rng.choice(np.where(okw & (ef < 30))[0], 2, replace=False))
for c, i in enumerate(pick):
    s, foot, warped, mask, fac_t, fac_s = analyse(cy[i], em[i]); ax = axs[1, c]; overlay(ax, np.asarray(cy[i][-1], np.float32), foot, s); ax.contour(warped > .5, levels=[.5], colors=[BLUE], linewidths=1.3); ax.contour(mask, levels=[.5], colors=[GREEN], linewidths=1.0, linestyles="--"); ax.set_title("EF %.0f%%, area change %.0f%%" % (ef[i], 100 * fac_t), fontsize=5.6, color=NAVY, pad=2)
for c in range(4, 6):
    axs[1, c].axis("off")
axs[0, 0].set_ylabel("HMC-QU", fontsize=6.8, color=NAVY, fontweight="bold"); axs[1, 0].set_ylabel("EchoNet", fontsize=6.8, color=NAVY, fontweight="bold")
leg = fig.add_axes([0.672, 0.045, 0.32, 0.36]); leg.axis("off"); leg.set_xlim(0, 1); leg.set_ylim(0, 1)
leg.imshow(np.linspace(0, 1, 100)[None], extent=(0.0, 0.42, 0.80, 0.94), cmap=CM, aspect="auto"); leg.text(0.0, 0.76, "Low", fontsize=5.6, color=NAVY, va="top"); leg.text(0.42, 0.76, "High", fontsize=5.6, color=NAVY, va="top", ha="right"); leg.text(0.47, 0.87, "Wedge Deficit", fontsize=5.8, color=NAVY, va="center", fontweight="bold")
leg.plot([0.0, 0.12], [0.50, 0.50], color=GOLD, lw=1.6); leg.text(0.16, 0.50, "Expert-Labelled Infarct", fontsize=5.6, color=NAVY, va="center"); leg.plot([0.0, 0.12], [0.32, 0.32], color=BLUE, lw=1.3); leg.text(0.16, 0.32, "Tracked ES Outline", fontsize=5.6, color=NAVY, va="center"); leg.plot([0.0, 0.12], [0.14, 0.14], color=GREEN, lw=1.0, ls="--"); leg.text(0.16, 0.14, "Segmenter ES Mask", fontsize=5.6, color=NAVY, va="center")
Path("paper/figures").mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_qualitative.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.03)
print(info, [(int(i), float(ef[i])) for i in pick]); print("written")
