"""HMC-QU segmentation view, no scores: the expert-annotated infarct areas and the segmentations for the 4 infarct recordings of the qualitative figures (same fixed-seed draw).
Columns: (1) ED frame; (2) ED frame with the ED LV cavity outline (expert mask where HMC-QU has one, otherwise the cross-fitted prediction) and the infarct segments (gold fill = the labelled segments of the 6-wedge partition of that cavity);
(3) ES frame with the infarct segments tracked to ES (gold), the tracked ES cavity outline (blue) and the segmenter's smallest-area mask (green, dashed). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.hmcqu_segmentation_fig -> reports/hmcqu/segmentation_infarct.png"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.local_noether import sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"; GOLD, BLUE, GREEN, NAVY = "#e09a00", "#1f4e9e", "#046a38", "#1c2b4a"; rng = np.random.default_rng(3)
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; cent = f["cent"][ok]; n = len(L); A = np.zeros((n, 6), int)
a4 = np.load("data/cache/hmcqu_a4c.npz", allow_pickle=True); has_gt = a4["has_gt"][ok]
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)); _ = rng.choice(ctl, 2, replace=False)  # same draws as the paper figure
c = yaml.safe_load(open("runs/b32d4_edonly_s4000/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load("runs/b32d4_edonly_s4000/model.pt")); trk.eval(); seg = load_model("adult_b48e40_c50")
fig, axs = plt.subplots(4, 3, figsize=(5.6, 7.0)); fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01, wspace=0.03, hspace=0.12)
for k, r in enumerate(sel):
    w, m, lab = np.asarray(win[r], np.float32), edm[r], L[r]
    with torch.no_grad():
        x = torch.from_numpy(w).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(segment_masks(m, m.astype(np.float32), 3)[0]).to(DEV); foot = sector_footprints(sgm, D)
        e = torch.from_numpy(m.astype(np.float32))[None, None].to(DEV); out_es = warp(e, D[-1:])[0, 0].cpu().numpy() > .5
        torch.cuda.empty_cache(); a = torch.cat([torch.sigmoid(seg(x[i:i + 5, None])[:, 0]) > .5 for i in range(0, len(x), 5)]); mask_es = a[int(a.sum((1, 2)).argmin())].cpu().numpy()
    sg0, ft = sgm.cpu().numpy(), foot[:, -1].cpu().numpy(); inf = [A[r][j] for j in range(6) if lab[j]]; lo, hi = np.percentile(w[0], [1, 99])
    def base(ax, img):
        l_, h_ = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=l_, vmax=h_); ax.set_xticks([]); ax.set_yticks([])
    base(axs[k, 0], w[0])
    ax = axs[k, 1]; base(ax, w[0]); fill = np.zeros(w[0].shape + (4,))
    for wd in inf: fill[sg0[wd] > .5] = (0.88, 0.60, 0.0, 0.55)
    ax.imshow(fill); ax.contour(m, levels=[.5], colors=[BLUE], linewidths=1.0)
    ax = axs[k, 2]; base(ax, w[-1]); fill = np.zeros(w[0].shape + (4,))
    for wd in inf: fill[ft[wd] > .5] = (0.88, 0.60, 0.0, 0.55)
    ax.imshow(fill); ax.contour(out_es, levels=[.5], colors=[BLUE], linewidths=1.0); ax.contour(mask_es, levels=[.5], colors=[GREEN], linewidths=1.0, linestyles="--")
    axs[k, 0].set_ylabel(f"{lab.sum()} of 6 segments\\n{'expert LV mask' if has_gt[r] else 'predicted LV mask'}", fontsize=5.8, color=NAVY)
for j, t in enumerate(["ED frame", "ED: LV cavity (blue), infarct areas (gold)", "ES: tracked outline (blue), segmenter (green), infarct (gold)"]): axs[0, j].set_title(t, fontsize=5.8, color=NAVY, pad=3)
fig.suptitle("HMC-QU (A4C): expert-annotated infarct areas and segmentations", fontsize=7, color=NAVY)
Path("reports/hmcqu").mkdir(parents=True, exist_ok=True); fig.savefig("reports/hmcqu/segmentation_infarct.png", dpi=220, bbox_inches="tight"); print("written", [(int(r), bool(has_gt[r])) for r in sel])
