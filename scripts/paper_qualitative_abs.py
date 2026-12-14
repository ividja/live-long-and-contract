"""CANDIDATE (not in the manuscript): same as paper_qualitative5 but the wedge colour is the ABSOLUTE z-score of the peak break against the 200 normal reference windows (5-seed mean), drawn only above z = 1.64 (colour scale 1.64 -> 4); output paper/figures/fig_qualitative_abs.{png,pdf}. Original: Qualitative figure over five seeds: wedge deficit = mean over the 5 seeds of the shared head's wedge score (each seed: its own tracker and its own fast shared head, 6 wedges), relative to the recording's mean; titles give the within-recording AUROC as mean (sd over seeds). Outlines: tracker and segmenter of seed 0. Recordings drawn with the same fixed seed as before. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.paper_qualitative5"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"; RED, GOLD, BLUE, GREEN, NAVY = "#c8202f", "#e09a00", "#1f4e9e", "#046a38", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"]); rng = np.random.default_rng(3)
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; cent = f["cent"][ok]; n = len(L); A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)) + list(rng.choice(ctl, 2, replace=False))
cy, em, ef, _ = get("adult", "test"); okw = em.sum((1, 2)) > 50; pick = list(rng.choice(np.where(okw & (ef >= 58) & (ef <= 70))[0], 2, replace=False)) + list(rng.choice(np.where(okw & (ef < 30))[0], 2, replace=False))
items = [("h", r, win[r], edm[r]) for r in sel] + [("e", i, cy[i], em[i]) for i in pick]
cyc, ed, _, _ = get("adult", "train"); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; P = lambda m: segment_masks(m, m.astype(np.float32), 3)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


SC = {}; FOOT = {}; OUT = {}
for seed in range(5):
    name = "b32d4_edonly_s4000" if seed == 0 else f"b32d4_edonly_s4000_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()

    @torch.no_grad()
    def mk(w, m):
        x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(P(m)).to(DEV); return (x[None] * sector_footprints(sgm, D)).half(), D, sgm
    Xtr = torch.stack([mk(cyc[i], ed[i])[0].cpu() for i in idx]); torch.manual_seed(seed); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(seed)
    for _ in range(1500):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sl = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    h.eval()

    @torch.no_grad()
    def brk(X):
        q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()
    B = np.stack([brk(Xtr[i].to(DEV)) for i in range(200)]).max(-1); mu, sd = B.mean(0), B.std(0) + 1e-6; del Xtr  # regional readout: z-score of the PEAK break over the beat
    for k_, (kind, i, w, m) in enumerate(items):
        X, D, sgm = mk(w, m); SC.setdefault(k_, []).append(-((brk(X).max(1) - mu) / sd))
        if seed == 0:
            FOOT[k_] = sector_footprints(sgm, D)[:, -1].cpu().numpy(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); OUT[k_] = (warp(e, D[-1:])[0, 0].cpu().numpy() > .5)
    print("seed", seed, "done", flush=True)
seg = load_model("adult_b48e40_c50"); MASK = {}
for k_, (kind, i, w, m) in enumerate(items):
    with torch.no_grad():
        a = (torch.sigmoid(seg(torch.from_numpy(np.asarray(w, np.float32))[:, None].cuda()))[:, 0] > .5); MASK[k_] = a[int(a.sum((1, 2)).argmin())].cpu().numpy()


def overlay(ax, img, foot, s):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); r = np.clip((s - 1.64) / (4.0 - 1.64), 0, 1); on = s > 1.64; lab = foot.argmax(0); inside = foot.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    for w_ in range(6):
        sl = inside & (lab == w_)
        if on[w_]: rgba[sl] = CM(0.25 + 0.75 * r[w_]); rgba[sl, 3] = 0.65
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


fig, axs = plt.subplots(2, 6, figsize=(7.4, 3.35)); fig.subplots_adjust(left=0.015, right=0.995, top=0.88, bottom=0.02, wspace=0.03, hspace=0.2); info = []
for k_, (kind, i, w, m) in enumerate(items):
    S5 = np.array(SC[k_]); smean = S5.mean(0)
    if kind == "h":
        ax = axs[0, k_]; overlay(ax, np.asarray(w)[-1], FOOT[k_], smean); lab = L[i]
        for j in range(6):
            if lab[j]:
                ax.contour(FOOT[k_][A[i][j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.6)
        if 0 < lab.sum() < 6:
            au = [roc_auc_score(lab, S5[s_][A[i]]) for s_ in range(5)]; ttl = f"MI, {lab.sum()} of 6 segments\nAUROC {np.mean(au):.2f} ({np.std(au, ddof=1):.2f})"; info.append((int(i), float(np.mean(au)), float(np.std(au, ddof=1))))
        else:
            ttl = "No infarct\n"
        ax.set_title(ttl, fontsize=6.0, color=NAVY, pad=2)
    else:
        ax = axs[1, k_ - 6]; overlay(ax, np.asarray(w[-1], np.float32), FOOT[k_], smean); ax.contour(OUT[k_], levels=[.5], colors=[BLUE], linewidths=1.3); ax.contour(MASK[k_], levels=[.5], colors=[GREEN], linewidths=1.0, linestyles="--"); ax.set_title("EF %.0f%%, area change %.0f%%" % (ef[i], 100 * (1 - OUT[k_].sum() / m.sum())), fontsize=5.6, color=NAVY, pad=2)
for c_ in range(4, 6):
    axs[1, c_].axis("off")
axs[0, 0].set_ylabel("HMC-QU", fontsize=6.8, color=NAVY, fontweight="bold"); axs[1, 0].set_ylabel("EchoNet", fontsize=6.8, color=NAVY, fontweight="bold")
leg = fig.add_axes([0.672, 0.045, 0.32, 0.36]); leg.axis("off"); leg.set_xlim(0, 1); leg.set_ylim(0, 1)
leg.imshow(np.linspace(0, 1, 100)[None], extent=(0.0, 0.42, 0.80, 0.94), cmap=CM, aspect="auto"); leg.text(0.0, 0.76, "1.64", fontsize=5.6, color=NAVY, va="top"); leg.text(0.42, 0.76, "4+", fontsize=5.6, color=NAVY, va="top", ha="right"); leg.text(0.47, 0.87, "Wedge z vs normal hearts (5 seeds)", fontsize=5.6, color=NAVY, va="center", fontweight="bold")
leg.plot([0.0, 0.12], [0.50, 0.50], color=GOLD, lw=1.6); leg.text(0.16, 0.50, "Expert-Labelled Infarct", fontsize=5.6, color=NAVY, va="center"); leg.plot([0.0, 0.12], [0.32, 0.32], color=BLUE, lw=1.3); leg.text(0.16, 0.32, "Tracked ES Outline", fontsize=5.6, color=NAVY, va="center"); leg.plot([0.0, 0.12], [0.14, 0.14], color=GREEN, lw=1.0, ls="--"); leg.text(0.16, 0.14, "Segmenter ES Mask", fontsize=5.6, color=NAVY, va="center")
for ext in ("png", "pdf"):
    fig.savefig(f"paper/figures/fig_qualitative_abs.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.03)
print(info); np.savez("reports/hmcqu/qualitative_abs_scores.npz", **{str(k): np.array(v) for k, v in SC.items()}); print("written")
