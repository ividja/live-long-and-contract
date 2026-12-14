"""WITH EchoNet columns (zero-shot EF; fine-tuned CV segment probabilities) and only the 4 shown recordings (faster, no all-recordings AUROC). Original docstring: HMC-QU: per-pixel map read out of the trained wedge head BEFORE its pooling (qualitative; nothing is tuned on HMC-QU). The shared wedge head is conv trunk -> global average pool -> linear, which equals the mean over pixels of a per-pixel linear map
q(p) = W f(p) + b, so the wedge quantity is EXACTLY the mean of a pixel-wise map (checked numerically). The wedge break score ||mean_p d_t(p)||, d_t = q_t - q_0, is split into an exact additive per-pixel contribution c_t(p) = <d_t(p), mean_p d_t> / ||mean_p d_t||
(mean_p c_t = break); z-scored per wedge against 200 reference normals, so the mean over pixels of the shown map IS the wedge score. Columns: (1) expert infarct (gold); (2) wedge head scores (mean pooling); (3) per-pixel map; (4) the same wedges re-pooled from the map by top-quartile pooling instead of mean.
Also prints the within-recording AUROC over ALL HMC-QU recordings for mean / top-quartile / max pooling of the map (EXPLORATORY, 5 seeds, not for the paper's claims).
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.hmcqu_headmap_vs_wedge_fig -> reports/hmcqu/headmap_vs_wedge.png"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as Fn
import yaml
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"; GOLD, NAVY = "#e09a00", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"]); rng = np.random.default_rng(3); STEPS = 1500
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; cent = f["cent"][ok]; n = len(L); A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)); _ = rng.choice(ctl, 2, replace=False)  # same draws as the paper figure
cyc, ed, _, _ = get("adult", "train"); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; P = lambda m: segment_masks(m, m.astype(np.float32), 3)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


def losses(q, B, fr, head):
    qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); sl = torch.randint(0, fr.shape[0], (32,), device=DEV)
    hinge, inv = sensitivity_losses(head, fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); return 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv


def Q75(z, m):  # mean of the top quartile of the pixel scores inside each wedge footprint (all pixels of the wedge map if the 14x14 footprint is empty)
    out = []
    for w in range(6):
        v = z[w][m[w]] if m[w].any() else z[w].ravel(); out.append(np.sort(v)[::-1][:max(1, int(np.ceil(0.25 * len(v))))].mean())
    return np.array(out)

SC = {"mean": {}, "q75": {}, "max": {}}; ALL = {"mean": [], "q75": [], "max": []}; MAP = {}; FOOT = {}; CHECK = []
for seed in range(5):
    name = "b32d4_edonly_s4000" if seed == 0 else f"b32d4_edonly_s4000_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()

    @torch.no_grad()
    def mk(w, m):
        x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(P(m)).to(DEV); return x, D, sector_footprints(sgm, D)
    Xtr = torch.stack([(lambda r: (r[0][None] * r[2]).half().cpu())(mk(cyc[i], ed[i])) for i in idx]); torch.manual_seed(seed); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sl = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    h.eval(); ch = h.heads[0]; trunk = ch.f[:9]; lin = ch.f[11]

    @torch.no_grad()
    def pix_q(Xw):  # Xw (S,T,H,W) wedge-masked frames -> per-pixel quantities (S,T,K,h,w) with mean over (h,w) == head output
        S_, T_ = Xw.shape[:2]; f = trunk(Xw.reshape(-1, 1, *Xw.shape[-2:])); qm = torch.einsum("kc,nchw->nkhw", lin.weight, f) + lin.bias[None, :, None, None]; return qm.reshape(S_, T_, qm.shape[1], *qm.shape[-2:])

    @torch.no_grad()
    def decompose(Xw):  # -> break per wedge (S,), exact per-pixel contribution map time-averaged (S,h,w)
        qm = pix_q(Xw); d = qm[:, 1:] - qm[:, :1]; dbar = d.mean((-1, -2)); nrm = dbar.norm(dim=-1)  # (S,T-1)
        cpix = (d * dbar[..., None, None]).sum(2) / (nrm[..., None, None] + 1e-9)  # (S,T-1,h,w); mean over pixels = break
        return nrm.mean(1).cpu().numpy(), cpix.mean(1).cpu().numpy(), qm

    Bw = []
    for j in range(200):
        Xw = Xtr[j].to(DEV).float(); b_, _, qm_ = decompose(Xw); Bw.append(b_)
        if j == 0: CHECK.append(float((qm_.mean((-1, -2)) - h(Xw[None])[0]).abs().max()))  # pooling identity
    Bw = np.stack(Bw); mu, sd = Bw.mean(0), Bw.std(0) + 1e-6; del Xtr
    for r in sel:
        x, D, ft = mk(win[r], edm[r]); b_, cp, _ = decompose(x[None] * ft); z = -((cp - mu[:, None, None]) / sd[:, None, None])  # (6,h,w): mean over pixels == -(break-mu)/sd
        foot14 = Fn.avg_pool2d(ft[:, -1][:, None], 8)[:, 0].cpu().numpy() > 0.3; zz = z
        agg = {"mean": z.mean((1, 2)), "q75": Q75(zz, foot14), "max": np.array([zz[w][foot14[w]].max() if foot14[w].any() else zz[w].max() for w in range(6)])}
        for k_ in agg:
            if 0 < L[r].sum() < 6: ALL[k_].append((seed, r, roc_auc_score(L[r], agg[k_][A[r]])))
            if r in sel:
                SC[k_].setdefault(sel.index(r), []).append(agg[k_])
        if r in sel:
            MAP.setdefault(sel.index(r), []).append(z); FOOT[sel.index(r)] = ft[:, -1].cpu().numpy()
    print("seed", seed, "done; pooling identity max abs err", CHECK[-1], flush=True)


def shade(img, foot, s, ax):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); r = s - s.mean(); r = np.clip(r / (np.abs(r).max() + 1e-9), 0, 1); lab = foot.argmax(0); inside = foot.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    for w_ in range(6):
        sl = inside & (lab == w_); rgba[sl] = CM(0.15 + 0.85 * r[w_]) if r[w_] > 0 else (1, 1, 1, 0); rgba[sl, 3] = 0.62 if r[w_] > 0 else 0
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


import pandas as pd
NM = np.array([str(x) for x in f["names"]])[ok]; ZS = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").set_index("name"); CVp = pd.read_csv("reports/hmcqu/ouyang_cv.csv").set_index("name")
fig, axs = plt.subplots(4, 5, figsize=(9.0, 7.0)); fig.subplots_adjust(left=0.012, right=0.995, top=0.93, bottom=0.02, wspace=0.03, hspace=0.18); info = []
for k_, r in enumerate(sel):
    img = np.asarray(win[r])[-1]; foot = FOOT[k_]; lab = L[r]; au = [roc_auc_score(lab, s_[A[r]]) for s_ in np.array(SC["mean"][k_])]; lo, hi = np.percentile(img, [1, 99])
    ax = axs[k_, 0]; ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    for j in range(6):
        if lab[j]: ax.contour(foot[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.6)
    ax.set_title(f"expert infarct: {lab.sum()} of 6 segments", fontsize=5.8, color=NAVY, pad=2); ax.set_xticks([]); ax.set_yticks([])
    shade(img, foot, np.array(SC["mean"][k_]).mean(0), axs[k_, 1]); axs[k_, 1].set_title(f"ours, zero-shot wedge head, AUROC {np.mean(au):.2f} ({np.std(au, ddof=1):.2f})", fontsize=5.4, color=NAVY, pad=2)
    ax = axs[k_, 2]; ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); Z = np.mean(MAP[k_], 0); lab_ = foot.argmax(0); inside = foot.max(0) > .5; zmap = np.zeros(img.shape)
    for w_ in range(6):
        zw = Fn.interpolate(torch.from_numpy(Z[w_])[None, None].float(), size=img.shape, mode="bilinear", align_corners=False)[0, 0].numpy(); sl = inside & (lab_ == w_); zmap[sl] = zw[sl]
    rel = zmap - zmap[inside].mean(); rel = np.clip(rel / (np.percentile(np.abs(rel[inside]), 99) + 1e-9), 0, 1); rgba = np.zeros(img.shape + (4,)); rgba[inside] = CM(0.15 + 0.85 * rel[inside]); rgba[inside, 3] = np.where(rel[inside] > 0, 0.7, 0); ax.imshow(rgba)
    for j in range(6):
        if lab[j]: ax.contour(foot[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=0.9)
    ax.set_title("ours: per-pixel map before pooling", fontsize=5.4, color=NAVY, pad=2); ax.set_xticks([]); ax.set_yticks([])
    ax = axs[k_, 3]; ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); ins = foot.max(0) > .5; rg = np.zeros(img.shape + (4,)); rg[ins] = (0.45, 0.50, 0.60, 0.45); ax.imshow(rg); ef_ = float(ZS.loc[NM[r], "ef_pred"]); ax.text(0.5, 0.06, f"EF = {ef_:.0f} %", transform=ax.transAxes, ha="center", fontsize=7, color="white", fontweight="bold"); ax.set_title("EchoNet zero-shot: one EF, no regions (AUROC 0.50)", fontsize=5.4, color=NAVY, pad=2); ax.set_xticks([]); ax.set_yticks([])
    p = CVp.loc[NM[r], [f"seg{i}" for i in range(6)]].values.astype(float); sw = np.zeros(6); sw[A[r]] = p; ac = roc_auc_score(lab, p); shade(img, foot, sw, axs[k_, 4]); axs[k_, 4].set_title(f"EchoNet fine-tuned on HMC-QU (CV), AUROC {ac:.2f}", fontsize=5.4, color=NAVY, pad=2)
    info.append((int(r), round(float(np.mean(au)), 2), round(ef_, 1), round(float(ac), 2)))
fig.suptitle("HMC-QU (A4C), ES frame; gold: expert-labelled infarct; red: relative deficit score (ours: 5 seeds; EchoNet: one released / one cross-validated model)", fontsize=6.4, color=NAVY)
Path("reports/hmcqu").mkdir(parents=True, exist_ok=True); fig.savefig("reports/hmcqu/headmap_vs_wedge_echonet.png", dpi=200, bbox_inches="tight"); print("rows (index, ours AUROC, EchoNet zero-shot EF, EchoNet fine-tuned AUROC):", info); print("written")
