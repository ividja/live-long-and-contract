"""MATCHED version (v2: size-sensitive pooling; the first matched run had a dead sensitivity term for the pixel head) of scripts/hmcqu_pixel_vs_wedge_fig.py: the pixel head now sees ONLY the frame inside its own wedge (frame x footprint, as the wedge head) and its sensitivity loss uses the same masked wedge frames; both heads train with batch 2 (shared GPU); training diagnostics are logged. Remaining differences: pixel-wise output + footprint-weighted pooling (vs global average pooling over the masked image), FCN vs strided CNN.
HMC-QU visual comparison (qualitative only, nothing is tuned on HMC-QU): per seed (5, trackers as scripts/paper_qualitative5.py) a fast shared 6-wedge head AND a pixel-wise head (fully convolutional; regions = the same 6 tracked wedges, 1500 steps,
the same 300 adult normal windows) are trained label-free. Rows: the same 4 infarct recordings as the paper figure. Columns: (1) ES frame with the expert-labelled infarct segments (gold); (2) wedge scores of the 6-wedge head;
(3) pixel-wise score map in the tracked wall ring; (4) wedges formed from the pixel-wise head. Colours: relative to the recording's mean, 5-seed mean; titles: within-recording AUROC, mean (sd over seeds).
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.hmcqu_pixel_vs_wedge_fig -> reports/hmcqu/pixel_vs_wedge_matched.png"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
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
from src.models.pixel_noether import PixelHead  # noqa: E402


def region_quantities(qmap, foot):
    """size-sensitive pooling, matching the global average pool of the wedge head over the masked image: sum of the footprint-weighted pixel map over ALL pixels / (H*W)"""
    return torch.einsum("stxy,tkxy->stk", foot, qmap) / (foot.shape[-1] * foot.shape[-2])


class MeanWrap(torch.nn.Module):
    """sensitivity-loss adapter: map x mask (the non-zero part of the masked wedge frame, so an area change changes the pooled value) / (H*W)"""

    def __init__(self, head):
        super().__init__(); self.head = head

    def forward(self, x):
        return (self.head(x) * (x.abs() > 1e-6).float()).mean((-1, -2))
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
    hinge, inv = sensitivity_losses(head, fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); LOG.append((float(cons), float(hinge), float(qs.mean(1).std(0).mean()))); return 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv


LOG = []; SCW, SCP, MAP = {}, {}, {}; FOOT = {}
for seed in range(5):
    name = "b32d4_edonly_s4000" if seed == 0 else f"b32d4_edonly_s4000_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()

    @torch.no_grad()
    def mk(w, m):
        x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(P(m)).to(DEV); return x, D, sector_footprints(sgm, D)
    Xf, Ft = [], []
    for i in idx:
        x, D, ft = mk(cyc[i], ed[i]); Xf.append(x.half().cpu()); Ft.append(ft.half().cpu())
    Xf, Ft = torch.stack(Xf), torch.stack(Ft)  # (N,T,H,W), (N,6,T,H,W)
    torch.manual_seed(seed); h = Shared().to(DEV); ph = PixelHead(4).to(DEV); o1 = torch.optim.Adam(h.parameters(), 3e-4); o2 = torch.optim.Adam(ph.parameters(), 3e-4); g = torch.Generator().manual_seed(seed)
    DIAG = {"wedge": [], "pixel": []}
    for step in range(STEPS):
        b_ = torch.randint(0, len(Xf), (2,), generator=g); x = Xf[b_].to(DEV).float(); ft = Ft[b_].to(DEV).float(); X = x[:, None] * ft  # (B,6,T,H,W) wedge-masked windows (both heads)
        q = h(X); s_idx = int(torch.randint(0, 6, (1,)).item()); LOG.clear(); loss = losses(q, 2, X[:, s_idx].reshape(-1, 1, *X.shape[-2:]), h.head_for(s_idx)); o1.zero_grad(); loss.backward(); o1.step()
        if step % 250 == 249: DIAG["wedge"].append(LOG[-1])
        qp = torch.stack([torch.stack([region_quantities(ph(X[j, s_][:, None]), ft[j, s_][None])[0] for s_ in range(6)]) for j in range(2)])  # masked input -> pixel map -> footprint-weighted mean
        LOG.clear(); loss = losses(qp, 2, X[:, s_idx].reshape(-1, 1, *X.shape[-2:]), MeanWrap(ph)); o2.zero_grad(); loss.backward(); o2.step()
        if step % 250 == 249: DIAG["pixel"].append(LOG[-1])
    print("seed", seed, "diagnostics every 250 steps (cons, sens hinge, between-sd): wedge", [tuple(round(v, 3) for v in d_) for d_ in DIAG["wedge"][-2:]], "pixel", [tuple(round(v, 3) for v in d_) for d_ in DIAG["pixel"][-2:]], flush=True)
    h.eval(); ph.eval()

    @torch.no_grad()
    def brk_w(x, ft):
        q = h((x[None] * ft)[None])[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()

    @torch.no_grad()
    def qp_of(x, ft):
        return torch.stack([region_quantities(ph((x * ft[s_])[:, None]), ft[s_][None])[0] for s_ in range(6)])  # (6,T,K)

    @torch.no_grad()
    def brk_p(x, ft):
        q = qp_of(x, ft); return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()

    @torch.no_grad()
    def pixel_break(x, ft, DD):  # per-pixel break at the last frame, per wedge: |q_T(p) - q_0 at the tissue's place|, only inside the wedge footprint
        out = torch.zeros(x.shape[-2:], device=DEV); lab = ft[:, -1].argmax(0); res = []
        for s_ in range(6):
            qm = ph((x[[0, -1]] * ft[s_][[0, -1]])[:, None]); b = (qm[1:] - warp(qm[:1], DD)).norm(dim=1)[0]; m = (ft[s_, -1] > 0.5); out = torch.where(m, b, out); res.append(m)
        return out, torch.stack(res)
    Bw, Bp, pix = [], [], []
    for j in range(200):
        xx, ft_ = Xf[j].to(DEV).float(), Ft[j].to(DEV).float(); Bw.append(brk_w(xx, ft_)); Bp.append(brk_p(xx, ft_))
    Bw, Bp = np.stack(Bw), np.stack(Bp); muw, sdw, mup, sdp = Bw.mean(0), Bw.std(0) + 1e-6, Bp.mean(0), Bp.std(0) + 1e-6
    pw = [[] for _ in range(6)]
    for j in range(100):
        xx, ft_ = Xf[j].to(DEV).float(), Ft[j].to(DEV).float(); _, DD0, _ = mk(cyc[idx[j]], ed[idx[j]]); bm, ms = pixel_break(xx, ft_, DD0[-1:])
        for s_ in range(6): pw[s_].append(bm[ms[s_]].cpu().numpy())
    mpw = np.array([np.concatenate(v).mean() for v in pw]); spw = np.array([np.concatenate(v).std() + 1e-6 for v in pw])
    for k_, r in enumerate(sel):
        x, D, ft = mk(win[r], edm[r]); SCW.setdefault(k_, []).append(-((brk_w(x, ft) - muw) / sdw).mean(1)); SCP.setdefault(k_, []).append(-((brk_p(x, ft) - mup) / sdp).mean(1))
        bm, ms = pixel_break(x, ft, D[-1:]); z = torch.zeros_like(bm)
        for s_ in range(6): z = torch.where(ms[s_], -((bm - float(mpw[s_])) / float(spw[s_])), z)
        MAP.setdefault(k_, []).append(z.cpu().numpy())
        if seed == 0:
            FOOT[k_] = ft[:, -1].cpu().numpy()
    print("seed", seed, "done", flush=True); del Xf, Ft


def shade(img, foot, s, ax):
    lo, hi = np.percentile(img, [1, 99]); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); r = s - s.mean(); r = np.clip(r / (np.abs(r).max() + 1e-9), 0, 1); lab = foot.argmax(0); inside = foot.max(0) > .5; rgba = np.zeros(img.shape + (4,))
    for w_ in range(6):
        sl = inside & (lab == w_); rgba[sl] = CM(0.15 + 0.85 * r[w_]) if r[w_] > 0 else (1, 1, 1, 0); rgba[sl, 3] = 0.62 if r[w_] > 0 else 0
    ax.imshow(rgba); ax.set_xticks([]); ax.set_yticks([])


fig, axs = plt.subplots(4, 4, figsize=(7.4, 7.0)); fig.subplots_adjust(left=0.015, right=0.995, top=0.93, bottom=0.02, wspace=0.03, hspace=0.18); info = []
for k_, r in enumerate(sel):
    img = np.asarray(win[r])[-1]; foot = FOOT[k_]; lab = L[r]; Sw, Sp = np.array(SCW[k_]), np.array(SCP[k_]); aw = [roc_auc_score(lab, s_[A[r]]) for s_ in Sw]; ap = [roc_auc_score(lab, s_[A[r]]) for s_ in Sp]; info.append((int(r), float(np.mean(aw)), float(np.mean(ap))))
    lo, hi = np.percentile(img, [1, 99]); ax = axs[k_, 0]; ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    for j in range(6):
        if lab[j]: ax.contour(foot[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=1.6)
    ax.set_title(f"expert infarct: {lab.sum()} of 6 segments", fontsize=6.0, color=NAVY, pad=2); ax.set_xticks([]); ax.set_yticks([])
    ax = axs[k_, 1]; shade(img, foot, Sw.mean(0), ax); ax.set_title(f"6-wedge head, AUROC {np.mean(aw):.2f} ({np.std(aw, ddof=1):.2f})", fontsize=6.0, color=NAVY, pad=2)
    ax = axs[k_, 2]; m_ = np.mean(MAP[k_], 0); ring = foot.max(0) > .5; rel = m_ - m_[ring].mean(); rel = np.clip(rel / (np.percentile(np.abs(rel[ring]), 99) + 1e-9), 0, 1); ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); rgba = np.zeros(img.shape + (4,)); rgba[ring] = CM(0.15 + 0.85 * rel[ring]); rgba[ring, 3] = np.where(rel[ring] > 0, 0.7, 0); ax.imshow(rgba); ax.set_title("pixel-wise map", fontsize=6.0, color=NAVY, pad=2); ax.set_xticks([]); ax.set_yticks([])
    for j in range(6):
        if lab[j]: ax.contour(foot[A[r][j]] > .5, levels=[.5], colors=[GOLD], linewidths=0.9)
    ax = axs[k_, 3]; shade(img, foot, Sp.mean(0), ax); ax.set_title(f"wedges from pixel head, AUROC {np.mean(ap):.2f} ({np.std(ap, ddof=1):.2f})", fontsize=6.0, color=NAVY, pad=2)
fig.suptitle("HMC-QU (A4C), ES frame; gold: expert-labelled infarct; red: relative deficit score (5 seeds)", fontsize=7, color=NAVY)
Path("reports/hmcqu").mkdir(parents=True, exist_ok=True); fig.savefig("reports/hmcqu/pixel_vs_wedge_matched.png", dpi=200, bbox_inches="tight"); print(info); print("written")
