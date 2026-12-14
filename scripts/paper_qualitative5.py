"""Qualitative figure over five seeds: wedge deficit = mean over the 5 seeds of the shared head's wedge score (each seed: its own tracker and its own fast shared head, 6 wedges), relative to the recording's mean; titles give the within-recording AUROC as mean (sd over seeds). Outlines: tracker and segmenter of seed 0. Recordings drawn with the same fixed seed as before. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.paper_qualitative5"""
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
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)); _ctl = rng.choice(ctl, 2, replace=False)  # the two no-infarct recordings are drawn (keeps the random stream, so the EchoNet examples stay the same) but no longer shown
cy, em, ef, _ = get("adult", "test"); okw = em.sum((1, 2)) > 50; pick = list(rng.choice(np.where(okw & (ef >= 58) & (ef <= 70))[0], 2, replace=False)) + list(rng.choice(np.where(okw & (ef < 30))[0], 2, replace=False))
items = [("h", r, win[r], edm[r]) for r in sel] + [("e", i, cy[i], em[i]) for i in pick]
cyc, ed, _, _ = get("adult", "train"); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; P = lambda m: segment_masks(m, m.astype(np.float32), 3)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


SC = {}; FOOT = {}; OUT = {}; MAPZ = {}
import torch.nn.functional as _Fn  # noqa: E402
for seed in range(5):
    name = "b32d4_edonly_s4000" if seed == 0 else f"b32d4_edonly_s4000_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()

    @torch.no_grad()
    def mk(w, m):
        x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(P(m)).to(DEV); return (x[None] * sector_footprints(sgm, D)).half(), D, sgm
    Xtr = torch.stack([mk(cyc[i], ed[i])[0].cpu() for i in idx]); torch.manual_seed(seed); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(seed)
    for _ in range(1500):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sl = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    h.eval(); torch.save(h.state_dict(), f"runs/fig4_heads_s{seed}.pt")  # saved: maps and scores can be recomputed without retraining

    @torch.no_grad()
    def pix_peak_map(X, mu_, sd_):  # per-pixel decomposition of the PEAK break: c(p) = <d_t*(p), mean_p d_t*> / |mean_p d_t*| at the peak frame t*; its mean over pixels is the peak break; z-scored like the wedge score
        ch = h.heads[0]; f = ch.f[:9](X.float().reshape(-1, 1, *X.shape[-2:])); qm = torch.einsum("kc,nchw->nkhw", ch.f[11].weight, f) + ch.f[11].bias[None, :, None, None]; qm = qm.reshape(X.shape[0], X.shape[1], qm.shape[1], *qm.shape[-2:])
        d = qm[:, 1:] - qm[:, :1]; dbar = d.mean((-1, -2)); nrm = dbar.norm(dim=-1); ts = nrm.argmax(1); out = []
        for w_ in range(X.shape[0]):
            t_ = int(ts[w_]); c_ = (d[w_, t_] * dbar[w_, t_][:, None, None]).sum(0) / (nrm[w_, t_] + 1e-9); out.append(-((c_ - float(mu_[w_])) / float(sd_[w_]))); 
        return torch.stack(out).cpu().numpy()

    @torch.no_grad()
    def brk(X):
        q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()
    B = np.stack([brk(Xtr[i].to(DEV)) for i in range(200)]).max(-1); mu, sd = B.mean(0), B.std(0) + 1e-6; del Xtr  # regional readout: z-score of the PEAK break over the beat
    for k_, (kind, i, w, m) in enumerate(items):
        X, D, sgm = mk(w, m); SC.setdefault(k_, []).append(-((brk(X).max(1) - mu) / sd))
        if kind == "h": MAPZ.setdefault(k_, []).append(pix_peak_map(X, mu, sd))
        if seed == 0:
            FOOT[k_] = sector_footprints(sgm, D)[:, -1].cpu().numpy(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); OUT[k_] = (warp(e, D[-1:])[0, 0].cpu().numpy() > .5)
    print("seed", seed, "done", flush=True)
seg = load_model("adult_b48e40_c50"); MASK = {}
for k_, (kind, i, w, m) in enumerate(items):
    with torch.no_grad():
        a = (torch.sigmoid(seg(torch.from_numpy(np.asarray(w, np.float32))[:, None].cuda()))[:, 0] > .5); MASK[k_] = a[int(a.sum((1, 2)).argmin())].cpu().numpy()


# everything the figure needs is saved, so layout changes never need a retrain: python -m scripts.paper_qualitative_plot
Path("reports/hmcqu").mkdir(parents=True, exist_ok=True)
np.savez("reports/hmcqu/fig4_cache.npz", kind=np.array([it[0] for it in items]), idx=np.array([int(it[1]) for it in items]), img=np.stack([np.asarray(it[2], np.float32)[-1] for it in items]), msum=np.array([float(it[3].sum()) for it in items]),
         SC=np.stack([np.array(SC[k_]) for k_ in range(len(items))]), FOOT=np.stack([FOOT[k_] for k_ in range(len(items))]).astype(np.float16), OUT=np.stack([OUT[k_] for k_ in range(len(items))]), MASK=np.stack([MASK[k_] for k_ in range(len(items))]),
         ef=np.array([float(ef[it[1]]) if it[0] == "e" else np.nan for it in items]), lab=np.stack([L[it[1]] if it[0] == "h" else np.zeros(6, int) for it in items]), Arow=np.stack([A[it[1]] if it[0] == "h" else np.arange(6) for it in items]), mapz=np.stack([np.array(MAPZ[k_]) for k_ in range(len(items)) if items[k_][0] == "h"]))
from scripts.paper_qualitative_plot import draw  # noqa: E402
draw()
