"""Conditional regional normality ('segment completion'): a small network that predicts one wall segment's motion trajectory from the OTHER five segments of the same heart, trained on NORMAL hearts only (EF >= 50%), label-free. Usage: TPN_ALLOW_TEST=1 python -m scripts.regional_train
Segment features per (segment, frame): [log det J, strain along, strain across, cavity-wedge area change] x 25 frames = 100 numbers (the label-free adult pipeline, 100-step refinement). Geometry is made canonical so that the model transfers between datasets: from the ED centroids, each segment gets (wall = left/right of the mean centroid, level = rank in y: base / mid / apex);
the context of target segment j = the 2 other segments of its own wall (ordered base -> apex) and the 3 segments of the opposite wall (ordered base -> apex); the model is mirror-symmetric (it never uses which wall is left/right) and sees the target's LEVEL (3-way) only. Input 5 x 100, output 100. MLP 500+3 -> 256 -> 256 -> 100, MSE on standardised features.
Training data: the 1,500 normal adult TRAIN windows of data/cache/turing_feats_train.npz (geometry recomputed from the human ED outlines). Output runs/regional_adult.pt (weights, standardisation, per-level residual statistics)."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.metrics.segfeatures import a4c_segments  # noqa: E402


def canonical(cent):
    """cent (6,2) ED centroids -> (target_level (6,), ctx_idx (6,5)): wall by x vs mean, level by y rank (0 base = largest y, 2 apex); ctx = same wall others (base->apex) then opposite wall (base->apex)."""
    cx = cent[:, 0].mean(); right = cent[:, 0] > cx
    if right.sum() != 3:
        right = np.arange(6) >= 3
    level = np.zeros(6, int); ctx = np.zeros((6, 5), int)
    for w in (False, True):
        ids = np.nonzero(right == w)[0]; order = ids[np.argsort(-cent[ids, 1])]
        for r, j in enumerate(order):
            level[j] = r
    for j in range(6):
        same = [k for k in range(6) if k != j and right[k] == right[j]]; opp = [k for k in range(6) if right[k] != right[j]]; ctx[j] = np.array(sorted(same, key=lambda k: level[k]) + sorted(opp, key=lambda k: level[k]))
    return level, ctx


class Net(nn.Module):
    def __init__(self, d=100, h=256):
        super().__init__(); self.f = nn.Sequential(nn.Linear(5 * d + 3, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d))

    def forward(self, ctx, level):  # ctx (B,5,d), level (B,) long
        return self.f(torch.cat([ctx.flatten(1), nn.functional.one_hot(level, 3).float()], 1))


def build(F, cent):  # F (n,6,25,4), cent (n,6,2) -> X (n,6,5,100), level (n,6), Y (n,6,100) in raw units
    n = len(F); Fr = F.reshape(n, 6, 100); X = np.zeros((n, 6, 5, 100), np.float32); lev = np.zeros((n, 6), int)
    for i in range(n):
        level, ctx = canonical(cent[i]); lev[i] = level
        for j in range(6):
            X[i, j] = Fr[i, ctx[j]]
    return X, lev, Fr


if __name__ == "__main__":
    cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}; d = load(cfg, "TRAIN", 2500); idx = np.arange(len(d["ef"])); idx = idx[d["ef"] >= 50]; idx = np.sort(np.random.default_rng(1).permutation(idx)[:1500]); Fz = np.load("data/cache/turing_feats_train.npz")["F"]; cents = []
    yy, xx = np.mgrid[:112, :112]
    for i in idx:
        m = d["ed"][i]
        if m.sum() < 50:
            continue
        sg, _, _ = a4c_segments(m, band_masks(m[None], 7)[0]); cents.append(np.array([[(xx * s).sum() / (s.sum() + 1e-6), (yy * s).sum() / (s.sum() + 1e-6)] for s in sg]))
    cent = np.stack(cents); assert len(cent) == len(Fz), (len(cent), len(Fz)); X, lev, Y = build(Fz, cent); n = len(Fz); rng = np.random.default_rng(0); perm = rng.permutation(n); va, tr = perm[:300], perm[300:]
    mu, sd = Y[tr].mean((0, 1)), Y[tr].std((0, 1)) + 1e-6; nz = lambda a: (a - mu) / sd; torch.manual_seed(0); net = Net().cuda(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3); best = (1e9, None)
    T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).cuda(); Xt, Yt = T(nz(X)), T(nz(Y)); Lt = torch.from_numpy(lev).cuda()
    for ep in range(60):
        net.train(); p = np.random.permutation(tr)
        for b in range(0, len(p) - 31, 32):
            i = p[b:b + 32]; ctx = Xt[i].reshape(-1, 5, 100); l = Lt[i].reshape(-1); y = Yt[i].reshape(-1, 100); ctx = ctx + 0.05 * torch.randn_like(ctx); loss = ((net(ctx, l) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xt[va].reshape(-1, 5, 100), Lt[va].reshape(-1)) - Yt[va].reshape(-1, 100)) ** 2).mean())
        if v < best[0]:
            best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad():
        P = net(Xt.reshape(-1, 5, 100), Lt.reshape(-1)).cpu().numpy().reshape(n, 6, 100) * sd + mu
    mag = lambda a: np.abs(a).reshape(a.shape[0], 6, 25, 4).mean((2, 3)); deficit = mag(P) - mag(Y); stats = {int(l): (float(deficit[lev == l][tr_].mean()) if False else None) for l in range(3)}
    dtr = deficit[tr]; ltr = lev[tr]; dm = np.array([dtr[ltr == l].mean() for l in range(3)]); ds = np.array([dtr[ltr == l].std() for l in range(3)]); print("best val MSE (standardised)", round(best[0], 3), "epoch", best[2], "| baseline (predict mean) 1.0 | deficit sd by level", ds.round(3))
    torch.save(dict(state=best[1], mu=mu, sd=sd, dm=dm, ds=ds), "runs/regional_adult.pt")
