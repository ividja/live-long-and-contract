import numpy as np
import torch

from src.models.warp import compose, warp


def long_axis(ed_mask):
    """Unit long axis u (apex -> base; apex is the end with smaller y in apical views), perpendicular v, centroid, and
    the extent of the cavity along u. All in (x, y) order."""
    ys, xs = np.nonzero(ed_mask)
    pts = np.stack([xs, ys], 1).astype(np.float64); c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    u = vt[0]
    if u[1] < 0:
        u = -u  # y grows downward: base is at larger y
    v = np.array([-u[1], u[0]])
    pu = (pts - c) @ u
    return u, v, c, pu.min(), pu.max()


def segment_masks(ed_mask, band, n_long=3):
    """(6,H,W) float masks: n_long slabs along the long axis x 2 walls, restricted to `band` (wall proxy)."""
    u, v, c, lo, hi = long_axis(ed_mask)
    h, w = band.shape
    yy, xx = np.mgrid[:h, :w]
    pts = np.stack([xx - c[0], yy - c[1]], -1)
    pu, pv = pts @ u, pts @ v
    slab = np.clip(((pu - lo) / max(hi - lo, 1e-6) * n_long).astype(int), 0, n_long - 1)
    out = [(band > 0) & (slab == k) & ((pv > 0) == side) for side in (False, True) for k in range(n_long)]
    return np.stack(out).astype(np.float32), u, v


def total_field(d):
    """d (T-1,2,H,W) step fields -> displacement from the last frame back to the first (ES pos -> ED pos)."""
    D = d[0:1]
    for t in range(1, len(d)):
        D = compose(d[t:t + 1], D)
    return D


def segment_strain(D, seg, u, v, eps=1e-6):
    """D (1,2,H,W): ES position -> ED position displacement. seg (6,H,W) ED-space masks.
    Returns (6,2): mean Green-Lagrange strain along u and v (ED directions) over each segment's ES footprint."""
    dev = D.device
    dx = torch.gradient(D[0, 0], dim=(0, 1)); dy = torch.gradient(D[0, 1], dim=(0, 1))  # each (d/dy, d/dx)
    J = torch.stack([torch.stack([1 + dx[1], dx[0]], -1), torch.stack([dy[1], 1 + dy[0]], -1)], -2)  # (H,W,2,2) dq/dp, (x,y)
    Jinv = torch.linalg.inv(J)  # F: ED -> ES
    s = warp(torch.from_numpy(seg).to(dev)[None], D)[0]  # (6,H,W) ES footprints
    res = []
    for vec in (u, v):
        t = torch.tensor(vec, dtype=torch.float32, device=dev)
        lam2 = (Jinv @ t).pow(2).sum(-1)  # (H,W)
        E = (lam2 - 1) / 2
        res.append((s * E).sum((1, 2)) / (s.sum((1, 2)) + eps))
    return torch.stack(res, -1).cpu().numpy()
