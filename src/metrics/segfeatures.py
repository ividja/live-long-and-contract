"""Per-segment motion features over time from composed displacement fields.
Segments: A4C -> 3 slabs x 2 walls along the long axis; PSAX -> 6 angular sectors around the LV centroid. Both are cut from the
wall-proxy band around the ED cavity. Features per (segment, frame): [log det J, strain along u, strain across v]."""
import numpy as np
import torch

from src.metrics.strain import segment_masks
from src.models.warp import warp


def ring_segments(ed_mask, band, n=6):
    """(n,H,W) angular sector masks of `band` around the ED centroid; sector 0 starts at angle 0 (image x axis).
    Returns masks, U (n,2) radial unit vectors at sector centres, V (n,2) tangential."""
    ys, xs = np.nonzero(ed_mask)
    cx, cy = xs.mean(), ys.mean()
    h, w = band.shape
    yy, xx = np.mgrid[:h, :w]
    ang = np.arctan2(yy - cy, xx - cx) % (2 * np.pi)
    sec = np.minimum((ang / (2 * np.pi) * n).astype(int), n - 1)
    seg = np.stack([(band > 0) & (sec == k) for k in range(n)]).astype(np.float32)
    mid = (np.arange(n) + 0.5) * 2 * np.pi / n
    U = np.stack([np.cos(mid), np.sin(mid)], 1); V = np.stack([-np.sin(mid), np.cos(mid)], 1)
    return seg, U, V


def a4c_segments(ed_mask, band):
    seg, u, v = segment_masks(ed_mask, band)
    return seg, np.tile(u, (6, 1)), np.tile(v, (6, 1))


@torch.no_grad()
def segment_features(Ds, seg, U, V, eps=1e-6):
    """Ds (T,2,H,W): displacement from frame t back to ED (zeros at t=0). seg (S,H,W), U,V (S,2) numpy.
    Returns (S,T,3) float32."""
    dev = Ds.device; T = Ds.shape[0]
    gx = torch.gradient(Ds[:, 0], dim=(1, 2)); gy = torch.gradient(Ds[:, 1], dim=(1, 2))  # each (d/dy, d/dx)
    J = torch.stack([torch.stack([1 + gx[1], gx[0]], -1), torch.stack([gy[1], 1 + gy[0]], -1)], -2)  # (T,H,W,2,2)
    det = torch.linalg.det(J)
    logdet = torch.log(det.clamp_min(1e-3))
    adj = torch.stack([torch.stack([J[..., 1, 1], -J[..., 0, 1]], -1), torch.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2)
    Jinv = adj / det.clamp_min(0.2)[..., None, None]  # robust inverse: bounded even if a field folds
    s = torch.from_numpy(seg).to(dev)[None].expand(T, -1, -1, -1).contiguous()
    foot = warp(s, Ds)  # (T,S,H,W) footprints at each frame
    den = foot.sum((2, 3)) + eps  # (T,S)
    feats = [((foot * logdet[:, None]).sum((2, 3)) / den)]
    for D in (U, V):
        d = torch.from_numpy(D).float().to(dev)  # (S,2)
        lam2 = torch.einsum("thwij,sj->thwsi", Jinv, d).pow(2).sum(-1)  # (T,H,W,S)
        E = ((lam2 - 1) / 2).clamp(-1, 2).permute(0, 3, 1, 2)  # (T,S,H,W), clamped as a safeguard
        feats.append((foot * E).sum((2, 3)) / den)
    return torch.stack(feats, -1).permute(1, 0, 2).cpu().numpy().astype(np.float32)  # (S,T,3)


@torch.no_grad()
def cavity_wedge_features(Ds, wedge, eps=1e-6):
    """Regional cavity shrinkage: wedge (S,H,W) = the ED cavity partitioned like the wall segments, followed through the beat by Ds
    (T,2,H,W) (frame t back to ED). Returns (S,T,1): area(t)/area(0) - 1 for each wedge (0 at ED, negative as the cavity shrinks)."""
    dev = Ds.device; T = Ds.shape[0]
    s = torch.from_numpy(wedge).to(dev)[None].expand(T, -1, -1, -1).contiguous()
    area = warp(s, Ds).sum((2, 3))  # (T,S)
    return (area / (area[0:1] + eps) - 1).permute(1, 0)[..., None].cpu().numpy().astype(np.float32)
