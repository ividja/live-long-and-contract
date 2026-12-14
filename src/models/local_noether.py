import torch
import torch.nn as nn

from src.models.conservation import ConsHead
from src.models.warp import warp


def sector_footprints(seg, Ds):
    """seg (S,H,W) ED-space sector masks, Ds (T,2,H,W) displacement from frame t back to ED. Returns (S,T,H,W): the tissue of each
    sector followed to every frame (soft masks)."""
    S, H, W = seg.shape; T = Ds.shape[0]
    foot = warp(seg[None].expand(T, -1, -1, -1).contiguous(), Ds)  # (T,S,H,W)
    return foot.permute(1, 0, 2, 3)


class LocalHeads(nn.Module):
    """Local conservation heads: one head shared by all sectors (rotation-equivariant, the Penrose case) or one per sector.
    Input: frames multiplied by tracked sector footprints, (B,S,T,H,W) -> quantities (B,S,T,K)."""

    def __init__(self, kind="shared", n_seg=6, k=4):
        super().__init__()
        self.kind, self.n_seg = kind, n_seg
        self.heads = nn.ModuleList([ConsHead(k=k)] if kind == "shared" else [ConsHead(k=k) for _ in range(n_seg)])

    def head_for(self, s):
        return self.heads[0 if self.kind == "shared" else s]

    def forward(self, x):
        B, S, T, H, W = x.shape
        return torch.stack([self.head_for(s)(x[:, s].reshape(-1, 1, H, W)).reshape(B, T, -1) for s in range(S)], 1)
