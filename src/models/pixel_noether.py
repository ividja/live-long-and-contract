import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelHead(nn.Module):
    """Fully convolutional Noether head: a frame (N,1,H,W) -> a map of K quantities (N,K,H,W), one per pixel (no global pooling).
    Quantities of any region (wedge, fine sector, anatomical segment) follow afterwards as the footprint-weighted mean of the map,
    so the partition into wedges is chosen after the pixel-wise model is trained."""

    def __init__(self, k=4, base=16):
        super().__init__()
        c = [base, 2 * base, 4 * base]
        self.f = nn.Sequential(nn.Conv2d(1, c[0], 3, stride=2, padding=1), nn.GroupNorm(4, c[0]), nn.LeakyReLU(0.1),  # 56x56
                               nn.Conv2d(c[0], c[1], 3, padding=2, dilation=2), nn.GroupNorm(4, c[1]), nn.LeakyReLU(0.1),
                               nn.Conv2d(c[1], c[2], 3, padding=4, dilation=4), nn.GroupNorm(4, c[2]), nn.LeakyReLU(0.1),
                               nn.Conv2d(c[2], k, 1))

    def forward(self, x):
        return F.interpolate(self.f(x), size=x.shape[-2:], mode="bilinear", align_corners=False)


def region_quantities(qmap, foot):
    """qmap (T,K,H,W), foot (S,T,H,W) tracked region footprints -> (S,T,K): footprint-weighted mean of the pixel quantities."""
    num = torch.einsum("stxy,tkxy->stk", foot, qmap)
    return num / (foot.sum((-1, -2))[..., None] + 1e-3)


class MeanWrap(nn.Module):
    """Adapter for the sensitivity losses (they expect (N,1,H,W) -> (N,K)): spatial mean of the pixel map."""

    def __init__(self, head):
        super().__init__(); self.head = head

    def forward(self, x):
        return self.head(x).mean((-1, -2))
