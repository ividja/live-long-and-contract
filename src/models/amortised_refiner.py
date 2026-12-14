import torch

from src.models.unet import RegUNet
from src.models.warp import warp


class AmortisedRefiner(torch.nn.Module):
    """Feed-forward replacement of the per-video refinement: for every frame t, a U-Net reads (frame t, ED frame, the ED frame warped by the chained tracker field, the chained field, t/T) and outputs a residual added to the chained field."""

    def __init__(self, base=16, depth=3):
        super().__init__()
        self.net = RegUNet(in_ch=6, base=base, depth=depth)

    def forward(self, x, D0):
        """x (T,H,W) frames, D0 (T,2,H,W) chained ED-anchored fields (zeros at t = 0) -> refined fields (T,2,H,W)."""
        T, H, W = x.shape; xt = x[1:, None]; x0 = x[0:1, None].expand(T - 1, -1, -1, -1); tt = (torch.arange(1, T, device=x.device).float() / (T - 1)).view(-1, 1, 1, 1).expand(-1, 1, H, W)
        inp = torch.cat([xt, x0, warp(x0, D0[1:]), D0[1:] / 10.0, tt], 1); D = D0[1:] + self.net(inp) * 10.0
        return torch.cat([torch.zeros_like(D[0:1]), D])
