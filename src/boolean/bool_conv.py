"""Pure Boolean Noether head: a convolutional NAND network with switches, then a thermometer-coded global popcount and the recurrent-free NAND read-out of nand_net.NandNet.
Convolutional layer: C units (channels); unit c reads TWO bits chosen once at random (fixed wiring) from its 3x3 neighbourhood over all channels of the previous layer; each of the 2 connections has a switch (pass = read the bit, interrupt = read 1); output = NAND of the two. The wiring and the switches are SHARED across positions (like convolution weights).
Stride 2 per layer. Soft view: switches are probabilities, NAND(a, b) = 1 - a*b (as nand_net.forward_soft). Hard view: bools. Global pooling: fraction of ones over positions (a popcount), thresholded at quantiles (the thermometer comparators) -> bits into the NandNet read-out."""
import torch
import torch.nn.functional as F

from src.boolean.nand_net import NandNet


class BoolConvHead:
    def __init__(self, c_in=4, chans=(128, 128, 128), n_read=1024, read_ticks=4, ticks=6, n_thr=8, seed=0, device="cuda"):
        g = torch.Generator().manual_seed(seed); self.dev, self.chans, self.c_in, self.n_thr = device, chans, c_in, n_thr; self.idx = []; cp = c_in
        for c in chans:
            self.idx.append(torch.randint(0, cp * 9, (c, 2), generator=g).to(device)); cp = c
        self.read = NandNet(n_in=chans[-1] * n_thr, n_units=n_read, k_out=4, units_per_q=16, ticks=ticks, seed=seed + 1000, device=device, read_ticks=read_ticks); self.thr = None

    def n_switches(self):
        return sum(2 * c for c in self.chans) + self.read.n_switches()

    def init_params(self, scale=0.5):
        th = [(torch.randn(c, 2, device=self.dev) * scale + 1.0).requires_grad_(True) for c in self.chans]; return th, (torch.randn(self.read.N, 2, device=self.dev) * scale + 1.0).requires_grad_(True)

    # soft: x (B,Cin,H,W) in {0,1}; p list of (C,2) probabilities
    def conv_soft(self, x, p):
        for idx, pl in zip(self.idx, p):
            U = F.unfold(x, 3, padding=1, stride=2); B, _, L = U.shape; a = U[:, idx[:, 0]]; b = U[:, idx[:, 1]]; a = pl[:, 0][None, :, None] * a + (1 - pl[:, 0])[None, :, None]; b = pl[:, 1][None, :, None] * b + (1 - pl[:, 1])[None, :, None]
            h = int(L ** .5); x = (1 - a * b).reshape(B, -1, h, h)
        return x.mean((2, 3))  # (B,C) fraction of ones

    @torch.no_grad()
    def conv_hard(self, x, sw):  # x bool (B,Cin,H,W); sw list of (C,2) bool
        x = x.float()
        for idx, s in zip(self.idx, sw):
            U = F.unfold(x, 3, padding=1, stride=2); B, _, L = U.shape; a = (U[:, idx[:, 0]] > 0.5) | ~s[:, 0][None, :, None]; b = (U[:, idx[:, 1]] > 0.5) | ~s[:, 1][None, :, None]
            h = int(L ** .5); x = (~(a & b)).float().reshape(B, -1, h, h)
        return x.mean((2, 3))

    def therm_soft(self, m, tau):
        return torch.sigmoid((m[:, :, None] - self.thr[None]) / tau).flatten(1)

    def therm_hard(self, m):
        return (m[:, :, None] > self.thr[None]).flatten(1)

    def forward_soft(self, x, p, pr, tau=0.02):
        return self.read.forward_soft(self.therm_soft(self.conv_soft(x, p), tau)[:, None, :], pr)

    @torch.no_grad()
    def forward_hard(self, x, sw, swr, chunk=512):
        out = []
        for i in range(0, len(x), chunk):
            m = self.conv_hard(x[i:i + chunk], sw); out.append(self.read.forward_hard(self.therm_hard(m)[:, None, :], swr))
        return torch.cat(out)

    @torch.no_grad()
    def set_thresholds(self, x, p=None, sw=None, n=2048):  # quantile thresholds of the pooled fractions (normal training data) for the current (soft or hard) conv stack
        m = self.conv_soft(x[:n], p) if p is not None else self.conv_hard(x[:n], sw); q = torch.arange(1, self.n_thr + 1, device=self.dev) / (self.n_thr + 1); self.thr = torch.quantile(m, q, dim=0).T.contiguous()  # (C, n_thr)
