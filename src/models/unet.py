import torch
import torch.nn as nn


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.LeakyReLU(0.1),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.LeakyReLU(0.1))


class RegUNet(nn.Module):
    """Takes frames (moving, fixed) stacked on channels, outputs displacement (B,2,H,W) in pixels."""

    def __init__(self, in_ch=2, base=16, depth=3):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(in_ch if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([_block(2 * ch[i], ch[i]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(ch[0], 2, 3, padding=1)
        nn.init.normal_(self.out.weight, std=1e-4)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips[-1]
        for i in reversed(range(len(self.up))):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)


class SegUNet(RegUNet):
    """Same U-Net body as the registration network; one input channel, one output channel (cavity logit)."""

    def __init__(self, in_ch=1, base=16, depth=3):
        super().__init__(in_ch=in_ch, base=base, depth=depth)
        self.out = nn.Conv2d(base, 1, 3, padding=1)


class SegUNet2(SegUNet):
    """Two output channels (e.g. LV cavity and myocardium logits)."""

    def __init__(self, in_ch=1, base=32, depth=4):
        super().__init__(in_ch=in_ch, base=base, depth=depth)
        self.out = nn.Conv2d(base, 2, 3, padding=1)
