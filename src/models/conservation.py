import torch.nn as nn


class ConsHead(nn.Module):
    """Maps frames (N,1,H,W) to K numbers each."""

    def __init__(self, k=4, base=16):
        super().__init__()
        c = [base, 2 * base, 4 * base]
        layers, i = [], 1
        for o in c:
            layers += [nn.Conv2d(i, o, 3, stride=2, padding=1), nn.GroupNorm(4, o), nn.LeakyReLU(0.1)]
            i = o
        self.f = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(i, k))

    def forward(self, x):
        return self.f(x)
