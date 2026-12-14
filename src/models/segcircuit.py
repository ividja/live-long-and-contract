import copy

import numpy as np
import torch
import torch.nn as nn


class Circuit(nn.Module):
    """Reads the first t0 frames of one segment's motion features (t0,3) -> K quantities -> reconstructs frames out_start.. (autoencoder
when t0 = t_total and out_start = 0, forecaster when t0 < t_total and out_start = t0)."""

    def __init__(self, t0=25, t_total=25, f=3, k=4, h=32, out_start=0):
        super().__init__()
        self.t0, self.f = t0, f
        self.enc = nn.Sequential(nn.Linear(t0 * f, h), nn.GELU(), nn.Linear(h, k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.GELU(), nn.Linear(h, (t_total - out_start) * f))

    def forward(self, x):  # x (..., T, f)
        q = self.enc(x[..., :self.t0, :].flatten(-2))
        return self.dec(q).unflatten(-1, (-1, self.f)), q


class Replicated(nn.Module):
    """A set of distinct circuits and an assignment of the S segments to them. One circuit shared by all segments is the
    rotation-equivariant case; one per segment is the independent case."""

    def __init__(self, circuits, assign):
        super().__init__()
        self.circuits = nn.ModuleList(circuits)
        self.assign = [int(a) for a in assign]

    def forward(self, x):  # x (B,S,T,f) -> predicted rest (B,S,T-out_start,f), quantities (B,S,K)
        outs = [None] * x.shape[1]; qs = [None] * x.shape[1]
        for c, circ in enumerate(self.circuits):
            idx = [s for s, a in enumerate(self.assign) if a == c]
            if not idx:
                continue
            o, q = circ(x[:, idx])
            for j, s in enumerate(idx):
                outs[s], qs[s] = o[:, j], q[:, j]
        return torch.stack(outs, 1), torch.stack(qs, 1)

    def n_distinct(self):
        return len(set(self.assign))


def perturbed_copy(circ, sigma, gen=None):
    new = copy.deepcopy(circ)
    with torch.no_grad():
        for p in new.parameters():
            p.add_(sigma * p.abs().mean() * torch.randn_like(p))
    return new


def make_model(kind, n_seg, **kw):
    if kind == "shared":
        return Replicated([Circuit(**kw)], [0] * n_seg)
    if kind == "independent":
        return Replicated([Circuit(**kw) for _ in range(n_seg)], list(range(n_seg)))
    raise ValueError(kind)
