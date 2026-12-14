import torch

from src.models.refine import chain_fields, refine
from src.models.warp import identity_grid, warp


def _blob(h=64, c=(32, 32), s=8.0):
    g = identity_grid(h, h)
    return torch.exp(-((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2) / (2 * s ** 2))


def test_chain_fields_zero_first_and_shapes():
    d = torch.zeros(4, 2, 32, 32)
    D = chain_fields(d)
    assert D.shape == (5, 2, 32, 32) and D.abs().max() == 0


def test_refine_recovers_a_shift_that_init_misses():
    # textured frames (speckle-like): x1 is x0 shifted 4 px to the right; init says "no motion"
    import torch.nn.functional as F
    torch.manual_seed(0)
    tex = F.avg_pool2d(torch.randn(1, 1, 80, 80), 3, 1, 1)[0, 0]
    x0 = tex[8:72, 8:72]; x1 = tex[8:72, 4:68]  # x1(p) = x0(p - 4 in x): content moves +4
    cyc = torch.stack([x0, x1])
    D0 = torch.zeros(2, 2, 64, 64)
    err0 = ((warp(x0[None, None], D0[1:]) - x1[None, None]) ** 2)[..., 8:-8, 8:-8].mean()
    D = refine(cyc, D0, steps=100, lr=0.2, lam=0.05, win=9, ctrl=4)
    err1 = ((warp(x0[None, None], D[1:]) - x1[None, None]) ** 2)[..., 8:-8, 8:-8].mean()
    assert err1 < 0.3 * err0
    # backward-warp convention: out(p) = x0(p + D(p)); content moved +4 in x, so D_x should be about -4 away from the border
    assert -5.0 < D[1, 0, 20:44, 20:44].mean() < -3.0
