import torch
import torch.nn.functional as F


def ncc(a, b, win=9, eps=1e-5):
    """Local normalised cross-correlation loss (1 - mean NCC). a, b: (B,1,H,W). 0 when a == b (up to affine)."""
    k = torch.ones(1, 1, win, win, device=a.device) / win ** 2
    f = lambda x: F.conv2d(x, k, padding=win // 2)
    ma, mb = f(a), f(b)
    va, vb = f(a * a) - ma ** 2, f(b * b) - mb ** 2
    cov = f(a * b) - ma * mb
    return 1 - (cov ** 2 / (va * vb + eps)).mean()


def grad(disp):
    """Forward differences of disp (B,2,H,W) -> du/dx, du/dy each (B,2,H-1,W-1) cropped to a common size."""
    dx = disp[..., :-1, 1:] - disp[..., :-1, :-1]
    dy = disp[..., 1:, :-1] - disp[..., :-1, :-1]
    return dx, dy


def smoothness(disp):
    dx, dy = grad(disp)
    return (dx ** 2 + dy ** 2).mean()


def jacobian_det(disp):
    """Det of d(p + u)/dp, shape (B,H-1,W-1). Channel 0 of disp is x-displacement."""
    dx, dy = grad(disp)
    return (1 + dx[:, 0]) * (1 + dy[:, 1]) - dy[:, 0] * dx[:, 1]


def divergence(disp):
    dx, dy = grad(disp)
    return dx[:, 0] + dy[:, 1]


def incompressibility(disp, mask=None):
    """Mean squared log-Jacobian over mask (B,1,H,W); 0 for area-preserving maps. Negative dets are clamped."""
    lj = torch.log(jacobian_det(disp).clamp_min(1e-3))
    if mask is None:
        return (lj ** 2).mean()
    m = mask[:, 0, :-1, :-1]
    return (lj ** 2 * m).sum() / m.sum().clamp_min(1)
