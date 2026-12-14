import torch


def conservation_ratio(g_seq, g_ref=None, g_den=None, eps=1e-3, fixed_den=None):
    """g_seq (B,T,K): quantities of each patient's frames over a cycle window. Numerator: mean over t of
    ||g_{t+1} - g_t||^2 per quantity; denominator: variance across patients of the cycle mean (plan, Phase 1 loss).
    g_ref optionally replaces g_t in the numerator (used with g_seq = g(predicted frames), g_ref = g(real frames))."""
    if g_ref is None:
        num = ((g_seq[:, 1:] - g_seq[:, :-1]) ** 2).mean((0, 1))
    else:
        num = ((g_seq - g_ref) ** 2).mean((0, 1))
    den = (g_seq if g_den is None else g_den).mean(1).var(0, unbiased=False) + eps
    if fixed_den is not None:
        den = torch.full_like(den, fixed_den)  # scale pinned elsewhere (variance_target), so conservation cannot be diluted
    return (num / den).mean()


def variance_floor(g_seq, target=1.0, eps=1e-4):
    """VICReg-style fallback: keep the between-patient std of the cycle mean above `target`."""
    std = (g_seq.mean(1).var(0, unbiased=False) + eps).sqrt()
    return torch.relu(target - std).mean()


def _blob_params(n, h, w, device, d_range=(3.0, 6.0), sig_range=(10.0, 25.0)):
    cx = torch.rand(n, device=device) * (w * 0.5) + w * 0.25
    cy = torch.rand(n, device=device) * (h * 0.5) + h * 0.25
    sig = torch.rand(n, device=device) * (sig_range[1] - sig_range[0]) + sig_range[0]
    d = (torch.rand(n, device=device) * (d_range[1] - d_range[0]) + d_range[0]) * (torch.randint(0, 2, (n,), device=device) * 2 - 1)
    return cx, cy, sig, d


def synthetic_fields(n, h, w, device):
    """Backward displacement fields (n,2,H,W) in pixels: `expand` has divergence (area-changing, up to ~6 px),
    `swirl` is exactly divergence-free (rotation with radius-dependent angle). Same envelope and magnitude."""
    ys, xs = torch.meshgrid(torch.arange(h, device=device).float(), torch.arange(w, device=device).float(), indexing="ij")
    out = []
    for kind in ("expand", "swirl"):
        cx, cy, sig, d = _blob_params(n, h, w, device)
        px, py = xs[None] - cx[:, None, None], ys[None] - cy[:, None, None]
        s = sig[:, None, None]; g = torch.exp(-(px ** 2 + py ** 2) / (2 * s ** 2) + 0.5); dd = d[:, None, None]
        if kind == "expand":
            ux, uy = dd * px / s * g, dd * py / s * g
        else:
            ux, uy = dd * py / s * g, -dd * px / s * g
        out.append(torch.stack([ux, uy], 1))
    return out[0], out[1]


def sensitivity_losses(head, x, warp_fn, den, margin=0.25):
    """x (N,1,H,W) real frames. Returns (hinge: g must change under area-changing deformation by >= margin x between-patient
    variance, invariance: g must not change under the area-preserving swirl). den (K,) detached between-patient variance."""
    n, _, h, w = x.shape
    ex, sw = synthetic_fields(n, h, w, x.device)
    g0 = head(x)
    r_ex = ((head(warp_fn(x, ex)) - g0) ** 2).mean(0) / den
    r_sw = ((head(warp_fn(x, sw)) - g0) ** 2).mean(0) / den
    return torch.relu(margin - r_ex).mean(), r_sw.mean()


def variance_target(g_seq, target=1.0, eps=1e-4):
    """Two-sided scale pin: between-patient std of the cycle mean should equal `target` (floor and ceiling)."""
    std = (g_seq.mean(1).var(0, unbiased=False) + eps).sqrt()
    return ((std - target) ** 2).mean()


def decorrelation(g_seq, eps=1e-4):
    """VICReg-style covariance term on standardised quantities: mean squared off-diagonal correlation across K."""
    g = g_seq.reshape(-1, g_seq.shape[-1]); g = (g - g.mean(0)) / (g.std(0) + eps)
    c = g.T @ g / (g.shape[0] - 1); off = c - torch.diag(torch.diag(c))
    return (off ** 2).sum() / max(c.shape[0] * (c.shape[0] - 1), 1)
