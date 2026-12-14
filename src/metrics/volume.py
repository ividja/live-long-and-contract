import numpy as np


def disc_volume(mask, n_discs=20):
    """Method-of-discs volume (Simpson) of a binary LV cavity mask, in pixel^3: long axis by PCA, apex-base split into n_discs slabs,
    disc diameter = extent of the mask perpendicular to the long axis within each slab, V = pi/4 * sum(d_i^2) * (L / n_discs)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return 0.0
    pts = np.stack([xs, ys], 1).astype(np.float64); c = pts.mean(0)
    u = np.linalg.svd(pts - c, full_matrices=False)[2][0]; v = np.array([-u[1], u[0]])
    a, b = (pts - c) @ u, (pts - c) @ v; lo, hi = a.min(), a.max(); L = hi - lo
    edges = np.linspace(lo, hi, n_discs + 1); vol = 0.0
    for k in range(n_discs):
        m = (a >= edges[k]) & (a < edges[k + 1] + (1e-9 if k == n_discs - 1 else 0))
        if m.any():
            d = b[m].max() - b[m].min() + 1.0; vol += np.pi / 4 * d * d * (L / n_discs)
    return float(vol)
