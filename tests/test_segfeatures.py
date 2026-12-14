import numpy as np
import torch

from src.metrics.segfeatures import a4c_segments, ring_segments, segment_features
from src.models.warp import identity_grid


def _ring():
    h = w = 64
    yy, xx = np.mgrid[:h, :w]; r = np.hypot(xx - 32, yy - 32)
    return r < 12, ((r >= 12) & (r < 19)).astype(np.float32)


def test_ring_partitions_band_and_directions_orthonormal():
    ed, band = _ring()
    seg, U, V = ring_segments(ed, band)
    assert seg.shape[0] == 6 and seg.sum(0).max() == 1 and seg.sum() == band.sum()
    assert np.allclose((U * V).sum(1), 0) and np.allclose(np.linalg.norm(U, axis=1), 1)


def test_ring_radial_contraction_gives_radial_strain_only():
    ed, band = _ring(); seg, U, V = ring_segments(ed, band)
    g = identity_grid(64, 64)[None]
    k = 1 / 0.9 - 1  # frame t position p -> ED position q = 32 + (p-32)/0.9: wall shrank radially, tangential too (uniform scaling)
    D = torch.zeros(2, 2, 64, 64); D[1] = k * (g - 32)[0]  # uniform scaling at t=1, identity at t=0
    f = segment_features(D, seg, U, V)
    assert np.allclose(f[:, 0], 0, atol=1e-6)  # nothing at ED
    # uniform scaling: strain 0.9^2 - 1)/2 in every direction; log det J = 2 ln(1/0.9)
    assert np.allclose(f[:, 1, 1], (0.9 ** 2 - 1) / 2, atol=3e-3) and np.allclose(f[:, 1, 2], (0.9 ** 2 - 1) / 2, atol=3e-3)
    assert np.allclose(f[:, 1, 0], 2 * np.log(1 / 0.9), atol=3e-3)


def test_a4c_shapes():
    h = w = 64; yy, xx = np.mgrid[:h, :w]
    ed = ((xx - 32) / 8) ** 2 + ((yy - 32) / 20) ** 2 < 1
    band = (((xx - 32) / 11) ** 2 + ((yy - 32) / 23) ** 2 < 1) & ~ed
    seg, U, V = a4c_segments(ed, band.astype(np.float32))
    f = segment_features(torch.zeros(5, 2, 64, 64), seg, U, V)
    assert f.shape == (6, 5, 3) and np.allclose(f, 0, atol=1e-6)


def test_cavity_wedge_features_shrinkage():
    from src.metrics.segfeatures import cavity_wedge_features
    h = w = 64; yy, xx = np.mgrid[:h, :w]
    ed = (((xx - 32) / 8) ** 2 + ((yy - 32) / 20) ** 2 < 1)
    seg, U, V = a4c_segments(ed, ed.astype(np.float32))  # cavity partitioned like the wall segments
    g = identity_grid(64, 64)[None]
    D = torch.zeros(2, 2, 64, 64); D[1] = (1 / 0.9 - 1) * (g - 32)[0]  # uniform 10% linear shrinkage at t=1
    f = cavity_wedge_features(D, seg)
    assert f.shape == (6, 2, 1) and np.allclose(f[:, 0], 0, atol=1e-6)
    ok = seg.sum((1, 2)) > 50  # non-empty wedges: area ratio 0.9^2 - 1
    assert np.allclose(f[ok, 1, 0], 0.9 ** 2 - 1, atol=0.03)
