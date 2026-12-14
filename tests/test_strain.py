import numpy as np
import torch

from src.metrics.strain import segment_masks, segment_strain
from src.models.warp import identity_grid


def _blob():
    h = w = 64
    yy, xx = np.mgrid[:h, :w]
    ed = ((xx - 32) / 8) ** 2 + ((yy - 32) / 20) ** 2 < 1  # long axis along y
    band = (((xx - 32) / 11) ** 2 + ((yy - 32) / 23) ** 2 < 1) & ~ed
    return ed, band.astype(np.float32)


def test_segments_partition_band():
    ed, band = _blob()
    seg, u, v = segment_masks(ed, band)
    assert seg.shape[0] == 6 and abs(abs(u[1]) - 1) < 1e-2
    assert seg.sum(0).max() == 1 and seg.sum() == band.sum()


def test_strain_of_known_stretch():
    ed, band = _blob()
    seg, u, v = segment_masks(ed, band)
    g = identity_grid(64, 64)[None]
    # ES -> ED map q = p + D; shortening 10% along y in ED means p_y = 0.9 q_y  => D_y = (1/0.9 - 1) * p_y (about centre)
    D = torch.zeros_like(g); D[:, 1] = (1 / 0.9 - 1) * (g[:, 1] - 32)
    s = segment_strain(D, seg, u, v)
    expected_long = (0.9 ** 2 - 1) / 2
    assert np.allclose(s[:, 0], expected_long, atol=2e-3) and np.allclose(s[:, 1], 0, atol=2e-3)
    assert np.allclose(segment_strain(torch.zeros_like(g), seg, u, v), 0, atol=1e-6)
