import numpy as np
import torch

from src.losses.registration import divergence, incompressibility, jacobian_det, ncc, smoothness
from src.metrics.tracking import area_drift, dice, hd95, pct_negative_jacobian
from src.models.unet import RegUNet
from src.models.warp import compose, identity_grid, warp


def _rot(h=32, w=32, ang=0.1):
    g = identity_grid(h, w)
    c = torch.tensor([(w - 1) / 2, (h - 1) / 2]).view(2, 1, 1)
    r = g - c
    rot = torch.stack([r[0] * np.cos(ang) - r[1] * np.sin(ang), r[0] * np.sin(ang) + r[1] * np.cos(ang)])
    return (rot - r)[None]


def test_rotation_zero_divergence_and_unit_jacobian():
    d = _rot(ang=0.01)
    assert divergence(d).abs().max() < 2.1 * (1 - np.cos(0.01))  # only the O(theta^2) term remains
    assert (jacobian_det(_rot(ang=0.3)) - 1).abs().max() < 1e-4  # exact for a linear field


def test_expansion_has_divergence():
    g = identity_grid(16, 16)[None]
    d = 0.1 * g
    assert torch.allclose(divergence(d), torch.full((1, 15, 15), 0.2), atol=1e-5)
    assert incompressibility(d) > 0


def test_zero_disp_losses():
    d = torch.zeros(1, 2, 16, 16)
    assert smoothness(d) == 0 and incompressibility(d) == 0 and pct_negative_jacobian(d) == 0
    x = torch.randn(1, 1, 16, 16)
    assert ncc(x, x) < 1e-3
    assert torch.allclose(warp(x, d), x, atol=1e-5)


def test_ncc_penalises_mismatch():
    x = torch.randn(1, 1, 32, 32)
    assert ncc(x, torch.randn(1, 1, 32, 32)) > 0.8


def test_warp_translation():
    x = torch.zeros(1, 1, 16, 16); x[..., 8, 8] = 1
    d = torch.zeros(1, 2, 16, 16); d[:, 0] = 2  # out(p)=x(p+2) -> blob moves to x=6
    assert warp(x, d)[0, 0, 8, 6] > 0.99


def test_compose_matches_sequential_warp():
    g = identity_grid(24, 24)[None]
    x = torch.sin(g[:, :1] / 4) * torch.cos(g[:, 1:] / 5)
    a = 0.5 * torch.sin(g.flip(1) / 7)
    b = 0.5 * torch.cos(g / 6)
    seq = warp(warp(x, b), a)
    # bilinear resampling is not exactly associative; compare away from the border
    assert (seq - warp(x, compose(a, b)))[..., 3:-3, 3:-3].abs().max() < 3e-2
    a_int = torch.zeros_like(a); a_int[:, 0] = 2  # integer shift: exact
    seq = warp(warp(x, b), a_int)
    assert (seq - warp(x, compose(a_int, b)))[..., 3:-3, 3:-3].abs().max() < 1e-5


def test_negative_jacobian_detected():
    d = torch.zeros(1, 2, 16, 16); d[:, 0] = -2 * identity_grid(16, 16)[0]  # fold
    assert pct_negative_jacobian(d) > 90


def test_dice_hd95():
    a = np.zeros((20, 20), bool); a[5:15, 5:15] = 1
    assert dice(a, a) == 1 and dice(a, ~a) == 0
    assert hd95(a, a) == 0
    b = np.roll(a, 3, 1)
    assert 2 < hd95(a, b) <= 3.01


def test_area_drift():
    assert area_drift([10, 10, 10]) == 0
    assert abs(area_drift([10, 11, 9]) - 0.1) < 1e-9


def test_unet_shape_and_init_identity():
    n = RegUNet()
    out = n(torch.randn(2, 2, 64, 64))
    assert out.shape == (2, 2, 64, 64) and out.abs().max() < 0.1


def test_disc_volume_of_a_sphere_like_ellipse():
    from src.metrics.volume import disc_volume
    yy, xx = np.mgrid[:128, :128]
    m = ((xx - 64) / 20.0) ** 2 + ((yy - 64) / 40.0) ** 2 < 1  # ellipse: rotating it about its long axis gives a spheroid 4/3 pi a^2 b
    v = disc_volume(m); true = 4 / 3 * np.pi * 20 ** 2 * 40
    assert abs(v - true) / true < 0.08
    assert disc_volume(np.zeros((8, 8), bool)) == 0.0
