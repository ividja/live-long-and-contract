import torch

from src.losses.conservation import conservation_ratio, variance_floor
from src.models.conservation import ConsHead


def test_conserved_and_varying_between_patients_gives_zero():
    g = torch.randn(8, 1, 3).repeat(1, 10, 1)  # constant over time, different per patient
    assert conservation_ratio(g) < 1e-9


def test_changing_within_patient_is_penalised():
    base = torch.randn(8, 1, 3)
    g = base + 0.5 * torch.randn(8, 10, 3)
    assert conservation_ratio(g) > 0.1


def test_collapsed_constant_is_not_rewarded():
    # constant over time AND over patients: numerator 0, but denominator ~ eps; any tiny wobble explodes the ratio
    g = torch.ones(8, 10, 3) + 1e-2 * torch.randn(8, 10, 3)
    assert conservation_ratio(g) > conservation_ratio(torch.randn(8, 1, 3).repeat(1, 10, 1) + 1e-2 * torch.randn(8, 10, 3))
    assert variance_floor(torch.ones(8, 10, 3)) > 0.9


def test_ref_variant_matches_when_equal():
    g = torch.randn(4, 6, 2)
    assert conservation_ratio(g, g_ref=g) < 1e-12


def test_head_shape():
    assert ConsHead(k=4)(torch.randn(5, 1, 112, 112)).shape == (5, 4)


def test_synthetic_fields_expand_has_divergence_swirl_does_not():
    from src.losses.conservation import synthetic_fields
    from src.losses.registration import divergence
    torch.manual_seed(0)
    ex, sw = synthetic_fields(16, 112, 112, "cpu")
    assert divergence(ex).abs().mean() > 20 * divergence(sw).abs().mean()  # swirl residual = finite-difference error
    assert divergence(sw).abs().max() < 0.05 and ex.abs().max() < 8 and sw.abs().max() < 8


def test_sensitivity_losses_behave():
    from src.losses.conservation import sensitivity_losses
    from src.models.warp import warp
    torch.manual_seed(0)

    class Const(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 2)

    x = torch.randn(8, 1, 112, 112)
    hinge, inv = sensitivity_losses(Const(), x, warp, torch.ones(2))
    assert abs(hinge.item() - 0.25) < 1e-6 and inv.item() == 0  # blind g: full hinge, no invariance cost

    class Mean(torch.nn.Module):  # image mean changes little under any warp
        def forward(self, x):
            return x.mean((1, 2, 3))[:, None].repeat(1, 2)

    assert sensitivity_losses(Mean(), x, warp, torch.ones(2))[0] > 0.2


def test_fixed_den_and_scale_pin_and_decorrelation():
    from src.losses.conservation import decorrelation, variance_target
    g = torch.randn(8, 1, 3).repeat(1, 10, 1)
    assert conservation_ratio(g, fixed_den=1.0) < 1e-9
    big = 5 * g
    assert conservation_ratio(big + 0.5, fixed_den=1.0) < 1e-9 and variance_target(big) > 1.0 > variance_target(g / g.mean(1).std(0))
    x = torch.randn(200, 1, 1); same = x.repeat(1, 1, 3); indep = torch.randn(200, 1, 3)
    assert decorrelation(same) > 0.9 and decorrelation(indep) < 0.05


def test_local_heads_shapes_and_sharing():
    from src.models.local_noether import LocalHeads, sector_footprints
    x = torch.randn(2, 6, 5, 32, 32)
    for kind, n in (("shared", 1), ("independent", 6)):
        m = LocalHeads(kind, 6, 4); assert m(x).shape == (2, 6, 5, 4) and len(m.heads) == n
    m = LocalHeads("shared", 6, 4); perm = torch.randperm(6)
    assert torch.allclose(m(x)[:, perm], m(x[:, perm]), atol=1e-5)  # shared head is permutation-equivariant across sectors
    seg = torch.zeros(6, 32, 32); seg[:, 10:20, 10:20] = 1
    f = sector_footprints(seg, torch.zeros(5, 2, 32, 32)); assert f.shape == (6, 5, 32, 32) and torch.allclose(f[:, 0], seg, atol=1e-5)
