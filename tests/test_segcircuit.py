import numpy as np
import torch

from src.models.segcircuit import Circuit, Replicated, make_model, perturbed_copy


def test_shapes_and_assignment():
    x = torch.randn(5, 6, 25, 3)
    for kind, n in (("shared", 1), ("independent", 6)):
        m = make_model(kind, 6)
        o, q = m(x)
        assert o.shape == (5, 6, 25, 3) and q.shape == (5, 6, 4) and m.n_distinct() == n


def test_shared_circuit_is_equivariant_to_segment_permutation():
    m = make_model("shared", 6); x = torch.randn(3, 6, 25, 3)
    perm = torch.randperm(6)
    o, _ = m(x); o2, _ = m(x[:, perm])
    assert torch.allclose(o[:, perm], o2, atol=1e-6)


def test_independent_is_not_equivariant():
    m = make_model("independent", 6); x = torch.randn(3, 6, 25, 3)
    perm = torch.tensor([1, 0, 2, 3, 4, 5])
    o, _ = m(x); o2, _ = m(x[:, perm])
    assert not torch.allclose(o[:, perm], o2, atol=1e-4)


def test_perturbed_copy_differs_but_is_close():
    c = Circuit(); n = perturbed_copy(c, 0.05)
    d = [(a - b).abs().mean().item() for a, b in zip(c.parameters(), n.parameters())]
    assert max(d) > 0 and max(d) < 0.1
    assert all(p is not q for p, q in zip(c.parameters(), n.parameters()))
