import torch

from src.boolean.nand_net import NandNet, gate_ops, thermometer, thermometer_thresholds


def test_nand_truth_table_and_switch():
    net = NandNet(n_in=2, n_units=4, k_out=1, units_per_q=1, ticks=1, device="cpu"); net.src = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]]); sw = torch.ones(4, 2, dtype=torch.bool)
    for a in (0, 1):
        for b in (0, 1):
            bits = torch.tensor([[[bool(a), bool(b)]]]); out = net.forward_hard(bits, sw)  # the readout unit is the last unit: NAND(a, b)
            assert out.item() == float(not (a and b))
    sw2 = sw.clone(); sw2[3, 1] = False  # the second connection of the readout unit is interrupted: it reads 1, so the unit computes NOT a
    for a in (0, 1):
        bits = torch.tensor([[[bool(a), True]]]); assert net.forward_hard(bits, sw2).item() == float(not a)
    sw3 = sw.clone(); sw3[3] = False; assert net.forward_hard(torch.tensor([[[True, True]]]), sw3).item() == 0.0  # both interrupted: NAND(1, 1) = 0


def test_soft_equals_hard_on_binary_switches():
    torch.manual_seed(0); net = NandNet(n_in=8, n_units=32, k_out=2, units_per_q=4, ticks=3, device="cpu"); bits = torch.rand(5, 6, 8) > 0.5; sw = net.init_switches(seed=1)
    assert torch.allclose(net.forward_hard(bits, sw), net.forward_soft(bits.float(), sw.float()), atol=1e-6)


def test_population_matches_loop():
    torch.manual_seed(1); net = NandNet(n_in=8, n_units=32, k_out=2, units_per_q=4, ticks=2, device="cpu"); bits = torch.rand(4, 5, 8) > 0.5; sws = torch.stack([net.init_switches(seed=s) for s in range(3)])
    pop = net.forward_pop(bits, sws)
    for i in range(3):
        assert torch.allclose(pop[i], net.forward_hard(bits, sws[i]))


def test_thermometer_and_ops():
    z = torch.randn(200, 3).numpy(); thr = thermometer_thresholds(z, 8); assert thr.shape == (3, 8) and (thr[:, 1:] >= thr[:, :-1]).all()
    bits = thermometer(torch.tensor(z[:5]), torch.tensor(thr)); assert bits.shape == (5, 24) and (bits.float().view(5, 3, 8).diff(dim=2) <= 0).all()  # thermometer code: monotone
    assert gate_ops(256, 4, 25, 32)["nand_per_sequence"] == 25600
