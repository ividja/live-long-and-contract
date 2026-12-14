"""Turing-style Boolean substrate: a recurrent network of NAND units whose connections all pass through switches.
Each unit has two input connections with FIXED random wiring; each connection goes through a switch: closed (pass) = the unit reads the source bit, open (interrupt) = the unit reads 1.
Units update synchronously every clock tick: state <- NAND(a, b). A sequence is processed frame by frame, `ticks` clock ticks per frame, the state carried across frames (recurrent).
Three views of the same network: hard (bool tensors, one switch setting), population (P switch settings in parallel, for evolution strategies), relaxed (switches as probabilities, NAND(a, b) = 1 - a*b on probabilities, differentiable)."""
import numpy as np
import torch


class NandNet:
    def __init__(self, n_in=32, n_units=256, k_out=4, units_per_q=16, ticks=4, seed=0, device="cuda", read_ticks=None):
        g = torch.Generator().manual_seed(seed); self.n_in, self.N, self.K, self.U, self.ticks, self.dev = n_in, n_units, k_out, units_per_q, ticks, device; self.read_ticks = ticks if read_ticks is None else read_ticks
        self.src = torch.randint(0, n_in + n_units, (n_units, 2), generator=g).to(device)  # source index per connection: < n_in -> input bit of the current frame, else a unit of the previous tick
        self.out_units = torch.arange(n_units - k_out * units_per_q, n_units, device=device)
        assert len(self.out_units) == k_out * units_per_q

    def n_switches(self):
        return 2 * self.N

    def init_switches(self, p_pass=0.75, seed=0):
        g = torch.Generator().manual_seed(seed); return (torch.rand(self.N, 2, generator=g) < p_pass).to(self.dev)

    # ---------------- hard (boolean) ----------------
    @torch.no_grad()
    def forward_hard(self, bits, sw):
        """bits (B,T,n_in) bool, sw (N,2) bool (True = pass) -> (B,K) in [0,1]: mean over the readout units and the ticks of the LAST frame."""
        B, T, _ = bits.shape; state = torch.zeros(B, self.N, dtype=torch.bool, device=bits.device); acc = torch.zeros(B, self.K, device=bits.device)
        for t in range(T):
            for k in range(self.ticks):
                pool = torch.cat([bits[:, t], state], 1); a = pool[:, self.src[:, 0]] | ~sw[:, 0]; b = pool[:, self.src[:, 1]] | ~sw[:, 1]  # an open switch reads 1
                state = ~(a & b)
                if t == T - 1 and k >= self.ticks - self.read_ticks:
                    acc += state[:, self.out_units].reshape(B, self.K, self.U).float().mean(2)
        return acc / self.read_ticks

    @torch.no_grad()
    def forward_pop(self, bits, sw):
        """P switch settings at once: bits (B,T,n_in) bool, sw (P,N,2) bool -> (P,B,K)."""
        P = sw.shape[0]; B, T, _ = bits.shape; state = torch.zeros(P, B, self.N, dtype=torch.bool, device=bits.device); acc = torch.zeros(P, B, self.K, device=bits.device); s0, s1 = sw[:, None, :, 0], sw[:, None, :, 1]
        for t in range(T):
            xin = bits[:, t][None].expand(P, -1, -1)
            for k in range(self.ticks):
                pool = torch.cat([xin, state], 2); a = pool[:, :, self.src[:, 0]] | ~s0; b = pool[:, :, self.src[:, 1]] | ~s1; state = ~(a & b)
                if t == T - 1 and k >= self.ticks - self.read_ticks:
                    acc += state[:, :, self.out_units].reshape(P, B, self.K, self.U).float().mean(3)
        return acc / self.read_ticks

    # ---------------- relaxed (differentiable) ----------------
    def forward_soft(self, bits, p):
        """bits (B,T,n_in) float {0,1}, p (N,2) in (0,1) = probability that the switch passes -> (B,K). NAND on probabilities: 1 - a*b; a pass-probability p reads x with prob p and 1 otherwise."""
        B, T, _ = bits.shape; state = torch.zeros(B, self.N, device=bits.device); acc = torch.zeros(B, self.K, device=bits.device)
        for t in range(T):
            for k in range(self.ticks):
                pool = torch.cat([bits[:, t], state], 1); a = p[:, 0] * pool[:, self.src[:, 0]] + (1 - p[:, 0]); b = p[:, 1] * pool[:, self.src[:, 1]] + (1 - p[:, 1]); state = 1 - a * b
                if t == T - 1 and k >= self.ticks - self.read_ticks:
                    acc = acc + state[:, self.out_units].reshape(B, self.K, self.U).mean(2)
        return acc / self.read_ticks


def thermometer(z, thr):
    """z (..., C) standardised values, thr (C, n_thr) ascending -> bool (..., C*n_thr): bit j of channel c = z_c > thr[c, j]."""
    return (z[..., :, None] > thr).flatten(-2)


def thermometer_thresholds(z, n_thr=8):
    """Quantile thresholds per channel from normal training values z (..., C)."""
    z = z.reshape(-1, z.shape[-1]); q = np.linspace(1, n_thr, n_thr) / (n_thr + 1); return np.stack([np.quantile(z[:, c], q) for c in range(z.shape[1])]).astype(np.float32)


def gate_ops(N, ticks, T, n_in):
    """Boolean operations to process one sequence: one NAND per unit per tick + 2 switch evaluations (counted as part of the gate), plus the thermometer comparators."""
    return dict(nand_per_tick=N, nand_per_frame=N * ticks, nand_per_sequence=N * ticks * T, comparators_per_sequence=n_in * T)
