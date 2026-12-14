"""Penrose ring circuit: ONE temporal-conv circuit, the same weights for every ring segment, that predicts a segment's quantity trajectory q_s (T,K) from the consensus (median) of the OTHER
segments plus its two ring neighbours. Its residual is a regional-inconsistency score: global weakness (all segments alike) is predictable, one odd segment is not."""
import torch
import torch.nn as nn


class RingCircuit(nn.Module):
    def __init__(self, n_seg=6, k=4, hid=32):
        super().__init__()
        self.n_seg, self.k = n_seg, k
        self.net = nn.Sequential(nn.Conv1d(3 * k, hid, 5, padding=2), nn.GELU(), nn.Conv1d(hid, hid, 5, padding=2), nn.GELU(), nn.Conv1d(hid, k, 1))
        idx = torch.tensor([[j for j in range(n_seg) if j != s] for s in range(n_seg)]); self.register_buffer("others", idx)

    def context(self, q):  # q (B,S,T,K) -> (B,S,T,3K): median of the other segments, left and right neighbour
        med = q[:, self.others].median(dim=2).values  # (B,S,S-1,T,K) -> (B,S,T,K)
        return torch.cat([med, torch.roll(q, 1, 1), torch.roll(q, -1, 1)], -1)

    def forward(self, q):
        B, S, T, K = q.shape; c = self.context(q).permute(0, 1, 3, 2).reshape(B * S, 3 * K, T)
        return self.net(c).reshape(B, S, K, T).permute(0, 1, 3, 2)

    def residual(self, q):  # (B,S): mean over time and K of the squared prediction error
        return ((q - self(q)) ** 2).mean((2, 3))
