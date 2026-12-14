"""Phase 3 (Turing): distil the label-free Penrose circuit into a Boolean NAND network and train its switches. Usage: python -m scripts.turing_train METHOD [N] [SEED] [BUDGET] [TEACHER 0-2]
METHOD none (control: untrained random switches) | hill (Turing-style hill climbing: flip one switch, keep it if the loss does not worsen) | es (evolution strategy over switch probabilities, antithetic Bernoulli sampling) | diff (differentiable relaxation, hardened afterwards).
Teacher: runs/lf_adult_circ.pt circuit TEACHER (0, 1 or 2; each distilled separately, see reports/phase3_PREREG.md amendment; trained on NORMAL hearts only). Student input: the standardised 25x4 segment trajectory, thermometer-coded (8 thresholds per channel -> 32 bits per frame). Target: the teacher's 4 latent quantities mapped to [0,1] by their empirical CDF on normal training
segments. Loss: MSE (readout = mean of 16 output units per quantity over the 4 ticks of the last frame). Student score = teacher's own scoring head applied to the readout mapped back through the inverse CDF.
Development on adult VAL (AUROC EF<40 vs >=50, evaluation only). Output reports/phase3/turing_dev.csv (one row per run) and runs/turing_{METHOD}_N{N}_s{SEED}.pt (hardened switches)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boolean.nand_net import NandNet, gate_ops, thermometer, thermometer_thresholds  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

DEV = "cuda"; GRID = np.linspace(0, 1, 513)


class Setup:
    def __init__(self, teacher=0, val_file="data/cache/turing_feats_val.npz"):
        self.teacher_id = teacher; ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); sdict, self.std, self.qmu, self.qsd, self.w, self.sign = ck["circuits"][teacher]; self.teacher = make_model("shared", 6, f=4).to(DEV); self.teacher.load_state_dict(sdict); self.teacher.eval()
        tr = np.load("data/cache/turing_feats_train.npz"); self.Ftr = tr["F"]; ztr = self.std(self.Ftr); self.qtr = self.latent(ztr)
        self.Qk = np.stack([np.quantile(self.qtr[..., k].ravel(), GRID) for k in range(4)])  # inverse CDF tables (4, grid)
        self.thr = thermometer_thresholds(ztr.reshape(-1, 4), 8); self.bits_tr = self.bits(ztr); self.tgt_tr = self.to_unit(self.qtr).reshape(-1, 4)
        self.val = np.load(val_file); self.ef = self.val["ef"]; self.zval = self.std(self.val["F"]); self.bits_val = self.bits(self.zval); self.qval = self.latent(self.zval)

    @torch.no_grad()
    def latent(self, z):
        return self.teacher(torch.from_numpy(z).float().to(DEV))[1].cpu().numpy()  # (N,S,K)

    def bits(self, z):
        N, S, T, C = z.shape; return thermometer(torch.from_numpy(z.reshape(N * S, T, C)).float(), torch.from_numpy(self.thr)).to(DEV)  # (N*S, T, 32) bool

    def to_unit(self, q):
        return np.stack([np.interp(q[..., k], self.Qk[k], GRID) for k in range(4)], -1)

    def from_unit(self, u):
        return np.stack([np.interp(u[..., k], GRID, self.Qk[k]) for k in range(4)], -1)

    def score(self, q):  # the teacher's scoring head: minus the oriented projection on the principal axis of the z-scored latents, mean over segments
        return -float(self.sign) * (((q - self.qmu) / self.qsd) @ self.w).mean(1)

    def auroc(self, s):
        k = (self.ef < 40) | (self.ef >= 50); return float(roc_auc_score(self.ef[k] < 40, s[k]))


def mse(net, bits, tgt, sw):
    return float(((net.forward_hard(bits, sw) - tgt) ** 2).mean())


def run(method, N, seed, budget, S):
    torch.manual_seed(seed); np.random.seed(seed); net = NandNet(n_in=32, n_units=N, k_out=4, units_per_q=16, ticks=4, seed=seed, device=DEV); nseq = len(S.bits_tr); tgt = torch.from_numpy(S.tgt_tr).float().to(DEV); hist = []; t0 = time.time(); B = 2048
    batch = lambda: torch.randint(0, nseq, (B,), device=DEV)
    if method == "hill":
        sw = net.init_switches(seed=seed); idx = batch(); cur = mse(net, S.bits_tr[idx], tgt[idx], sw); iters = int(budget or 100000)
        for it in range(iters):
            i, j = np.random.randint(N), np.random.randint(2); sw[i, j] = ~sw[i, j]; new = mse(net, S.bits_tr[idx], tgt[idx], sw)
            if new <= cur:
                cur = new
            else:
                sw[i, j] = ~sw[i, j]
            if it % 250 == 249:
                idx = batch(); cur = mse(net, S.bits_tr[idx], tgt[idx], sw); hist.append(cur)
            if it % 10000 == 0:
                print(f"hill {it}/{iters} loss {cur:.4f} [{time.time()-t0:.0f}s]", flush=True)
    elif method == "none":  # CONTROL: the untrained random switch setting through the same readout and scoring
        sw = net.init_switches(seed=seed)
    elif method == "es":
        theta = torch.ones(N, 2, device=DEV); m1 = torch.zeros_like(theta); m2 = torch.zeros_like(theta); gens = int(budget or 1500); P = 128
        for g in range(gens):
            p = torch.sigmoid(theta); u = torch.rand(P // 2, N, 2, device=DEV); x = torch.cat([u < p, u > 1 - p], 0); idx = batch()
            L = ((net.forward_pop(S.bits_tr[idx], x) - tgt[idx][None]) ** 2).mean((1, 2)); f = -(L - L.mean()) / (L.std() + 1e-8); grad = (f[:, None, None] * (x.float() - p)).mean(0)
            m1 = 0.9 * m1 + 0.1 * grad; m2 = 0.999 * m2 + 0.001 * grad ** 2; theta = theta + 0.1 * (m1 / (1 - 0.9 ** (g + 1))) / ((m2 / (1 - 0.999 ** (g + 1))).sqrt() + 1e-8); hist.append(float(L.mean()))
            if g % 100 == 0:
                print(f"es {g}/{gens} mean loss {L.mean():.4f} min {L.min():.4f} [{time.time()-t0:.0f}s]", flush=True)
        sw = torch.sigmoid(theta) > 0.5
    else:
        theta = (torch.randn(N, 2, device=DEV) * 0.5 + 1.0).requires_grad_(True); opt = torch.optim.Adam([theta], lr=0.05); steps = int(budget or 3000)
        for s_ in range(steps):
            idx = torch.randint(0, nseq, (1024,), device=DEV); p = torch.sigmoid(theta); out = net.forward_soft(S.bits_tr[idx].float(), p); lam = 0.05 * max(0.0, (s_ - steps / 2) / (steps / 2)); loss = ((out - tgt[idx]) ** 2).mean() + lam * (p * (1 - p)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss))
            if s_ % 250 == 0:
                print(f"diff {s_}/{steps} loss {loss.item():.4f} [{time.time()-t0:.0f}s]", flush=True)
        sw = torch.sigmoid(theta.detach()) > 0.5
    idx = torch.randperm(nseq, device=DEV)[:4096]; train_mse = mse(net, S.bits_tr[idx], tgt[idx], sw); chance = float(((tgt[idx] - tgt[idx].mean(0)) ** 2).mean())
    u_val = np.concatenate([net.forward_hard(S.bits_val[i:i + 4096], sw).cpu().numpy() for i in range(0, len(S.bits_val), 4096)]).reshape(len(S.ef), 6, 4); q_hat = S.from_unit(u_val); s_stu = S.score(q_hat); s_tea = S.score(S.qval)
    a_s, a_t = S.auroc(s_stu), S.auroc(s_tea); r2 = [float(np.corrcoef(q_hat[..., k].ravel(), S.qval[..., k].ravel())[0, 1] ** 2) for k in range(4)]
    row = dict(method=method, teacher=S.teacher_id, N=N, seed=seed, switches=int(net.n_switches()), seconds=int(time.time() - t0), train_mse=round(train_mse, 4), train_mse_if_constant=round(chance, 4), latent_r2_mean=round(float(np.mean(r2)), 3), val_auroc_student=round(a_s, 3), val_auroc_teacher=round(a_t, 3),
               retention=round(a_s / a_t, 3), retention_above_chance=round((a_s - 0.5) / (a_t - 0.5), 3), G3_pass=bool(a_s / a_t >= 0.8))
    print(row, flush=True); Path("reports/phase3").mkdir(exist_ok=True); pd.DataFrame([row]).to_csv("reports/phase3/turing_dev.csv", mode="a", header=not os.path.exists("reports/phase3/turing_dev.csv"), index=False)
    torch.save(dict(sw=sw.cpu(), src=net.src.cpu(), hist=hist, row=row), f"runs/turing_{method}_N{N}_t{S.teacher_id}_s{seed}.pt")


if __name__ == "__main__":
    a = sys.argv[1:]; S = Setup(int(a[4]) if len(a) > 4 else 0); run(a[0], int(a[1]) if len(a) > 1 else 256, int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 0, S)
