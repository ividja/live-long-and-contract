"""Boolean Noether heads (reports/phase3_heads_PREREG.md). Usage: python -m scripts.turing_heads_train dev N STEPS | test N STEPS   (test needs TPN_ALLOW_TEST=1; run once, frozen N/steps)
Student per teacher head t in 0..2: a NAND network with switches, applied independently to every (segment, frame): input = thermometer code (8 quantile thresholds, non-zero pooled values) of the 14x14 pooled masked frame (1,568 bits), 6 ticks, readout = 4 q x 16 units over the last 4 ticks.
Target = the floating head's q mapped to [0,1] by the empirical CDF on normal training frames. Switches by differentiable relaxation, hardened. Score = -mean z of the break ||q_t - q_0|| vs the student's own normal reference (first 500 train windows), averaged over the 3 heads.
Controls: random switches; floating ridge regression from the same pooled pixels. Output reports/phase3/heads_{dev,test}.csv (one row per teacher x target)."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boolean.nand_net import NandNet  # noqa: E402

DEV = "cuda"; GRID = np.linspace(0, 1, 513); NT = 8
mode, N, STEPS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
L = lambda s: np.load(f"data/cache/turing_heads_{s}.npz")
tr = L("train"); Xtr = tr["X"].astype(np.float32); Qtr = tr["Q"]  # (n,6,25,14,14), (n,3,6,25,4)
nz = Xtr[Xtr > 0]; thr = torch.from_numpy(np.quantile(nz, np.arange(1, NT + 1) / (NT + 1)).astype(np.float32)).to(DEV)


def bits(X):  # (n,6,25,14,14) -> (n*6*25, 1, 1568) bool
    t = torch.from_numpy(X.astype(np.float32).reshape(-1, 196)).to(DEV); return (t[:, :, None] > thr).flatten(1)[:, None, :]


def cdf_tables(q):  # q (M,4) -> inverse-CDF tables (4,grid)
    return np.stack([np.quantile(q[:, k], GRID) for k in range(4)])


def to_unit(q, Qk): return np.stack([np.interp(q[..., k], Qk[k], GRID) for k in range(4)], -1)
def from_unit(u, Qk): return np.stack([np.interp(u[..., k], GRID, Qk[k]) for k in range(4)], -1)


def brk(q):  # q (n,6,25,4) -> (n,6,24)
    return np.linalg.norm(q[:, :, 1:] - q[:, :, :1], axis=-1)


def auroc(s, ef, g):
    k = ((ef < 40) | (ef >= 50)) & ~np.isnan(s); return float(roc_auc_score(ef[k] < 40, s[k]))


def ci(s, ef, g, n=500):
    rng = np.random.default_rng(0); k = ((ef < 40) | (ef >= 50)) & ~np.isnan(s); y = ef < 40; ug = np.unique(g[k]); bs = []
    for _ in range(n):
        gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((g == q) & k)[0] for q in gg])
        if y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], s[j]))
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def predict(net, sw, X):
    b = bits(X); u = np.concatenate([net.forward_hard(b[i:i + 8192], sw).cpu().numpy() for i in range(0, len(b), 8192)]); return u.reshape(len(X), 6, 25, 4)


def zscore_score(qs, mu, sd):  # qs list over 3 heads of (n,6,25,4); mu/sd (3,6,24)
    return np.mean([-((brk(q) - mu[t]) / sd[t]).mean((1, 2)) for t, q in enumerate(qs)], 0)


t0 = time.time(); nets, sws, Qks, ridge = [], [], [], []; ref = slice(0, 500); stu_tr = []
for t in range(3):
    q = Qtr[:, t].reshape(-1, 4); Qk = cdf_tables(q); Qks.append(Qk); tgt = torch.from_numpy(to_unit(q, Qk)).float().to(DEV); B_all = bits(Xtr); n = len(B_all)
    net = NandNet(n_in=NT * 196, n_units=N, k_out=4, units_per_q=16, ticks=6, seed=t, device=DEV, read_ticks=4); torch.manual_seed(t)
    theta = (torch.randn(N, 2, device=DEV) * 0.5 + 1.0).requires_grad_(True); opt = torch.optim.Adam([theta], lr=0.05)
    for s_ in range(STEPS):
        idx = torch.randint(0, n, (1024,), device=DEV); p = torch.sigmoid(theta); out = net.forward_soft(B_all[idx].float(), p); lam = 0.05 * max(0.0, (s_ - STEPS / 2) / (STEPS / 2)); loss = ((out - tgt[idx]) ** 2).mean() + lam * (p * (1 - p)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s_ % 250 == 0:
            print(f"head {t} step {s_}/{STEPS} loss {loss.item():.4f} [{time.time()-t0:.0f}s]", flush=True)
    sw = torch.sigmoid(theta.detach()) > 0.5; nets.append(net); sws.append(sw); del B_all
    r = Ridge(alpha=10.0).fit(Xtr.reshape(-1, 196)[::4], tgt.cpu().numpy()[::4]); ridge.append(r)
# student reference on the first 500 normal train windows
ref_q = [predict(nets[t], sws[t], Xtr[ref]) for t in range(3)]; ref_q = [from_unit(u, Qks[t]) for t, u in enumerate(ref_q)]; mu = np.stack([brk(q).mean(0) for q in ref_q]); sd = np.stack([brk(q).std(0) + 1e-6 for q in ref_q])
tmu = np.stack([brk(Qtr[ref, t]).mean(0) for t in range(3)]); tsd = np.stack([brk(Qtr[ref, t]).std(0) + 1e-6 for t in range(3)])
rmu = None
targets = {"dev": [("adult VAL", "val")], "test": [("adult TEST", "test"), ("ped A4C TEST", "ped_a4c"), ("CAMUS TEST", "camus")]}[mode]
if mode == "test":
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
rows = []; ctrl = [NandNet(n_in=NT * 196, n_units=N, k_out=4, units_per_q=16, ticks=6, seed=t, device=DEV, read_ticks=4) for t in range(3)]
for name, f in targets:
    d = L(f); X, Qt, ef, g = d["X"].astype(np.float32), d["Q"], d["ef"], d["group"]; st = [from_unit(predict(nets[t], sws[t], X), Qks[t]) for t in range(3)]
    rd = [from_unit(np.clip(ridge[t].predict(X.reshape(-1, 196)), 0, 1).reshape(len(X), 6, 25, 4), Qks[t]) for t in range(3)]
    rc = [from_unit(predict(ctrl[t], ctrl[t].init_switches(seed=t), X), Qks[t]) for t in range(3)]
    s_tea = zscore_score([Qt[:, t] for t in range(3)], tmu, tsd); s_stu = zscore_score(st, mu, sd); s_rd = zscore_score(rd, mu, sd); s_rc = zscore_score(rc, mu, sd)  # ridge/random-switch use the student reference (approx.)
    for t in range(3):
        sT = zscore_score([Qt[:, t]] * 3, np.repeat(tmu[t:t + 1], 3, 0), np.repeat(tsd[t:t + 1], 3, 0)); sS = zscore_score([st[t]] * 3, np.repeat(mu[t:t + 1], 3, 0), np.repeat(sd[t:t + 1], 3, 0)); lo, hi = ci(sS, ef, g)
        r2 = float(np.mean([np.corrcoef(st[t][..., k].ravel(), Qt[:, t][..., k].ravel())[0, 1] ** 2 for k in range(4)]))
        rows.append(dict(target=name, teacher=t, N=N, steps=STEPS, n=int(((ef < 40) | (ef >= 50)).sum()), n_abn=int((ef < 40).sum()), auroc_teacher=round(auroc(sT, ef, g), 3), auroc_student=round(auroc(sS, ef, g), 3), student_ci_lo=round(lo, 3), student_ci_hi=round(hi, 3), q_r2=round(r2, 3)))
    a_t, a_s, a_r, a_c = auroc(s_tea, ef, g), auroc(s_stu, ef, g), auroc(s_rd, ef, g), auroc(s_rc, ef, g); lo, hi = ci(s_stu, ef, g)
    rows.append(dict(target=name, teacher="ensemble", N=N, steps=STEPS, n=int(((ef < 40) | (ef >= 50)).sum()), n_abn=int((ef < 40).sum()), auroc_teacher=round(a_t, 3), auroc_student=round(a_s, 3), student_ci_lo=round(lo, 3), student_ci_hi=round(hi, 3), auroc_ridge=round(a_r, 3), auroc_random_switch_control=round(a_c, 3), retention=round(a_s / a_t, 3), retention_above_chance=round((a_s - .5) / (a_t - .5), 3), G3b_pass=bool(a_s / a_t >= .8), switches=int(nets[0].n_switches()) * 3))
    print(rows[-1], flush=True)
Path("reports/phase3").mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(f"reports/phase3/heads_{mode}_N{N}.csv", index=False); print("done", int(time.time() - t0), "s")
