"""Boolean circuits and Boolean Noether heads for every source x target (reports/phase3_all_PREREG.md).
Usage: python -m scripts.turing_x_train dev SRC N_HEADS STEPS   (adult VAL only: freezes the heads configuration)
       TPN_ALLOW_TEST=1 python -m scripts.turing_x_train test SRC N_HEADS STEPS   (every target of SRC, run once with the frozen configuration)
Inputs: data/cache/tx_{SRC}_{train|adult_val|TARGET}.npz from scripts.turing_x_extract (source chain; NORMAL training windows only).
CIRCUIT student (per teacher circuit 0-2 of lf_SRC_circ.pt): NAND net N=256, 32-bit thermometer of the standardised 25x4 segment trajectory, 4 ticks/frame, last-frame readout, differentiable switches (3,000 steps): the frozen Phase 3 recipe.
HEAD student (per teacher head 0-2 of lf_SRC_heads_s*): HYBRID (the pre-registered fallback; the pure pixel input reached only 0.58 AUROC on adult validation vs 0.87 for the floating heads): the frozen head's convolution stack gives 64 channels x 2x2 pooled features per
segment and frame, thermometer-coded (8 quantile thresholds per feature, 2,048 bits); a NAND network (N_HEADS units, 6 ticks, readout over the last 4) replaces the linear read-out. Targets: the floating head's q mapped to [0,1] by the empirical CDF on normal training frames.
Scores: circuit = the teacher's scoring head on the student's q; heads = -mean z of the break ||q_t - q_0|| against the student's own normal reference (first 500 training windows). ACDC: scores averaged per diagnostic group, as in the matrix.
Output reports/phase3/all_{mode}_{SRC}.csv."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boolean.nand_net import NandNet, thermometer, thermometer_thresholds  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

DEV = "cuda"; GRID = np.linspace(0, 1, 513); NT = 8
mode, SRC, NH, STEPS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if mode == "test":
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
L = lambda t: dict(np.load(f"data/cache/tx_{SRC}_{t}.npz"))
unit = lambda q, Qk: np.stack([np.interp(q[..., k], Qk[k], GRID) for k in range(q.shape[-1])], -1)
inv = lambda u, Qk: np.stack([np.interp(u[..., k], GRID, Qk[k]) for k in range(u.shape[-1])], -1)
brk = lambda q: np.linalg.norm(q[:, :, 1:] - q[:, :, :1], axis=-1)  # (n,6,25,4) -> (n,6,24)


def distil(net, bits_tr, tgt, steps, seed, B=1024):
    torch.manual_seed(seed); theta = (torch.randn(net.N, 2, device=DEV) * 0.5 + 1.0).requires_grad_(True); opt = torch.optim.Adam([theta], lr=0.05); n = len(bits_tr)
    for s_ in range(steps):
        idx = torch.randint(0, n, (B,), device=DEV); p = torch.sigmoid(theta); lam = 0.05 * max(0.0, (s_ - steps / 2) / (steps / 2)); loss = ((net.forward_soft(bits_tr[idx].float(), p) - tgt[idx]) ** 2).mean() + lam * (p * (1 - p)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.sigmoid(theta.detach()) > 0.5


def run_net(net, sw, bits, chunk=4096):
    return np.concatenate([net.forward_hard(bits[i:i + chunk], sw).cpu().numpy() for i in range(0, len(bits), chunk)])


def score_auc(s, ef, g, acdc=False):
    s = np.asarray(s, float); ok = ~np.isnan(s)
    if acdc:  # per-group mean, as the matrix does
        d = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=g[ok])).groupby("g").mean(); s, ef, g = d.s.values, d.ef.values, d.index.values; ok = np.ones(len(s), bool)
    k = ok & ((ef < 40) | (ef >= 50)); y = ef < 40; rng = np.random.default_rng(0); ug = np.unique(g[k]); bs = []
    for _ in range(300):
        gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((g == q) & k)[0] for q in gg])
        if len(j) and y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], s[j]))
    return float(roc_auc_score(y[k], s[k])), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(k.sum()), int(y[k].sum())


tr = L("train"); targets = ["adult_val"] if mode == "dev" else ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; data = {t: L(t) for t in targets}; rows = []; t0 = time.time(); ck = torch.load(f"runs/lf_{SRC}_circ.pt", weights_only=False)
good = ~np.isnan(tr["F"]).any((1, 2, 3)); tr = {k: v[good] for k, v in tr.items()}
for t in range(3):  # ---------------- circuit student ----------------
    sdict, std, qmu, qsd, w, sign = ck["circuits"][t]; teacher = make_model("shared", 6, f=4).to(DEV); teacher.load_state_dict(sdict); teacher.eval(); lat = lambda F: teacher(torch.from_numpy(std(F)).float().to(DEV))[1].detach().cpu().numpy()
    score = lambda q: -float(sign) * (((q - qmu) / qsd) @ w).mean(1); ztr = std(tr["F"]); qtr = lat(tr["F"]); Qk = np.stack([np.quantile(qtr[..., k].ravel(), GRID) for k in range(4)]); thr = torch.from_numpy(thermometer_thresholds(ztr.reshape(-1, 4), NT)).to(DEV)
    bit = lambda F: thermometer(torch.from_numpy(std(F).reshape(-1, 25, 4)).float().to(DEV), thr)  # (n*6,25,32)
    net = NandNet(n_in=32, n_units=256, k_out=4, units_per_q=16, ticks=4, seed=t, device=DEV); tgt = torch.from_numpy(unit(qtr, Qk).reshape(-1, 4)).float().to(DEV); sw = distil(net, bit(tr["F"]), tgt, 3000, t, 1024); swc = net.init_switches(seed=t)
    for name, d in data.items():
        F = d["F"]; ok = ~np.isnan(F).any((1, 2, 3)); Fz = np.where(ok[:, None, None, None], F, 0).astype(np.float32); b = bit(Fz); n = len(F)
        qs = inv(run_net(net, sw, b).reshape(n, 6, 4), Qk); qc = inv(run_net(net, swc, b).reshape(n, 6, 4), Qk); qt = lat(Fz); sc = lambda q: np.where(ok, score(q), np.nan)
        aT, aS, aC = (score_auc(sc(q), d["ef"], d["group"], name == "acdc") for q in (qt, qs, qc))
        rows.append(dict(source=SRC, target=name, component="circuit", teacher=t, auroc_teacher=round(aT[0], 3), auroc_student=round(aS[0], 3), ci_lo=round(aS[1], 3), ci_hi=round(aS[2], 3), auroc_random_switch=round(aC[0], 3), retention=round(aS[0] / aT[0], 3), n=aS[3], n_abn=aS[4], N=256, steps=3000))
    print(SRC, "circuit teacher", t, [(r["target"], r["auroc_teacher"], r["auroc_student"]) for r in rows if r["teacher"] == t and r["component"] == "circuit"], f"[{time.time()-t0:.0f}s]", flush=True)
# ---------------- hybrid head students ----------------
def hb(C, thr):  # C (n,6,25,64,2,2) -> (n*6*25,1,2048) bool
    f = torch.from_numpy(C.astype(np.float32).reshape(-1, 256)).to(DEV); return (f[:, :, None] > thr).flatten(1)[:, None, :]


hs, ctrls, Qks, thrs = [], [], [], []; ref = slice(0, 500)
for t in range(3):
    q = tr["Q"][:, t].reshape(-1, 4); Qk = np.stack([np.quantile(q[:, k], GRID) for k in range(4)]); Qks.append(Qk); f = tr["C"][:, t].astype(np.float32).reshape(-1, 256); thr = torch.from_numpy(np.stack([np.quantile(f[::5, c], np.arange(1, NT + 1) / (NT + 1)) for c in range(256)]).astype(np.float32)).to(DEV); thrs.append(thr)
    net = NandNet(n_in=256 * NT, n_units=NH, k_out=4, units_per_q=16, ticks=6, seed=t, device=DEV, read_ticks=4); sw = distil(net, hb(tr["C"][:, t], thr), torch.from_numpy(unit(q, Qk)).float().to(DEV), STEPS, t); hs.append((net, sw)); ctrls.append(net.init_switches(seed=t))
pred = lambda C, t: inv(run_net(hs[t][0], hs[t][1], hb(C[:, t], thrs[t])).reshape(len(C), 6, 25, 4), Qks[t])
mu = np.stack([brk(pred(tr["C"][ref], t)).mean(0) for t in range(3)]); sd = np.stack([brk(pred(tr["C"][ref], t)).std(0) + 1e-6 for t in range(3)]); tmu = np.stack([brk(tr["Q"][ref, t]).mean(0) for t in range(3)]); tsd = np.stack([brk(tr["Q"][ref, t]).std(0) + 1e-6 for t in range(3)])
zs = lambda q, m, s: -((brk(q) - m) / s).mean((1, 2))
for name, d in data.items():
    ok = ~np.isnan(d["Q"]).any((1, 2, 3, 4)); C = np.where(ok[:, None, None, None, None, None, None], d["C"], 0); Q = np.nan_to_num(d["Q"]); n = len(C)
    st = [pred(C, t) for t in range(3)]; rc = [inv(run_net(hs[t][0], ctrls[t], hb(C[:, t], thrs[t])).reshape(n, 6, 25, 4), Qks[t]) for t in range(3)]; nanify = lambda s: np.where(ok, s, np.nan)
    for t in range(3):
        aT, aS, aC = (score_auc(nanify(zs(q, m[t], s[t])), d["ef"], d["group"], name == "acdc") for q, m, s in ((Q[:, t], tmu, tsd), (st[t], mu, sd), (rc[t], mu, sd)))
        rows.append(dict(source=SRC, target=name, component="heads", teacher=t, auroc_teacher=round(aT[0], 3), auroc_student=round(aS[0], 3), ci_lo=round(aS[1], 3), ci_hi=round(aS[2], 3), auroc_random_switch=round(aC[0], 3), retention=round(aS[0] / aT[0], 3), n=aS[3], n_abn=aS[4], N=NH, steps=STEPS))
    print(SRC, "heads", name, [(r["teacher"], r["auroc_teacher"], r["auroc_student"]) for r in rows if r["target"] == name and r["component"] == "heads"], f"[{time.time()-t0:.0f}s]", flush=True)
Path("reports/phase3").mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(f"reports/phase3/all_{mode}_{SRC}_N{NH}.csv", index=False); print("done")
