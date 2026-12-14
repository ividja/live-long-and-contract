"""PURE Boolean Noether heads (reports/phase3_pure_PREREG.md): a convolutional NAND network (src/boolean/bool_conv.py) distilled from the floating label-free heads. Usage: python -m scripts.turing_h_train dev SRC REFINE S1 S2 [CHANS] [NREAD]
Input per (segment, frame): the 56 x 56 pooled masked frame, thermometer-coded with 4 quantile thresholds (4 bits per pixel). 3 conv NAND layers (stride 2, CHANS channels each, shared wiring + switches), popcount per channel, 8-level thermometer, NAND read-out (NREAD units, 6 ticks).
Phase 1 (S1 steps): all switches trained jointly (relaxed). Phase 2 (S2 steps): conv switches hardened, thresholds recomputed on the hard features, read-out switches retrained on them. Loss = 'full' of phase 3d (q + change of q + window score + ranking), one student per teacher head.
Output reports/phase3/hpure_{mode}_{SRC}_{variant}.csv"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boolean.bool_conv import BoolConvHead  # noqa: E402

DEV = "cuda"; GRID = np.linspace(0, 1, 513); NTP = 4
mode, SRC, R, S1, S2 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); CH = int(sys.argv[6]) if len(sys.argv) > 6 else 128; NR = int(sys.argv[7]) if len(sys.argv) > 7 else 1024; PAIR = os.environ.get("PAIR") == "1"; VAR = f"r{R}_c{CH}_n{NR}_s{S1}_{S2}" + ("_pair" if PAIR else "")
if mode == "test":
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
L = lambda t: dict(np.load(f"data/cache/th_{SRC}_{t}_r{R}.npz"))
unit = lambda q, Qk: np.stack([np.interp(q[..., k], Qk[k], GRID) for k in range(4)], -1)
inv = lambda u, Qk: np.stack([np.interp(u[..., k], GRID, Qk[k]) for k in range(4)], -1)
brk = lambda q: np.linalg.norm(q[:, :, 1:] - q[:, :, :1], axis=-1)
brk_s = lambda qh: np.linalg.norm(qh, axis=-1) if PAIR else brk(qh)
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)


def tinterp(u, Qk):
    x = u.clamp(0, 1) * 512; i0 = x.floor().long().clamp(0, 511); f = x - i0; return torch.stack([Qk[k][i0[..., k]] * (1 - f[..., k]) + Qk[k][i0[..., k] + 1] * f[..., k] for k in range(4)], -1)


def rank_loss(sh, st):
    dt = st[:, None] - st[None]; dh = sh[:, None] - sh[None]; m = dt.abs() > 0.3
    return Fn.softplus(-torch.sign(dt) * dh)[m].mean() if m.any() else sh.sum() * 0


def auroc(s, ef, g=None):
    k = ((ef < 40) | (ef >= 50)) & ~np.isnan(s); return float(roc_auc_score(ef[k] < 40, s[k]))


tr = L("train"); n = len(tr["X56"]); Xtr = torch.from_numpy(tr["X56"]).to(DEV); va = L("adult_val") if mode == "dev" else None
nz = Xtr[:100][Xtr[:100] > 0].float(); thr_pix = torch.quantile(nz[::max(1, len(nz) // 2_000_000)], torch.arange(1, NTP + 1, device=DEV) / (NTP + 1))
bits1 = lambda X: (X.float()[..., None, :, :] > thr_pix[:, None, None]).reshape(-1, NTP, 56, 56)  # (..., 56, 56) -> (N, 4, 56, 56) bool


def bits(X):  # X (b,6,25,56,56); PAIR: frame t (1..24) and the ED frame stacked on channels -> (b*6*24, 8, 56, 56)
    if not PAIR:
        return bits1(X)
    xt = bits1(X[:, :, 1:]); x0 = bits1(X[:, :, 0:1].expand(-1, -1, 24, -1, -1)); return torch.cat([xt, x0], 1)


NF = 24 if PAIR else 25; CIN = 2 * NTP if PAIR else NTP
t0 = time.time(); rows = []; students = []
for t in range(3):
    q = tr["Q"][:, t]; qd = (q[:, :, 1:] - q[:, :, :1]) if PAIR else q; Qk = np.stack([np.quantile(qd.reshape(-1, 4)[:, k], GRID) for k in range(4)]); Qk_t = T(Qk); Utr = T(unit(qd, Qk)); Qtr = T(qd); bt0 = brk(q[:500]); tmu = T(bt0.mean(0)); tsd = T(bt0.std(0) + 1e-6)
    zsc = (lambda qq: -((qq.norm(dim=-1) - tmu) / tsd).mean((1, 2))) if PAIR else (lambda qq: -(((qq[:, :, 1:] - qq[:, :, :1]).norm(dim=-1) - tmu) / tsd).mean((1, 2)))
    def hloss(out, u, qt):
        uh = out.reshape(-1, 6, NF, 4); L_ = ((uh - u) ** 2).mean() + (0 if PAIR else 2 * (((uh[:, :, 1:] - uh[:, :, :1]) - (u[:, :, 1:] - u[:, :, :1])) ** 2).mean()); sh, st = zsc(tinterp(uh, Qk_t)), zsc(qt); return L_ + ((sh - st) ** 2).mean() + 0.1 * rank_loss(sh, st)
    head = BoolConvHead(c_in=CIN, chans=(CH, CH, CH), n_read=NR, seed=t, device=DEV); th, thr_ = head.init_params(); opt = torch.optim.Adam(th + [thr_], lr=0.05); torch.manual_seed(t)
    for s_ in range(S1):  # phase 1: joint relaxed training
        p = [torch.sigmoid(a) for a in th]; pr = torch.sigmoid(thr_)
        if s_ % 250 == 0:
            with torch.no_grad():
                i = torch.randint(0, n, (8,), device=DEV); head.set_thresholds(bits(Xtr[i]).float(), p=p, n=1200)
        i = torch.randint(0, n, (4,), device=DEV); xb = bits(Xtr[i]).float(); lam = 0.05 * max(0.0, (s_ - S1 / 2) / (S1 / 2)); out = head.forward_soft(xb, p, pr, tau=0.03)
        loss = hloss(out, Utr[i], Qtr[i]) + lam * sum((a * (1 - a)).mean() for a in p + [pr]); opt.zero_grad(); loss.backward(); opt.step()
        if s_ % 250 == 0:
            print(f"head {t} phase1 {s_}/{S1} loss {float(loss):.4f} [{time.time()-t0:.0f}s]", flush=True)
    sw = [(torch.sigmoid(a.detach()) > 0.5) for a in th]
    with torch.no_grad():  # phase 2: hard conv features for the whole training set, new thresholds, read-out retrained on them
        M = torch.cat([head.conv_hard(bits(Xtr[i:i + 4]), sw) for i in range(0, n, 4)]); head.thr = torch.quantile(M[::7], torch.arange(1, head.n_thr + 1, device=DEV) / (head.n_thr + 1), dim=0).T.contiguous(); B2 = head.therm_hard(M)[:, None, :]  # (n*150, 1, C*8)
    thr2 = (torch.randn(NR, 2, device=DEV) * 0.5 + 1.0).requires_grad_(True); opt2 = torch.optim.Adam([thr2], lr=0.05)
    for s_ in range(S2):
        i = torch.randint(0, n, (12,), device=DEV); idx = (i[:, None] * (6 * NF) + torch.arange(6 * NF, device=DEV)).reshape(-1); pr = torch.sigmoid(thr2); lam = 0.05 * max(0.0, (s_ - S2 / 2) / (S2 / 2)); out = head.read.forward_soft(B2[idx].float(), pr)
        loss = hloss(out, Utr[i], Qtr[i]) + lam * (pr * (1 - pr)).mean(); opt2.zero_grad(); loss.backward(); opt2.step()
    swr = torch.sigmoid(thr2.detach()) > 0.5; students.append((head, sw, swr, Qk, Qk_t, tmu, tsd))
    print(f"head {t} done [{time.time()-t0:.0f}s]", flush=True)
# ---- evaluation ----
def predict(st, X):
    head, sw, swr, Qk, *_ = st; out = []
    for i in range(0, len(X), 4):
        out.append(head.forward_hard(bits(X[i:i + 4]), sw, swr).cpu().numpy())
    return inv(np.concatenate(out).reshape(len(X), 6, NF, 4), Qk)


def evaluate(d, name):
    ok = ~np.isnan(d["Q"]).any((1, 2, 3, 4)); X = torch.from_numpy(d["X56"]).to(DEV); ef = d["ef"]; zs = lambda qq, m, s: np.where(ok, -((brk(np.nan_to_num(qq)) - m) / s).mean((1, 2)), np.nan); zs_s = lambda qq, m, s: np.where(ok, -((brk_s(qq) - m) / s).mean((1, 2)), np.nan); S_, T_ = [], []; ref = tr["Q"][:, :, :, :, :]
    for t, st in enumerate(students):
        qh = predict(st, X); pr_ = brk_s(predict(st, Xtr[:300])); mu_s = pr_.mean(0); sd_s = pr_.std(0) + 1e-6; q_t = tr["Q"][:300, t]; sS = zs_s(qh, mu_s, sd_s); sT = zs(d["Q"][:, t], brk(q_t).mean(0), brk(q_t).std(0) + 1e-6); S_.append(sS); T_.append(sT)
        rows.append(dict(target=name, teacher=t, auroc_teacher=round(auroc(sT, ef), 3), auroc_student=round(auroc(sS, ef), 3), variant=VAR)); print(rows[-1], flush=True)
    rows.append(dict(target=name, teacher="ensemble", auroc_teacher=round(auroc(np.mean(T_, 0), ef), 3), auroc_student=round(auroc(np.mean(S_, 0), ef), 3), variant=VAR, switches=int(sum(s[0].n_switches() for s in students)))); print(rows[-1], flush=True)


if mode == "dev":
    evaluate(va, "adult VAL")
pd.DataFrame(rows).to_csv(f"reports/phase3/hpure_{mode}_{SRC}_{VAR}.csv", index=False); print("done", int(time.time() - t0), "s")
