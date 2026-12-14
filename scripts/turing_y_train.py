"""Closing the Boolean/floating gap (reports/phase3_better_PREREG.md). Usage: python -m scripts.turing_y_train dev|test SRC N_HEADS STEPS LOSS(q|full) REFINE_ITERS SEEDS
Same inputs (data/cache/tx_*.npz), circuit student (N=256, 32-bit thermometer, 4 ticks) and hybrid-heads student (N_HEADS units, 2,048 bits, 6 ticks) as scripts.turing_x_train; LOSS=full adds the change-of-q (heads), window-score and pairwise-ranking losses;
REFINE_ITERS>0 refines the hardened switches by a (1+1) evolution strategy; SEEDS = switch settings per teacher. Per window scores are ensembled per component (z-mean over students), fused = z(heads) + z(circuits); the floating teachers are combined the same way.
Output reports/phase3/y_{mode}_{SRC}_{variant}.csv and data/cache/y_scores_{mode}_{SRC}_{variant}.npz."""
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
from src.boolean.nand_net import NandNet, thermometer, thermometer_thresholds  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

DEV = "cuda"; GRID = np.linspace(0, 1, 513); NT = 8
mode, SRC, NH, STEPS, LOSS, REF, SEEDS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]); FULL = LOSS == "full"; HEADSONLY = os.environ.get("HEADSONLY") == "1"; NTEACH = int(os.environ.get("NTEACH", "3")); VAR = f"N{NH}_{LOSS}_r{REF}_s{SEEDS}" + (f"_ref{os.environ.get('TH_REFINE')}" if os.environ.get("TH_REFINE") else "") + ("_c" + os.environ.get("CIRC", "").lstrip("_") if os.environ.get("CIRC") else "")
if mode == "test":
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
TH = os.environ.get("TH_REFINE")  # e.g. 20: use the cheaper-refinement extraction data/cache/th_{SRC}_{t}_r20.npz instead of the 100-step tx_ files
L = lambda t: dict(np.load(f"data/cache/th_{SRC}_{t}_r{TH}.npz" if TH else f"data/cache/tx_{SRC}_{t}.npz"))
unit = lambda q, Qk: np.stack([np.interp(q[..., k], Qk[k], GRID) for k in range(q.shape[-1])], -1)
inv = lambda u, Qk: np.stack([np.interp(u[..., k], GRID, Qk[k]) for k in range(u.shape[-1])], -1)
brk = lambda q: np.linalg.norm(q[:, :, 1:] - q[:, :, :1], axis=-1)
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)
z = lambda a: (a - np.nanmean(a)) / np.nanstd(a)


def tinterp(u, Qk):  # differentiable inverse CDF: u (...,4) in [0,1], Qk (4,513) tensor
    x = u.clamp(0, 1) * 512; i0 = x.floor().long().clamp(0, 511); f = x - i0; return torch.stack([Qk[k][i0[..., k]] * (1 - f[..., k]) + Qk[k][i0[..., k] + 1] * f[..., k] for k in range(4)], -1)


def rank_loss(sh, st):
    dt = st[:, None] - st[None]; dh = sh[:, None] - sh[None]; m = dt.abs() > 0.3
    return Fn.softplus(-torch.sign(dt) * dh)[m].mean() if m.any() else sh.sum() * 0


def score_ci(s, ef, g, acdc=False):
    s = np.asarray(s, float); ok = ~np.isnan(s)
    if acdc:
        d = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=g[ok])).groupby("g").mean(); s, ef, g = d.s.values, d.ef.values, d.index.values; ok = np.ones(len(s), bool)
    k = ok & ((ef < 40) | (ef >= 50)); y = ef < 40; rng = np.random.default_rng(0); ug = np.unique(g[k]); bs = []
    for _ in range(300):
        gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((g == q) & k)[0] for q in gg])
        if len(j) and y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], s[j]))
    return float(roc_auc_score(y[k], s[k])), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(k.sum()), int(y[k].sum())


def run_net(net, sw, bits, chunk=4096):
    return np.concatenate([net.forward_hard(bits[i:i + chunk], sw).cpu().numpy() for i in range(0, len(bits), chunk)])


def distil(net, draw, loss_fn, steps, seed):  # draw(): (bits, aux) for a random batch of windows; loss_fn(out, aux)
    torch.manual_seed(seed); theta = (torch.randn(net.N, 2, device=DEV) * 0.5 + 1.0).requires_grad_(True); opt = torch.optim.Adam([theta], lr=0.05)
    for s_ in range(steps):
        b, aux = draw(); p = torch.sigmoid(theta); lam = 0.05 * max(0.0, (s_ - steps / 2) / (steps / 2)); loss = loss_fn(net.forward_soft(b.float(), p), aux) + lam * (p * (1 - p)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return torch.sigmoid(theta.detach()) > 0.5


def refine(net, sw, draw, loss_fn, iters, k_frac=0.002):
    if iters == 0:
        return sw
    sw = sw.clone(); k = max(1, int(k_frac * sw.numel())); cur = None
    def lossof(b, aux):
        return float(loss_fn(torch.cat([net.forward_hard(b[i:i + 4096], sw_) for i in range(0, len(b), 4096)]) if False else hard(b, sw_), aux))
    def hard(b, s_):
        return torch.cat([net.forward_hard(b[i:i + 4096], s_) for i in range(0, len(b), 4096)])
    for it in range(iters):
        if it % 50 == 0:
            b, aux = draw(); cur = float(loss_fn(hard(b, sw), aux))
        s2 = sw.clone(); flat = s2.view(-1); j = torch.randint(0, flat.numel(), (k,), device=sw.device); flat[j] = ~flat[j]; new = float(loss_fn(hard(b, s2), aux))
        if new <= cur:
            sw, cur = s2, new
    return sw


tr = L("train"); targets = ["adult_val"] if mode == "dev" else ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; data = {t: L(t) for t in targets}; ck = None if HEADSONLY else torch.load(f"runs/lf_{SRC}_circ{os.environ.get('CIRC', '')}.pt", weights_only=False); t0 = time.time()
good = ~np.isnan(tr["F"]).any((1, 2, 3)); tr = {k: v[good] for k, v in tr.items()}; n = len(tr["F"]); S = {t: {} for t in targets}  # S[target][(comp, kind, t, seed)] = per-window score
# ---------------- circuits ----------------
for t in range(0 if HEADSONLY else 3):
    sdict, std, qmu, qsd, w, sign = ck["circuits"][t]; teacher = make_model("shared", 6, f=4).to(DEV); teacher.load_state_dict(sdict); teacher.eval(); lat = lambda F: teacher(torch.from_numpy(std(F)).float().to(DEV))[1].detach().cpu().numpy()
    qmu_t, qsd_t, w_t = T(qmu), T(qsd), T(w); score_t = lambda q: -float(sign) * (((q - qmu_t) / qsd_t) @ w_t).mean(1); score_np = lambda q: -float(sign) * (((q - qmu) / qsd) @ w).mean(1)
    ztr = std(tr["F"]); qtr = lat(tr["F"]); Qk = np.stack([np.quantile(qtr[..., k].ravel(), GRID) for k in range(4)]); Qk_t = T(Qk); thr = torch.from_numpy(thermometer_thresholds(ztr.reshape(-1, 4), NT)).to(DEV)
    bit = lambda F: thermometer(torch.from_numpy(std(F).reshape(-1, 25, 4)).float().to(DEV), thr); Btr = bit(tr["F"]); Utr = T(unit(qtr, Qk)); STtr = score_t(T(qtr)); sv = float(STtr.var()) + 1e-6
    def draw(nw=128):
        i = torch.randint(0, n, (nw,), device=DEV); seq = (i[:, None] * 6 + torch.arange(6, device=DEV)).reshape(-1); return Btr[seq], (Utr[i], STtr[i])
    def closs(out, aux):
        u, st = aux; uh = out.reshape(-1, 6, 4); L_ = ((uh - u) ** 2).mean()
        if FULL:
            sh = score_t(tinterp(uh, Qk_t)); L_ = L_ + ((sh - st) ** 2).mean() / sv + 0.1 * rank_loss(sh / sv ** .5, st / sv ** .5)
        return L_
    nets = []
    for s in range(SEEDS):
        net = NandNet(n_in=32, n_units=256, k_out=4, units_per_q=16, ticks=4, seed=t + 10 * s, device=DEV); sw = distil(net, draw, closs, 3000, t + 10 * s); sw = refine(net, sw, draw, closs, REF); nets.append((net, sw, net.init_switches(seed=t + 10 * s)))
    for name, d in data.items():
        F = d["F"]; ok = ~np.isnan(F).any((1, 2, 3)); Fz = np.where(ok[:, None, None, None], F, 0).astype(np.float32); b = bit(Fz); m = len(F); nan = lambda s_: np.where(ok, s_, np.nan)
        S[name][("circuit", "teacher", t, 0)] = nan(score_np(lat(Fz)))
        for s, (net, sw, swc) in enumerate(nets):
            S[name][("circuit", "student", t, s)] = nan(score_np(inv(run_net(net, sw, b).reshape(m, 6, 4), Qk))); S[name][("circuit", "random", t, s)] = nan(score_np(inv(run_net(net, swc, b).reshape(m, 6, 4), Qk)))
    print(SRC, "circuit", t, f"[{time.time()-t0:.0f}s]", flush=True)
HEADSAVE = []  # trained hybrid-head students (switches, thresholds, tables, references) to apply them to new windows later (e.g. HMC-QU)
# ---------------- hybrid heads ----------------
ref = slice(0, 500); hb = lambda C: (T(C.reshape(-1, 256))[:, :, None] > thr_).flatten(1)[:, None, :]
for t in range(NTEACH):
    q = tr["Q"][:, t]; Qk = np.stack([np.quantile(q.reshape(-1, 4)[:, k], GRID) for k in range(4)]); Qk_t = T(Qk); f = tr["C"][:, t].astype(np.float32).reshape(-1, 256); thr_ = torch.from_numpy(np.stack([np.quantile(f[::5, c], np.arange(1, NT + 1) / (NT + 1)) for c in range(256)]).astype(np.float32)).to(DEV)
    Btr = torch.cat([hb(tr["C"][i:i + 100, t]) for i in range(0, n, 100)]).reshape(n, 150, 1, 256 * NT); Utr = T(unit(q, Qk)); Qtr = T(q); tmu = T(brk(q[ref]).mean(0)); tsd = T(brk(q[ref]).std(0) + 1e-6)
    zsc = lambda qq: -(((qq[:, :, 1:] - qq[:, :, :1]).norm(dim=-1) - tmu) / tsd).mean((1, 2))
    def draw(nw=12):
        i = torch.randint(0, n, (nw,), device=DEV); return Btr[i].reshape(-1, 1, 256 * NT), (Utr[i], Qtr[i])
    def hloss(out, aux):
        u, qt = aux; uh = out.reshape(-1, 6, 25, 4); L_ = ((uh - u) ** 2).mean()
        if FULL:
            L_ = L_ + 2 * (((uh[:, :, 1:] - uh[:, :, :1]) - (u[:, :, 1:] - u[:, :, :1])) ** 2).mean(); sh, st = zsc(tinterp(uh, Qk_t)), zsc(qt); L_ = L_ + ((sh - st) ** 2).mean() + 0.1 * rank_loss(sh, st)
        return L_
    nets = []
    for s in range(SEEDS):
        net = NandNet(n_in=256 * NT, n_units=NH, k_out=4, units_per_q=16, ticks=6, seed=t + 10 * s, device=DEV, read_ticks=4); sw = distil(net, draw, hloss, STEPS, t + 10 * s); sw = refine(net, sw, draw, hloss, REF); nets.append((net, sw, net.init_switches(seed=t + 10 * s)))
    pred = lambda net, sw, C: inv(run_net(net, sw, hb(C)).reshape(len(C), 6, 25, 4), Qk)
    for s, (net, sw, swc) in enumerate(nets):
        mu_s, sd_s = (lambda b_: (b_.mean(0), b_.std(0) + 1e-6))(brk(pred(net, sw, tr["C"][ref, t]))); HEADSAVE.append(dict(t=t, s=s, sw=sw.cpu(), thr=thr_.cpu(), Qk=Qk, mu=mu_s, sd=sd_s, N=NH, seed=t + 10 * s)); mu_r, sd_r = (lambda b_: (b_.mean(0), b_.std(0) + 1e-6))(brk(pred(net, swc, tr["C"][ref, t])))
        zs = lambda qq, m_, s_: -((brk(qq) - m_) / s_).mean((1, 2))
        for name, d in data.items():
            ok = ~np.isnan(d["Q"]).any((1, 2, 3, 4)); C = np.where(ok[:, None, None, None, None, None, None], d["C"], 0); nan = lambda s_: np.where(ok, s_, np.nan)
            if s == 0:
                S[name][("heads", "teacher", t, 0)] = nan(zs(np.nan_to_num(d["Q"][:, t]), brk(q[ref]).mean(0), brk(q[ref]).std(0) + 1e-6))
            S[name][("heads", "student", t, s)] = nan(zs(pred(net, sw, C[:, t]), mu_s, sd_s)); S[name][("heads", "random", t, s)] = nan(zs(pred(net, swc, C[:, t]), mu_r, sd_r))
    print(SRC, "heads", t, f"[{time.time()-t0:.0f}s]", flush=True)
# ---------------- assemble ----------------
rows = []
for name, d in data.items():
    ef, g = d["ef"], d["group"]; ac = name == "acdc"; ens = lambda comp, kind: np.nanmean([z(v) for k, v in S[name].items() if k[0] == comp and k[1] == kind], 0); E = {}
    for kind in ("teacher", "student", "random"):
        E[("heads", kind)] = ens("heads", kind)
        if not HEADSONLY:
            E[("circuit", kind)] = ens("circuit", kind); E[("fused", kind)] = z(E[("heads", kind)]) + z(E[("circuit", kind)])
    for (comp, kind), s in E.items():
        a = score_ci(s, ef, g, ac); rows.append(dict(source=SRC, target=name, component=comp, which="ensemble_" + kind, auroc=round(a[0], 3), ci_lo=round(a[1], 3), ci_hi=round(a[2], 3), n=a[3], n_abn=a[4], variant=VAR))
    for comp in (("heads",) if HEADSONLY else ("circuit", "heads")):  # single students, mean over students (comparable to phase 3c)
        for kind in ("teacher", "student", "random"):
            a = [score_ci(v, ef, g, ac)[0] for k, v in S[name].items() if k[0] == comp and k[1] == kind]; rows.append(dict(source=SRC, target=name, component=comp, which="single_" + kind, auroc=round(float(np.mean(a)), 3), n=int(len(a)), variant=VAR))
    print(SRC, name, {(r["component"], r["which"]): r["auroc"] for r in rows if r["target"] == name and r["which"] in ("ensemble_teacher", "ensemble_student")}, flush=True)
torch.save(HEADSAVE, f"runs/turing_heads_{mode}_{SRC}_{VAR}.pt")
Path("reports/phase3").mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(f"reports/phase3/y_{mode}_{SRC}_{VAR}.csv", index=False)
np.savez(f"data/cache/y_scores_{mode}_{SRC}_{VAR}.npz", **{f"{nm}|{'|'.join(map(str, k))}": v for nm in S for k, v in S[nm].items()}); print("done", int(time.time() - t0), "s")
