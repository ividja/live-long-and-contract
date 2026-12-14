"""Penrose replication test (plan Phase 2, H3): independent circuits per segment vs one shared circuit vs grown replication, trained on NORMAL adult ED->ES segment trajectories (reports/phase3/dmd/adult_train.npz, 600 windows) at 10 / 25 / 50 / 100% of the data, 3 seeds. Circuit = small MLP autoencoder of one segment's 25 x 4 trajectory (latent 8). Grown: start from one shared circuit; each round try splitting a circuit's segments in two groups (2-means on the segments' mean latent), initialise both copies from the parent with a small perturbation, train, keep the split only if the held-out reconstruction loss improves (max 6 circuits, 3 rounds). Score = mean over segments of the reconstruction error normalised by the circuit's held-out median error; AUROC of EF<40 vs EF>=50 per target cell (z-scoring is irrelevant for AUROC).
Targets: adult VAL, adult TEST, ped_a4c TEST (cross-dataset), camus TEST (cross-dataset). Usage: .venv/bin/python -m scripts.penrose_growth"""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

dev = "cuda"; r3 = lambda v: round(float(v), 3)
Ft = np.load("reports/phase3/dmd/adult_train.npz")["F"]; Ft = Ft[~np.isnan(Ft).any((1, 2, 3))].astype(np.float32); mu = Ft.reshape(-1, 4).mean(0); sd = Ft.reshape(-1, 4).std(0) + 1e-6
TG = {}
for nm, f in (("adult VAL", "adult_val"), ("adult TEST", "adult_test"), ("ped_a4c TEST", "ped_a4c_test"), ("camus TEST", "camus_test")):
    d = np.load(f"reports/phase3/dmd/{f}.npz"); F = d["F"].astype(np.float32); ok = ~np.isnan(F).any((1, 2, 3)); TG[nm] = (((F[ok] - mu) / sd).reshape(ok.sum(), 6, 100), d["ef"][ok])


def ae(): return nn.Sequential(nn.Linear(100, 64), nn.GELU(), nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 100)).to(dev)


def fit(X, init=None, epochs=250, seed=0):
    torch.manual_seed(seed); m = ae()
    if init is not None:
        m.load_state_dict(init.state_dict()); [p.data.add_(0.02 * torch.randn_like(p)) for p in m.parameters()]
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4); X = torch.tensor(X, device=dev)
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for j in range(0, len(perm), 128):
            b = X[perm[j:j + 128]]; l = ((m(b + 0.05 * torch.randn_like(b)) - b) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    return m


def err(m, X):
    with torch.no_grad():
        x = torch.tensor(X, device=dev); return ((m(x) - x) ** 2).mean(1).cpu().numpy()


def train(kind, Xtr, Xva, seed):
    """Xtr (N,6,100). Returns list of (segments, model, median held-out error)."""
    circ = []
    if kind == "independent":
        for s in range(6):
            m = fit(Xtr[:, s], seed=seed + s); circ.append(([s], m, np.median(err(m, Xva[:, s]))))
    elif kind == "shared":
        m = fit(Xtr.reshape(-1, 100), seed=seed); circ.append((list(range(6)), m, np.median(err(m, Xva.reshape(-1, 100)))))
    else:
        groups = [(list(range(6)), fit(Xtr.reshape(-1, 100), seed=seed))]
        for rnd in range(3):
            new = []
            for segs, m in groups:
                if len(segs) < 2 or len(groups) + len(new) >= 6:
                    new.append((segs, m)); continue
                with torch.no_grad():
                    z = np.stack([m[:3](torch.tensor(Xtr[:, s], device=dev)).cpu().numpy().mean(0) for s in segs]); lab = KMeans(2, n_init=5, random_state=seed).fit_predict(z)
                ga = [s for s, l in zip(segs, lab) if l == 0]; gb = [s for s, l in zip(segs, lab) if l == 1]
                if not ga or not gb:
                    new.append((segs, m)); continue
                ma = fit(Xtr[:, ga].reshape(-1, 100), init=m, seed=seed + 1); mb = fit(Xtr[:, gb].reshape(-1, 100), init=m, seed=seed + 2)
                old = err(m, Xva[:, segs].reshape(-1, 100)).mean(); nw = (err(ma, Xva[:, ga].reshape(-1, 100)).sum() + err(mb, Xva[:, gb].reshape(-1, 100)).sum()) / (len(Xva) * len(segs))
                if nw < old * 0.97:
                    new += [(ga, ma), (gb, mb)]
                else:
                    new.append((segs, m))
            groups = new
        for segs, m in groups:
            circ.append((segs, m, np.median(err(m, Xva[:, segs].reshape(-1, 100)))))
    return circ


def score(circ, X):
    S = np.zeros((len(X), 6))
    for segs, m, med in circ:
        for s in segs:
            S[:, s] = err(m, X[:, s]) / (med + 1e-9)
    return S.mean(1)


res = {}
for frac in (0.1, 0.25, 0.5, 1.0):
    for kind in ("independent", "shared", "grown"):
        A = {k: [] for k in TG}; nc = []
        for seed in range(3):
            rng = np.random.default_rng(seed); idx = rng.permutation(len(Ft)); ntr = max(int(len(Ft) * frac), 30); tr_i, va_i = idx[:ntr], idx[ntr:ntr + max(int(0.25 * ntr), 15)] if frac < 1 else idx[int(0.8 * len(Ft)):]
            if frac == 1.0:
                tr_i = idx[:int(0.8 * len(Ft))]
            Xtr = ((Ft[tr_i] - mu) / sd).reshape(len(tr_i), 6, 100); Xva = ((Ft[va_i] - mu) / sd).reshape(len(va_i), 6, 100); circ = train(kind, Xtr, Xva, seed * 10); nc.append(len(circ))
            for k, (X, ef) in TG.items():
                s = score(circ, X); m = (ef < 40) | (ef >= 50); A[k].append(roc_auc_score(ef[m] < 40, s[m]))
        res[f"{kind}|{frac}"] = dict(n_circuits=float(np.mean(nc)), **{k: [r3(np.mean(v)), r3(np.std(v))] for k, v in A.items()}); print(f"frac {frac:4.2f} {kind:12s} circuits {np.mean(nc):.1f} | " + " | ".join(f"{k} {np.mean(v):.3f}±{np.std(v):.3f}" for k, v in A.items()), flush=True)
json.dump(res, open("reports/phase3/penrose_growth.json", "w"), indent=1)
