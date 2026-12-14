"""Penrose matching rules: a shared local circuit predicts one segment's ED->ES trajectory (25 x 4) from its chain neighbours and the whole-ventricle mean trajectory (so global contraction is conditioned on); score = standardised residual (a violation of the local rule). Trained on normal adult ED->ES windows (reports/phase3/dmd/adult_train.npz, 600 windows) with chain order [A0,A1,A2,B2,B1,B0] (+ reversed copies), ridge regression or a small MLP; evaluated on HMC-QU A4C (label-aligned trajectories data/cache/hmcqu_F_v2.npz from scripts.hmcqu_dyssync, chain = label order). Regional AUROC: MI segment vs non-MI after removing the recording mean.
Usage: .venv/bin/python -m scripts.hmcqu_matching"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0)
Ft = np.load("reports/phase3/dmd/adult_train.npz")["F"]; ok = ~np.isnan(Ft).any((1, 2, 3)); Ft = Ft[ok][:, [0, 1, 2, 5, 4, 3]].astype(np.float32)  # chain order
H = np.load("data/cache/hmcqu_F_v2.npz"); Fh = H["F"].astype(np.float32); L = H["L"]; n = len(L)
mu = Ft.reshape(-1, 4).mean(0); sd = Ft.reshape(-1, 4).std(0) + 1e-6; nz = lambda F: (F - mu) / sd


def design(F):
    """F (N,6,25,4) normalised -> X (N*6, d), Y (N*6, 100), index (N,6)."""
    N = len(F); g = F.mean(1); X, Y = [], []
    for s in range(6):
        prev = F[:, s - 1] if s > 0 else np.zeros_like(F[:, 0]); nxt = F[:, s + 1] if s < 5 else np.zeros_like(F[:, 0]); X.append(np.concatenate([prev.reshape(N, -1), nxt.reshape(N, -1), g.reshape(N, -1), np.full((N, 1), s == 0), np.full((N, 1), s == 5)], 1)); Y.append(F[:, s].reshape(N, -1))
    return np.stack(X, 1), np.stack(Y, 1)  # (N,6,d), (N,6,100)


Zt = nz(Ft); Zt2 = np.concatenate([Zt, Zt[:, ::-1]], 0); Xt, Yt = design(Zt2); Xh, Yh = design(nz(Fh))
res = {}; zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
for alpha in (10.0, 100.0, 1000.0):
    m = Ridge(alpha=alpha).fit(Xt.reshape(-1, Xt.shape[-1]), Yt.reshape(-1, Yt.shape[-1])); rt = (Yt.reshape(-1, 100) - m.predict(Xt.reshape(-1, Xt.shape[-1]))); sdr = rt.std(0) + 1e-6
    pred = m.predict(Xh.reshape(-1, Xh.shape[-1])).reshape(n, 6, 100); r = ((Yh - pred) / sdr); S = np.sqrt((r ** 2).mean(2)); rel = S - S.mean(1, keepdims=True); b = []
    for _ in range(300):
        j = rng.integers(0, n, n); b.append(auc(L[j].ravel(), (S[j] - S[j].mean(1, keepdims=True)).ravel()))
    res[f"ridge alpha {alpha:g}"] = dict(regional=round(auc(L.ravel(), rel.ravel()), 3), ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)]); print(f"matching-rule residual, ridge alpha {alpha:g}: regional {res[f'ridge alpha {alpha:g}']['regional']} {res[f'ridge alpha {alpha:g}']['ci']}", flush=True)
    sgn = ((Yh - pred) * 1.0).reshape(n, 6, 25, 4); amp = -(sgn[:, :, :, 3]).mean(2)  # signed deficit in the cavity channel (positive = less shrinkage than predicted)
    print("   signed cavity-shrinkage deficit vs prediction:", round(auc(L.ravel(), (amp - amp.mean(1, keepdims=True)).ravel()), 3))
json.dump(res, open("reports/hmcqu/matching_regional.json", "w"), indent=1)
