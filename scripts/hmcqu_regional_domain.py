"""HMC-QU: conditional regional normality trained on NON-MI HMC-QU recordings (cross-validated, same 5 folds), to check whether the zero-shot failure of the adult-trained model is a domain problem. Usage: python -m scripts.hmcqu_regional_domain
Same model/score as scripts.regional_train / hmcqu_regional_eval; per fold: trained on the recordings without any MI segment outside the fold (about 54 x 6 samples), early-stopped on 20% of them; the fold is scored by a model that never saw it. Output reports/hmcqu/regional_domain.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.regional_train import Net, build  # noqa: E402

f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); F, cent = f["F"][ok], f["cent"][ok]; X, lev, Y = build(F, cent); fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]; normal = ~L.any(1)
T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).cuda(); auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; mag = lambda a: np.abs(a).reshape(a.shape[0], 6, 25, 4).mean((2, 3)); rng = np.random.default_rng(0)
deficit = np.zeros((n, 6)); torch.manual_seed(0)
for k in range(5):
    te = np.nonzero(fold == k)[0]; tr_all = np.nonzero((fold != k) & normal)[0]; p = rng.permutation(tr_all); va, tr = p[:max(8, len(p) // 5)], p[max(8, len(p) // 5):]; mu, sd = Y[tr].mean((0, 1)), Y[tr].std((0, 1)) + 1e-6
    Xt, Yt, Lt = T((X - mu) / sd), T((Y - mu) / sd), torch.from_numpy(lev).cuda(); net = Net(h=128).cuda(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); best = (1e9, None)
    for ep in range(150):
        net.train(); q = np.random.permutation(tr)
        for b in range(0, len(q), 16):
            i = q[b:b + 16]; ctx = Xt[i].reshape(-1, 5, 100); ctx = ctx + 0.05 * torch.randn_like(ctx); loss = ((net(ctx, Lt[i].reshape(-1)) - Yt[i].reshape(-1, 100)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xt[va].reshape(-1, 5, 100), Lt[va].reshape(-1)) - Yt[va].reshape(-1, 100)) ** 2).mean())
        if v < best[0]:
            best = (v, {kk: x.clone() for kk, x in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad():
        P = net(Xt.reshape(-1, 5, 100), Lt.reshape(-1)).cpu().numpy().reshape(n, 6, 100) * sd + mu
    d = mag(P) - mag(Y); dm = np.array([d[tr][lev[tr] == l].mean() for l in range(3)]); ds = np.array([d[tr][lev[tr] == l].std() for l in range(3)]); deficit[te] = ((d - dm[lev]) / ds[lev])[te]; print("fold", k, "val mse", round(best[0], 3), flush=True)
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
Sal = np.take_along_axis(deficit, A, 1); ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; res = {}
for sname, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}.items():
    Sd = Sal[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []
    for _ in range(300):
        j = rng.integers(0, len(idx), len(idx)); r_ = Sd[j] - Sd[j].mean(1, keepdims=True); b.append(auc(Ld[j].ravel(), r_.ravel()))
    res[sname] = dict(pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)], patient_mean=round(auc(Ld.any(1), Sd.mean(1)), 3), patient_max=round(auc(Ld.any(1), Sd.max(1)), 3)); print(sname, res[sname])
json.dump(res, open("reports/hmcqu/regional_domain.json", "w"), indent=1)
