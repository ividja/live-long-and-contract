"""HMC-QU table over five seeds: ours (heads with 6 and 12 wedges, segmenter area), EchoNet zero-shot (released checkpoint, fixed), EchoNet fine-tuned (5-fold CV, seeds 0-4), logistic regression on the tracker's segment trajectories (5-fold CV by recording; features of the seed's tracker). Regional AUROC: infarcted vs other segments after removing each recording's mean score (undefined = 0.50 for one global number per recording). Patient AUROC: any infarct in the recording (mean score over segments). Output paper/tables/hmcqu.json and paper/tables/hmcqu.tex. Usage: .venv/bin/python -m scripts.paper_hmcqu"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
from sklearn.model_selection import StratifiedKFold

raw = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True); fold = raw["fold"]; Lr = raw["labels"].astype(int)
reg = lambda S, L: A(L.ravel(), (S - S.mean(1, keepdims=True)).ravel()); pat = lambda S, L: A(L.any(1), S.mean(1)); R = {}
def add(k, regional, patient):
    R.setdefault(k, {"regional": [], "patient": []}); R[k]["regional"].append(regional); R[k]["patient"].append(patient)
for s in range(5):
    f = Path(f"reports/hmcqu/seeds/s{s}.npz")
    if not f.exists():
        continue
    z = np.load(f); L = z["L"].astype(int); assert (L == Lr).all()
    add("Ours: heads, 6 wedges", reg(z["heads6_peak"], L), pat(z["heads6"], L)); add("Ours: heads, 12 wedges", reg(z["heads12_peak"], L), pat(z["heads12"], L)); add("Ours: segmenter area", 0.5, A(L.any(1), -z["seg_ratio"]))  # regional readout of the heads: peak break over the beat; patient readout: beat-mean break (as the global score); add("Ours: segmenter area", 0.5, A(L.any(1), -z["seg_ratio"]))
    c = Path("reports/hmcqu/ouyang_cv.csv" if s == 0 else f"reports/hmcqu/ouyang_cv_s{s}.csv")
    if c.exists():
        P = pd.read_csv(c)[[f"seg{j}" for j in range(6)]].values; add("EchoNet R(2+1)D-18, fine-tuned (CV)", reg(P, L), A(L.any(1), P.max(1)) if False else A(L.any(1), P.mean(1)))
    F = z["F"].reshape(len(L), 6, -1); mu, sd = F.reshape(-1, F.shape[-1]).mean(0), F.reshape(-1, F.shape[-1]).std(0) + 1e-6; Z = (F - mu) / sd; oof = np.zeros(L.shape); eye = np.eye(6)
    for k in range(5):
        tr, te = fold != k, fold == k; X = lambda idx: np.concatenate([Z[idx].reshape(-1, Z.shape[-1]), np.tile(eye, (idx.sum(), 1))], 1); clf = LogisticRegression(C=0.05, max_iter=2000).fit(X(tr), L[tr].ravel()); oof[te] = clf.predict_proba(X(te))[:, 1].reshape(-1, 6)
    add("Logistic regression on tracker trajectories (CV)", reg(oof, L), pat(oof, L))
# position-only prior: how often each segment is infarcted in the OTHER folds (uses labels; a reference for how much of the regional score is positional)
P0 = np.zeros(Lr.shape)
for k_ in range(5): P0[fold == k_] = Lr[fold != k_].mean(0)
R["Position prior (labels of other folds)"] = {"regional": [reg(P0, Lr)], "patient": [0.5], "boot_sd": 0.0}
zs = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; L0 = Lr
rng = np.random.default_rng(0); bs = []
for _ in range(500):
    j = rng.integers(0, len(zs), len(zs))
    if 0 < L0.any(1)[j].sum() < len(j):
        bs.append(A(L0.any(1)[j], -zs[j]))
R["EchoNet R(2+1)D-18, zero-shot EF (fixed checkpoint)"] = {"regional": [0.5], "patient": [A(L0.any(1), -zs)], "boot_sd": float(np.std(bs))}
out = {k: {m: dict(mean=float(np.mean(v)), sd=(float(np.std(v, ddof=1)) if len(v) > 1 else (d.get('boot_sd') if m == 'patient' else 0.0)), n=len(v)) for m, v in d.items() if m != 'boot_sd'} for k, d in R.items()}
json.dump(out, open("paper/tables/hmcqu.json", "w"), indent=1)
for k, d in out.items():
    print(f"{k:56s} regional {d['regional']['mean']:.3f} sd {d['regional']['sd']} | patient {d['patient']['mean']:.3f} sd {d['patient']['sd']} (n={d['patient']['n']})")
