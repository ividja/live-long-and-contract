"""Segment-level overlap with the expert infarct segments for every approach, over ALL HMC-QU recordings with 1-5 labelled segments. Each method's prediction = its top-k scored segments, k = number of annotated segments of that recording (oracle count, equal for all methods);
Dice = |pred & annotated| / k (equal sizes). Chance = mean k/6. Scores: ours (6 / 12 wedges, 5 seeds, zero-shot), EchoNet fine-tuned (5 CV runs), logistic regression on tracker trajectories (5 seeds, CV by recording). Zero-shot EchoNet and the segmenter area give one number per recording (no regional information: chance).
Usage: .venv/bin/python -m scripts.hmcqu_topk_overlap -> reports/hmcqu/topk_overlap.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

raw = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True); fold = raw["fold"]; Lr = raw["labels"].astype(int); use = np.where((Lr.sum(1) >= 1) & (Lr.sum(1) <= 5))[0]
def dice(S):  # S (n,6) scores in label order
    out = []
    for r in use:
        k = Lr[r].sum(); top = np.argsort(-S[r], kind="stable")[:k]; out.append(Lr[r][top].sum() / k)
    return float(np.mean(out))
R = {"ours heads (6 wedges)": [], "ours heads (12 wedges)": [], "EchoNet fine-tuned (CV)": [], "logistic regression, tracker trajectories (CV)": []}
for s in range(5):
    z = np.load(f"reports/hmcqu/seeds/s{s}.npz"); L = z["L"].astype(int); assert (L == Lr).all(); R["ours heads (6 wedges)"].append(dice(z["heads6_peak"])); R["ours heads (12 wedges)"].append(dice(z["heads12_peak"]))
    c = Path("reports/hmcqu/ouyang_cv.csv" if s == 0 else f"reports/hmcqu/ouyang_cv_s{s}.csv"); R["EchoNet fine-tuned (CV)"].append(dice(pd.read_csv(c)[[f"seg{j}" for j in range(6)]].values))
    F = z["F"].reshape(len(L), 6, -1); mu, sd = F.reshape(-1, F.shape[-1]).mean(0), F.reshape(-1, F.shape[-1]).std(0) + 1e-6; Z = (F - mu) / sd; oof = np.zeros(L.shape); eye = np.eye(6)
    for k in range(5):
        tr, te = fold != k, fold == k; X = lambda idx: np.concatenate([Z[idx].reshape(-1, Z.shape[-1]), np.tile(eye, (idx.sum(), 1))], 1); clf = LogisticRegression(C=0.05, max_iter=2000).fit(X(tr), L[tr].ravel()); oof[te] = clf.predict_proba(X(te))[:, 1].reshape(-1, 6)
    R["logistic regression, tracker trajectories (CV)"].append(dice(oof))
chance = float(np.mean([Lr[r].sum() / 6 for r in use])); rng = np.random.default_rng(0)
rand = float(np.mean([dice(rng.random((len(Lr), 6))) for _ in range(200)]))
out = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n_runs=len(v)) for k, v in R.items()}; out["chance (mean k/6)"] = dict(mean=chance); out["random scores (simulated)"] = dict(mean=rand); out["n_recordings"] = int(len(use))
json.dump(out, open("reports/hmcqu/topk_overlap.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
