"""Label-free scoring variants of the wedge deficit from the saved head q-trajectories (reports/hmcqu/headmap_qtraj_all.npz: qtraj (5,n,6,25,4) per seed/recording/wedge, qref (5,200,6,25,4) the 200 reference normals) and the tracker's cavity-wedge area change.
Metric = POSITION-NEUTRAL: the per-segment mean score (from the other folds) is removed before pooled regional AUROC and top-k Dice, so a position prior cannot help. Variants are chosen on folds 0-2 and confirmed on folds 3-4 (labels are used only for this evaluation; every variant's orientation/weights are fixed a priori).
Usage: .venv/bin/python -m scripts.hmcqu_variants -> reports/hmcqu/variants.json"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score as AUC

raw = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True); L = raw["labels"].astype(int); fold = raw["fold"]; n = len(L)
f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); A = None
Q = np.load("reports/hmcqu/headmap_qtraj_all.npz"); qt, qref = Q["qtraj"], Q["qref"]  # (5,n,6,25,4), (5,200,6,25,4)
M = np.load("reports/hmcqu/headmap_maps_all.npz"); A = M["A"]  # alignment: label j <-> wedge A[r][j]
F = np.stack([np.load(f"reports/hmcqu/seeds/s{s}.npz")["F"] for s in range(5)])  # (5,n,6,25,4) already in label order
al = lambda S: np.take_along_axis(S, A, 1)  # wedge order -> label order
dm = lambda S: S - S.mean(1, keepdims=True)


def resid(S):  # remove the per-segment mean learned on the other folds
    R = np.zeros_like(S)
    for k in range(5): R[fold == k] = S[fold == k] - S[fold != k].mean(0)
    return R


def metrics(S, folds):
    R = resid(S); sel = np.isin(fold, folds); m = sel & (L.sum(1) >= 1) & (L.sum(1) <= 5); a = AUC(L[sel].ravel(), dm(R)[sel].ravel()); d = []
    for r in np.where(m)[0]:
        k = L[r].sum(); d.append(L[r][np.argsort(-R[r], kind="stable")[:k]].sum() / k)
    return float(a), float(np.mean(d))


def zref(feat_rec, feat_ref):  # feat (.., n_or_200, 6): z-score per wedge against the reference normals, sign: smaller = abnormal -> negative
    mu, sd = feat_ref.mean(0), feat_ref.std(0) + 1e-6; return -((feat_rec - mu) / sd)


def brk(q, mode):  # q (N,6,T,4)
    d = np.linalg.norm(q[:, :, 1:] - q[:, :, :1], axis=-1)
    return {"mean": d.mean(-1), "peak": d.max(-1), "last": d[..., -1], "path": np.linalg.norm(q[:, :, 1:] - q[:, :, :-1], axis=-1).sum(-1)}[mode]


def maha(q, qr):  # two-sided normative score: Mahalanobis (shrunk) of the beat-mean displacement q_t - q_0 per wedge against the reference normals
    d = (q[:, :, 1:] - q[:, :, :1]).mean(2); dr = (qr[:, :, 1:] - qr[:, :, :1]).mean(2); out = np.zeros(d.shape[:2])
    for w in range(6):
        mu = dr[:, w].mean(0); C = np.cov(dr[:, w].T) * 0.7 + 0.3 * np.eye(4) * np.trace(np.cov(dr[:, w].T)) / 4; x = d[:, w] - mu; out[:, w] = np.einsum("ij,jk,ik->i", x, np.linalg.inv(C), x)
    return out


acav = (-np.abs(F[..., 3]).mean(-1))  # (5,n,6) label order, less contraction = more abnormal
V = {}
for mode in ("mean", "peak", "last", "path"):
    V[f"head break: {mode}"] = np.stack([al(zref(brk(qt[s], mode), brk(qref[s], mode))) for s in range(5)])
V["head: normative Mahalanobis (two-sided)"] = np.stack([al(maha(qt[s], qref[s])) for s in range(5)])
opp = lambda S: S - np.take_along_axis(S, np.array([[3, 4, 5, 0, 1, 2]] * len(S)), 1)  # label order: left wall 0-2, right wall 3-5 -> contrast with the opposite wall's same level
V["head break (mean), contrast with opposite wall"] = np.stack([opp(s) for s in V["head break: mean"]])
V["area change (cavity wedge)"] = acav
sdz = lambda S: S / (dm(resid(S)).std() + 1e-9)
V["fusion: head mean + area change"] = np.stack([sdz(V["head break: mean"][s]) + sdz(acav[s]) for s in range(5)])
V["fusion: head peak + area change"] = np.stack([sdz(V["head break: peak"][s]) + sdz(acav[s]) for s in range(5)])
V["fusion: head mean + peak + area change"] = np.stack([sdz(V["head break: mean"][s]) + sdz(V["head break: peak"][s]) + sdz(acav[s]) for s in range(5)])
out = {}
print(f"{'variant':52s} {'dev folds 0-2 (AUROC/Dice)':>28s} {'confirm folds 3-4':>20s}")
for k, S in V.items():
    for lab, S_ in (("per seed", None), ("ensemble", S.mean(0))):
        if S_ is None:
            dv = np.mean([metrics(s, [0, 1, 2]) for s in S], 0); cf = np.mean([metrics(s, [3, 4]) for s in S], 0)
        else:
            dv = np.array(metrics(S_, [0, 1, 2])); cf = np.array(metrics(S_, [3, 4]))
        out[f"{k} | {lab}"] = dict(dev=list(map(float, dv)), confirm=list(map(float, cf)))
        if lab == "ensemble": print(f"{k:52s} {dv[0]:.3f} / {dv[1]:.3f}{'':>12s} {cf[0]:.3f} / {cf[1]:.3f}")
json.dump(out, open("reports/hmcqu/variants.json", "w"), indent=1)
