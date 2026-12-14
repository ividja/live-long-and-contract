"""HMC-QU A2C: second regional benchmark (other view, other wall segments), everything zero-shot from the adult A4C label-free pipeline. Usage: python -m scripts.hmcqu_a2c_eval
A-PRIORI choices (fixed before looking at A2C labels): the same assignment as A4C (left wall = the first three labels, base -> apex; right wall = the last three, apex -> base), the adult A4C template for the contour displacement profiles, shape-only normal_in variant as the headline.
Compared on all recordings with a usable outline and on the EF-preserved subset (zero-shot EchoNet EF >= 50): contour-displacement + template (ours), label-free fused (heads + circuits, per segment), tracker strain baseline, warped-mask area change (global baseline), EchoNet zero-shot EF, EchoNet fine-tuned (CV), logistic regression on tracker features (CV).
Metrics: pooled segment AUROC, regional-only AUROC (centred per recording), patient-level (any MI) mean / max, per label; 95% CI by bootstrap over recordings. Output reports/hmcqu/a2c_results.json"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0)
f = np.load("data/cache/hmcqu_a2c_feats.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); F, brk, qs, cent = f["F"][ok], f["brk"][ok], f["qs"][ok], f["cent"][ok]; wf = f["warp_fac"][ok]; ef = pd.read_csv("reports/hmcqu/a2c_ouyang_zeroshot.csv").ef_pred.values[ok]
cv = pd.read_csv("reports/hmcqu/a2c_ouyang_cv.csv")[[f"seg{j}" for j in range(6)]].values[ok]; tr = np.load("data/cache/contour_adult_train.npz"); print("usable recordings", n, "of", len(ok), "| MI patients", int(L.any(1).sum()), flush=True)


def template(P):
    X = P[np.isfinite(P).all(1)]; Xs = X / X.mean(1, keepdims=True); return gaussian_filter1d(np.median(Xs, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(Xs - np.median(Xs, 0)), 0), 2) + 1e-6


def contour_scores(key, mirrored=False):
    mu, sd = template(tr[key]); P = f[key][ok]; Q = P / np.nanmean(P, 1, keepdims=True); z = (mu[None] - Q) / sd[None]; idx = np.minimum((np.linspace(0, 1, P.shape[1]) * 6).astype(int), 5); S = np.stack([z[:, idx == j].mean(1) for j in range(6)], 1); return S[:, ::-1] if mirrored else S


def assignment(sept_right=False, base_down=True):  # our wedge segments -> label order (same convention as A4C)
    A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        a, b = (right, left) if sept_right else (left, right); y = cent[r, :, 1]; A[r] = np.concatenate([a[np.argsort(-y[a] if base_down else y[a])], b[np.argsort(y[b] if base_down else -y[b])]])
    return A


A1 = assignment(); ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); mu_r, sd_r = ck["mu"], ck["sd"]; zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
heads = -((brk - mu_r[None]) / sd_r[None]).mean((1, 3)); circ = np.mean([-float(sign) * (((qs[:, c] - qmu) / qsd) @ w) for c, (sdict, std, qmu, qsd, w, sign) in enumerate(ck["circuits"])], 0)
S = {"contour displacement + template, shape-only normal_in (ours)": contour_scores("normal_in") , "contour displacement + template, shape-only normal_in, MIRRORED (control)": contour_scores("normal_in", True)}
S["contour displacement + template, radial"] = contour_scores("radial"); aligned = lambda s: np.take_along_axis(s, A1, 1)
fold = np.zeros(n, int)
for k_, (a_, b_) in enumerate(KFold(5, shuffle=True, random_state=0).split(np.arange(n))):
    fold[b_] = k_
normal = ~L.any(1)
for key in ("normal_in", "radial"):
    Sc = np.zeros((n, 6)); P = f[key][ok]
    for k_ in range(5):
        te_ = np.nonzero(fold == k_)[0]; mu_, sd_ = template(P[(fold != k_) & normal]); Q = P[te_] / np.nanmean(P[te_], 1, keepdims=True); z_ = (mu_[None] - Q) / sd_[None]; idx_ = np.minimum((np.linspace(0, 1, P.shape[1]) * 6).astype(int), 5); Sc[te_] = np.stack([z_[:, idx_ == j].mean(1) for j in range(6)], 1)
    S[f"contour displacement + A2C non-MI template (CV), shape-only {key}"] = Sc
S["label-free fused (heads + circuits)"] = aligned(zs(heads) + zs(circ)); S["tracker strain baseline"] = aligned(-np.abs(F[..., 1]).mean(2)); S["warped-mask area change (global baseline)"] = np.repeat(-wf[:, None], 6, 1)  # abnormal = LESS contraction
# in the contour methods the shape-only normalisation is applied inside contour_scores; supervised baselines:
S["EchoNet (Ouyang) zero-shot EF (global)"] = np.repeat(-ef[:, None], 6, 1); S["EchoNet (Ouyang) fine-tuned (CV)"] = cv
X = F.reshape(n, 6, -1); X = (X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-6); Xal = np.take_along_axis(X, A1[:, :, None], 1); feats = np.concatenate([Xal, np.eye(6)[None].repeat(n, 0)], -1); oof = np.zeros((n, 6))
for trn, te in KFold(5, shuffle=True, random_state=0).split(np.arange(n)):
    clf = LogisticRegression(C=0.05, max_iter=2000).fit(feats[trn].reshape(-1, feats.shape[-1]), L[trn].ravel()); oof[te] = clf.predict_proba(feats[te].reshape(-1, feats.shape[-1]))[:, 1].reshape(len(te), 6)
S["supervised logistic regression on tracker features (CV)"] = oof
res = dict(n=n, n_MI_patients=int(L.any(1).sum()), prevalence=[round(float(x), 3) for x in L.mean(0)], methods={}); subsets = {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}
for name, SS in S.items():
    res["methods"][name] = {}
    for sn, idx in subsets.items():
        Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []; bp = []
        for _ in range(300):
            j = rng.integers(0, len(idx), len(idx)); r_ = Sd[j] - Sd[j].mean(1, keepdims=True); b.append(auc(Ld[j].ravel(), r_.ravel())); bp.append(auc(Ld[j].any(1), Sd[j].mean(1)))
        res["methods"][name][sn] = dict(pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)], patient_mean=round(auc(Ld.any(1), Sd.mean(1)), 3), patient_ci=[round(float(np.nanpercentile(bp, 2.5)), 3), round(float(np.nanpercentile(bp, 97.5)), 3)], patient_max=round(auc(Ld.any(1), Sd.max(1)), 3), per_label_regional=[round(auc(Ld[:, k], rel[:, k]), 2) for k in range(6)])
    r_ = res["methods"][name]; print(f"{name[:62]:62s} all: pooled {r_['all']['pooled']:.3f} REGIONAL {r_['all']['regional']:.3f} {r_['all']['regional_ci']} patient {r_['all']['patient_mean']:.3f} | EF>=50: pooled {r_['EF>=50']['pooled']:.3f} REGIONAL {r_['EF>=50']['regional']:.3f} {r_['EF>=50']['regional_ci']} patient {r_['EF>=50']['patient_mean']:.3f}")
Sd = S["contour displacement + template, shape-only normal_in (ours)"]; rel = Sd - Sd.mean(1, keepdims=True); res["alignment_matrix_contour"] = np.round(np.array([[auc(L[:, k], rel[:, j]) for k in range(6)] for j in range(6)]), 3).tolist(); print(np.array(res["alignment_matrix_contour"]).round(2))
json.dump(res, open("reports/hmcqu/a2c_results.json", "w"), indent=1)
