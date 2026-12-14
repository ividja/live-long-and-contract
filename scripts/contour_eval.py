"""Contour-displacement scores: (1) global score on adult VAL (development), (2) regional scores on HMC-QU against a normal TEMPLATE. Usage: python -m scripts.contour_eval
Pre-specified design: profiles on the arc-length grid (120 points, apex at s ~ 0.5, left basal end s = 0); template = mean and robust sd (1.4826 MAD) per grid point over 800 normal adult TRAIN windows, lightly smoothed (Gaussian sigma 2 points); segment k = arc-length sixths (septum LEFT: s in [0,.5] thirds = labels SEG3, SEG9, SEG14 base -> apex; s in [.5,1] thirds = SEG16, SEG12, SEG6 apex -> base; the orientation chosen in scripts.hmcqu_eval);
segment score = mean over the segment of (template mean - profile) / template sd (higher = less inward motion than normal = abnormal). Variants: radial (primary) / normal_in; absolute / shape-only (profile divided by its own mean, i.e. regional pattern with the global amplitude removed).
Metrics as scripts.hmcqu_eval (pooled AUROC, regional-only = centred per recording, patient mean/max, per label, alignment matrix); all 160 recordings and the EF-preserved subset. Output reports/hmcqu/contour.json"""
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0)
tr = np.load("data/cache/contour_adult_train.npz"); va = np.load("data/cache/contour_adult_val.npz"); hm = np.load("data/cache/contour_hmcqu.npz")
# ---- (1) global score on adult VAL (development) ----
k = va["ok"] & ((va["ef"] < 40) | (va["ef"] >= 50)); y = va["ef"][k] < 40; g = {"area change from the warped mask (existing)": -va["warp_fac"], "area change from the boundary flux (displacement only)": -va["flux_fac"], "mean radial shortening": -np.nanmean(va["radial"], 1), "mean normal inward displacement": -np.nanmean(va["normal_in"], 1)}
res = dict(adult_val_global={nm: round(auc(y, s[k]), 3) for nm, s in g.items()}); print("adult VAL global scores (AUROC EF<40 vs >=50):", res["adult_val_global"])
# ---- (2) regional on HMC-QU ----
f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; assert len(hm["ok"]) == n and hm["ok"].all()
edges = np.linspace(0, 1, 7); lab_order = [0, 1, 2, 3, 4, 5]  # sixths along s -> labels in the order of the septum-left assignment
sixth = lambda s: np.minimum((s * 6).astype(int), 5)


def template(P, shape_only):
    X = P[np.isfinite(P).all(1)]
    if shape_only:
        X = X / X.mean(1, keepdims=True)
    mu = gaussian_filter1d(np.median(X, 0), 2); sd = gaussian_filter1d(1.4826 * np.median(np.abs(X - np.median(X, 0)), 0), 2) + 1e-6; return mu, sd


def seg_scores(P, mu, sd, shape_only, mirrored=False):
    Q = P / np.nanmean(P, 1, keepdims=True) if shape_only else P; z = (mu[None] - Q) / sd[None]; s = np.linspace(0, 1, P.shape[1]); idx = sixth(s); out = np.stack([z[:, idx == j].mean(1) for j in range(6)], 1)
    return out[:, ::-1] if mirrored else out  # mirrored: septum on the RIGHT (labels run right wall base -> apex, then left wall apex -> base)


subsets = {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}; res["hmcqu"] = {}
for prof in ("radial", "normal_in"):
    for shape_only in (False, True):
        mu, sd = template(tr[prof], shape_only); H = hm[prof]
        for mirrored in (False, True):
            S = seg_scores(H, mu, sd, shape_only, mirrored); name = f"{prof}{' shape-only' if shape_only else ''}{' (mirrored, septum right)' if mirrored else ''}"; res["hmcqu"][name] = {}
            for sn, idx in subsets.items():
                Sd = S[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []
                for _ in range(300):
                    j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel()))
                res["hmcqu"][name][sn] = dict(pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)], patient_mean=round(auc(Ld.any(1), Sd.mean(1)), 3), patient_max=round(auc(Ld.any(1), Sd.max(1)), 3), per_label_regional=[round(auc(Ld[:, kk], rel[:, kk]), 2) for kk in range(6)])
            r_ = res["hmcqu"][name]; print(f"{name:46s} all: pooled {r_['all']['pooled']:.3f} REGIONAL {r_['all']['regional']:.3f} {r_['all']['regional_ci']} patient {r_['all']['patient_mean']:.3f}/{r_['all']['patient_max']:.3f} | EF>=50: pooled {r_['EF>=50']['pooled']:.3f} REGIONAL {r_['EF>=50']['regional']:.3f} patient {r_['EF>=50']['patient_mean']:.3f}")
mu, sd = template(tr["radial"], False); S = seg_scores(hm["radial"], mu, sd, False); rel = S - S.mean(1, keepdims=True); res["alignment_matrix_radial_template"] = np.round(np.array([[auc(L[:, kk], rel[:, j]) for kk in range(6)] for j in range(6)]), 3).tolist(); print("alignment matrix (radial, template z, centred):"); print(np.array(res["alignment_matrix_radial_template"]).round(2))
json.dump(res, open("reports/hmcqu/contour.json", "w"), indent=1); np.save("reports/hmcqu/contour_template_scores.npy", S)
