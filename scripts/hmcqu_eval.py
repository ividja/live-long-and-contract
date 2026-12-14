"""HMC-QU: how well do our per-segment predictions align with the segment labels? Usage: python -m scripts.hmcqu_eval [REFINE=100]
Scores per (recording, segment), all label-free / zero-shot from the adult normal-heart pipeline (data/cache/hmcqu_feats_r{REFINE}.npz): heads (minus the mean z of the break vs the adult normal reference of that segment), circuits (oriented principal-axis score of the segment's latent),
fused (z-sum), label-free tracker baselines (strain magnitude, thickening), and a supervised baseline (pooled logistic regression on the tracker's segment features, 5-fold cross-validation by recording). *_rel = minus the recording's own mean over its 6 segments (regional, not global, dysfunction).
Geometry: our 6 segments (3 slabs x 2 walls) are assigned to the labels' contour order (septal wall basal -> apical: SEG3, SEG9, SEG14; lateral wall apical -> basal: SEG16, SEG12, SEG6) from their ED centroids (wall = side of the mean centroid, slab = rank in y), under 4 hypotheses
(septum on the right or left of the image; base at the bottom or the top); the hypothesis is chosen by the LABEL-FREE fused score (2 binary choices) and reported for all four.
Metrics: pooled segment AUROC (MI vs non-MI segments), per-label AUROC, 6 x 6 alignment matrix (our segment, in label order, x label), patient-level AUROC (any MI), 95% CI by bootstrap over recordings. Output reports/hmcqu/results.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

R = int(sys.argv[1]) if len(sys.argv) > 1 else 100; f = np.load(f"data/cache/hmcqu_feats_r{R}.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); has_gt = f["has_gt"][ok]
F, brk, qs, cent, ratio = f["F"][ok], f["brk"][ok], f["qs"][ok], f["cent"][ok], f["ratio"][ok]; ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
heads = -((brk - mu[None]) / sd[None]).mean((1, 3))  # (n,6)
circ = np.mean([-float(sign) * (((qs[:, c] - qmu) / qsd) @ w) for c, (sdict, std, qmu, qsd, w, sign) in enumerate(ck["circuits"])], 0)  # (n,6)
S = dict(heads=heads, circuits=circ, fused=zs(heads) + zs(circ), strain_baseline=-np.abs(F[..., 1]).mean(2), thickening_baseline=-np.abs(F[..., 0][:, :, 12:]).mean(2))
for k_ in list(S):
    S[k_ + "_rel"] = S[k_] - S[k_].mean(1, keepdims=True)
X = F.reshape(n, 6, -1); X = (X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-6); rng = np.random.default_rng(0)
HYP = {"H1_septum_right_base_down": (True, True), "H2_septum_left_base_down": (False, True), "H3_septum_right_base_up": (True, False), "H4_septum_left_base_up": (False, False)}


def assignment(sept_right, base_down):  # assign[r, k] = our segment index that stands for label column k
    assign = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        sept, lat = (right, left) if sept_right else (left, right); y = cent[r, :, 1]
        sept = sept[np.argsort(-y[sept] if base_down else y[sept])]; lat = lat[np.argsort(y[lat] if base_down else -y[lat])]  # septal: base -> apex, lateral: apex -> base
        assign[r] = np.concatenate([sept, lat])
    return assign


RA = {h: assignment(*v) for h, v in HYP.items()}; aligned = lambda s, A: np.take_along_axis(s, A, 1)


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan


pooled = lambda Sal: auc(L.ravel(), Sal.ravel())


def boot(fn, B=500):
    v = []
    for _ in range(B):
        i = rng.integers(0, n, n); a = fn(i)
        if not np.isnan(a):
            v.append(a)
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


res = dict(n_recordings=n, n_MI_segments=int(L.sum()), n_MI_patients=int(L.any(1).sum()), prevalence_per_label=[round(float(x), 3) for x in L.mean(0)])
for key in ("fused", "fused_rel"):
    res[f"pooled_{key}_by_hypothesis"] = {h: round(pooled(aligned(S[key], A)), 3) for h, A in RA.items()}
HB = max(RA, key=lambda h: pooled(aligned(S["fused"], RA[h]))); A1 = RA[HB]; res["chosen_hypothesis"] = HB
Xal = np.take_along_axis(X, A1[:, :, None], 1); feats = np.concatenate([Xal, np.eye(6)[None].repeat(n, 0)], -1); oof = np.zeros((n, 6))
for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(n)):
    clf = LogisticRegression(C=0.05, max_iter=2000).fit(feats[tr].reshape(-1, feats.shape[-1]), L[tr].ravel()); oof[te] = clf.predict_proba(feats[te].reshape(-1, feats.shape[-1]))[:, 1].reshape(len(te), 6)
S["supervised_logreg_cv"] = np.zeros((n, 6)); np.put_along_axis(S["supervised_logreg_cv"], A1, oof, 1)
import pandas as pd  # noqa: E402
names_ok = [str(x) for x in f["names"][ok]]
if Path("reports/hmcqu/ouyang_zeroshot.csv").exists():  # released EchoNet-Dynamic EF model (Ouyang et al.), no HMC-QU training: MI score = minus the predicted EF, one global number per recording
    z_ = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv"); assert list(z_.name.astype(str)) == names_ok; S["ouyang_zeroshot_EF_global"] = np.repeat(-z_.ef_pred.values[:, None], 6, 1)
if Path("reports/hmcqu/ouyang_cv.csv").exists():  # the same network fine-tuned on HMC-QU (6 segment labels), 5-fold CV; output is in label order
    c_ = pd.read_csv("reports/hmcqu/ouyang_cv.csv"); assert list(c_.name.astype(str)) == names_ok; S["ouyang_finetuned_cv"] = np.zeros((n, 6)); np.put_along_axis(S["ouyang_finetuned_cv"], A1, c_[[f"seg{j}" for j in range(6)]].values, 1)
for k_ in ("fused", "strain_baseline"):  # global versions (the recording's mean over its segments, the same number for all 6 segments): how much of the performance is global
    S[k_ + "_global"] = np.repeat(S[k_].mean(1, keepdims=True), 6, 1)
out = {}
for name, s in S.items():
    r = {}; Sal = aligned(s, A1)
    r["pooled_auroc"] = round(pooled(Sal), 3); r["ci"] = boot(lambda i: auc(L[i].ravel(), Sal[i].ravel())); r["per_label"] = [round(auc(L[:, k], Sal[:, k]), 3) for k in range(6)]
    r["by_hypothesis"] = {h: round(pooled(aligned(s, A)), 3) for h, A in RA.items()}
    nulls = [pooled(aligned(s, np.stack([rng.permutation(6) for _ in range(n)]))) for _ in range(200)]; r["random_assignment_null_mean_p97.5"] = [round(float(np.mean(nulls)), 3), round(float(np.percentile(nulls, 97.5)), 3)]
    r["alignment_matrix"] = np.round(np.array([[auc(L[:, k], Sal[:, j]) for k in range(6)] for j in range(6)]), 3).tolist()
    r["patient_any_MI_auroc_mean_over_segments"] = round(auc(L.any(1), Sal.mean(1)), 3); r["patient_ci"] = boot(lambda i: auc(L[i].any(1), Sal[i].mean(1))); r["patient_auroc_max_over_segments"] = round(auc(L.any(1), Sal.max(1)), 3)
    out[name] = r
res["methods"] = out; res["patient_cavity_ratio_baseline_auroc"] = round(auc(L.any(1), ratio), 3); gt = has_gt
res["by_outline"] = {m_: {"human_wall_mask_n%d" % gt.sum(): round(auc(L[gt].ravel(), aligned(S[m_], A1)[gt].ravel()), 3), "automatic_outline_n%d" % (~gt).sum(): round(auc(L[~gt].ravel(), aligned(S[m_], A1)[~gt].ravel()), 3)} for m_ in ("fused", "fused_rel", "supervised_logreg_cv")}
np.savez(f"reports/hmcqu/scores_r{R}.npz", labels=L, names=np.array(names_ok), **{k_: aligned(v_, A1) for k_, v_ in S.items()})  # per-recording segment scores in label order
Path("reports/hmcqu").mkdir(exist_ok=True); json.dump(res, open(f"reports/hmcqu/results_r{R}.json", "w"), indent=1)
print("n", n, "MI patients", res["n_MI_patients"], "| chosen", HB, "| fused by hypothesis", res["pooled_fused_by_hypothesis"], "| fused_rel", res["pooled_fused_rel_by_hypothesis"])
for name, r in out.items():
    print(f"{name:30s} pooled {r['pooled_auroc']} {r['ci']} null {r['random_assignment_null_mean_p97.5']} | patient {r['patient_any_MI_auroc_mean_over_segments']} {r['patient_ci']} | per label {r['per_label']}")
print("cavity-ratio baseline (patient)", res["patient_cavity_ratio_baseline_auroc"], "| by outline", res["by_outline"])
for m_ in ("fused", "fused_rel"):
    print(m_, "alignment matrix (rows: our segment in label order under", HB, "; cols: labels SEG3 SEG9 SEG14 SEG16 SEG12 SEG6)"); print(np.array(out[m_]["alignment_matrix"]).round(2))
