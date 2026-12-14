"""HMC-QU: the conditional regional normality score (scripts.regional_train, trained on adult normals only, zero-shot). Usage: python -m scripts.hmcqu_regional_eval
Per (recording, segment): deficit = (mean |predicted motion| - mean |actual motion|) of the segment given the other five (less motion than the rest of the heart predicts = abnormal), z-scored with the adult normal statistics of its level; and the unsigned residual (standardised squared error), z-scored per level over HMC-QU (label-free).
Reported on all recordings and on the EF-preserved subset (zero-shot EchoNet EF >= 50): pooled AUROC over (recording, segment) pairs, REGIONAL pooled AUROC (scores centred on the recording's mean), per label, patient-level AUROC (max and mean over segments). Output reports/hmcqu/regional.json, reports/hmcqu/scores_regional.npz"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.regional_train import Net, build  # noqa: E402

f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); F, cent = f["F"][ok], f["cent"][ok]; ck = torch.load("runs/regional_adult.pt", weights_only=False); mu, sd, dm, ds = ck["mu"], ck["sd"], ck["dm"], ck["ds"]
X, lev, Y = build(F, cent); net = Net().cuda(); net.load_state_dict(ck["state"]); net.eval(); T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).cuda()
with torch.no_grad():
    P = net(T((X - mu) / sd).reshape(-1, 5, 100), torch.from_numpy(lev).cuda().reshape(-1)).cpu().numpy().reshape(n, 6, 100) * sd + mu
mag = lambda a: np.abs(a).reshape(a.shape[0], 6, 25, 4).mean((2, 3)); deficit = (mag(P) - mag(Y) - dm[lev]) / ds[lev]; res2 = (((P - Y) / sd) ** 2).mean(2); zlev = lambda a: np.where(True, (a - np.array([a[lev == l].mean() for l in range(3)])[lev]) / np.array([a[lev == l].std() for l in range(3)])[lev], 0)
S = {"regional_deficit": deficit, "regional_unsigned_residual": zlev(res2)}
A = np.zeros((n, 6), int)
for r in range(n):  # septum LEFT, base down (chosen label-free in scripts.hmcqu_eval)
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; subsets = {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}; rng = np.random.default_rng(0); res = {}
Z0 = np.load("reports/hmcqu/scores_r100.npz", allow_pickle=True); ref_methods = {"fused (adult-trained, existing)": Z0["fused"], "supervised logreg on tracker features (CV)": Z0["supervised_logreg_cv"], "EchoNet fine-tuned (CV)": Z0["ouyang_finetuned_cv"]}
allS = {**{k: np.take_along_axis(v, A, 1) for k, v in S.items()}, **ref_methods}
for sname, idx in subsets.items():
    res[sname] = {}
    for name, Sal in allS.items():
        Sd = Sal[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); v = dict(pooled=auc(Ld.ravel(), Sd.ravel()), regional=auc(Ld.ravel(), rel.ravel()), patient_mean=auc(Ld.any(1), Sd.mean(1)), patient_max=auc(Ld.any(1), Sd.max(1)), per_label_regional=[auc(Ld[:, k], rel[:, k]) for k in range(6)]); b = []
        for _ in range(300):
            j = rng.integers(0, len(idx), len(idx)); r_ = Sd[j] - Sd[j].mean(1, keepdims=True); b.append(auc(Ld[j].ravel(), r_.ravel()))
        v["regional_ci"] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]; res[sname][name] = {k: (np.round(x, 3).tolist() if not isinstance(x, float) else round(x, 3)) for k, x in v.items()}
        print(f"{sname:7s} {name:46s} pooled {v['pooled']:.3f} | REGIONAL {v['regional']:.3f} [{v['regional_ci'][0]:.2f},{v['regional_ci'][1]:.2f}] | patient mean {v['patient_mean']:.3f} max {v['patient_max']:.3f} | per label (regional) {np.round(v['per_label_regional'], 2).tolist()}")
Sal = allS["regional_deficit"]; rel = Sal - Sal.mean(1, keepdims=True); M = np.array([[auc(L[:, k], rel[:, j]) for k in range(6)] for j in range(6)]); res["alignment_matrix_regional_deficit"] = np.round(M, 3).tolist(); print("alignment matrix (regional deficit, centred); rows our segment, cols labels SEG3 SEG9 SEG14 SEG16 SEG12 SEG6"); print(M.round(2))
json.dump(res, open("reports/hmcqu/regional.json", "w"), indent=1); np.savez("reports/hmcqu/scores_regional.npz", **{k: v for k, v in allS.items()})
