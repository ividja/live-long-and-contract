"""Detector trained on synthetic regional lesions (scripts.synth_lesions) + real normal hearts, evaluated zero-shot on HMC-QU. Usage: python -m scripts.lesion_detector
Inputs per window: the contour displacement profiles (radial, normal_in; 120 arc-length points) as z-profiles against a template from the TRAINING normals (windows 0-479): shape-only (profile / its mean) and absolute -> 4 x 120 channels. Model: Conv1d(4,32,5) - GELU - Conv1d(32,32,5) - GELU - adaptive average pool to 6 sixths - 1x1 conv -> 6 logits (is this sixth of the contour a lesion?).
Training: windows 0-479 (real normal = all zeros; each of their 3 synthetic lesions = one sixth positive); validation: windows 480-599 (synthetic) and 600-799 (real normals, false-positive check). 3 seeds. Baselines: the template z-score mean per sixth (scripts.contour_eval). HMC-QU evaluation as scripts.contour_eval (septum-left assignment): pooled / regional-only AUROC, patient-level, EF >= 50 subset.
Output reports/hmcqu/lesion_detector.json"""
import glob
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0); DEV = "cuda"
tr = np.load("data/cache/contour_adult_train.npz"); hm = np.load("data/cache/contour_hmcqu.npz"); Ls = [np.load(f) for f in sorted(glob.glob("data/cache/synth_lesions_shard*.npz"))]; syn = {k: np.concatenate([l[k] for l in Ls]) for k in Ls[0].files}; print("synthetic lesions", len(syn["win"]), flush=True)
real = {k: tr[k] for k in ("radial", "normal_in")}; train_w = np.arange(480); val_w = np.arange(480, 600); fp_w = np.arange(600, 800)


def template(P):
    X = P[np.isfinite(P).all(1)]; Xs = X / X.mean(1, keepdims=True); f = lambda A: (gaussian_filter1d(np.median(A, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(A - np.median(A, 0)), 0), 2) + 1e-6); return f(X), f(Xs)


TP = {k: template(real[k][train_w]) for k in real}


def zprof(P, key):  # P (n,120) -> (n,2,120): [absolute z, shape-only z]
    (mu, sd), (mus, sds) = TP[key]; Q = P / np.nanmean(P, 1, keepdims=True); return np.stack([(mu[None] - P) / sd[None], (mus[None] - Q) / sds[None]], 1)


feat = lambda d: np.nan_to_num(np.concatenate([zprof(d["radial"], "radial"), zprof(d["normal_in"], "normal_in")], 1)).astype(np.float32)  # (n,4,120)
Xr = feat(real); Xs = feat(syn); y_syn = np.zeros((len(Xs), 6), np.float32); y_syn[np.arange(len(Xs)), syn["seg"]] = 1
tr_r = np.isin(np.arange(len(Xr)), train_w) & tr["ok"]; tr_s = np.isin(syn["win"], train_w); va_s = np.isin(syn["win"], val_w)
Xtr = np.concatenate([Xr[tr_r], Xs[tr_s]]); Ytr = np.concatenate([np.zeros((tr_r.sum(), 6), np.float32), y_syn[tr_s]]); print("train", len(Xtr), "real normals", int(tr_r.sum()), "lesions", int(tr_s.sum()), flush=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.f = nn.Sequential(nn.Conv1d(4, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 5, padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(6), nn.Conv1d(32, 1, 1))

    def forward(self, x):
        return self.f(x)[:, 0]


def train(seed):
    torch.manual_seed(seed); np.random.seed(seed); net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3); X = torch.from_numpy(Xtr).to(DEV); Y = torch.from_numpy(Ytr).to(DEV)
    for ep in range(60):
        p = torch.randperm(len(X), device=DEV)
        for b in range(0, len(p), 64):
            i = p[b:b + 64]; loss = nn.functional.binary_cross_entropy_with_logits(net(X[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


nets = [train(s) for s in range(3)]; [torch.save(n_.state_dict(), f"runs/lesion_detector_s{i_}.pt") for i_, n_ in enumerate(nets)]; pred = lambda X: np.mean([n(torch.from_numpy(X).to(DEV)).detach().cpu().numpy() for n in nets], 0); res = {}
# ---- synthetic validation + false positives on real normals ----
Pv = pred(Xs[va_s]); yv = y_syn[va_s]; base_v = -np.stack([Xs[va_s][:, 1, :].reshape(-1, 6, 20).mean(2) * -1 + 0 for _ in range(1)], 0)[0]  # placeholder replaced below
sc_tmpl = Xs[va_s][:, 3].reshape(-1, 6, 20).mean(2)  # template z (normal_in, shape-only) averaged over each sixth: higher = more deficit
res["synthetic_val"] = dict(detector_auroc=round(auc(yv.ravel(), Pv.ravel()), 3), template_auroc=round(auc(yv.ravel(), sc_tmpl.ravel()), 3), detector_loc_acc=round(float((Pv.argmax(1) == yv.argmax(1)).mean()), 3), template_loc_acc=round(float((sc_tmpl.argmax(1) == yv.argmax(1)).mean()), 3), n=int(len(yv)))
Pn = pred(Xr[fp_w][tr["ok"][fp_w]]); res["real_normals_heldout"] = dict(mean_max_logit=round(float(Pn.max(1).mean()), 3), mean_max_logit_on_synthetic_lesion_segment=round(float(Pv[yv.astype(bool)].mean()), 3)); print(res, flush=True)
# ---- HMC-QU zero-shot ----
f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; Xh = feat(hm); S = pred(Xh)  # (n,6) logits in contour order = septum-left label order
Sb = Xh[:, 3].reshape(-1, 6, 20).mean(2); res["hmcqu"] = {}
for nm, SS in {"lesion detector (synthetic lesions)": S, "template z (contour, shape-only; baseline)": Sb}.items():
    res["hmcqu"][nm] = {}
    for sn, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}.items():
        Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []
        for _ in range(300):
            j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel()))
        res["hmcqu"][nm][sn] = dict(pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)], patient_mean=round(auc(Ld.any(1), Sd.mean(1)), 3), patient_max=round(auc(Ld.any(1), Sd.max(1)), 3), per_label_regional=[round(auc(Ld[:, k], rel[:, k]), 2) for k in range(6)])
    r_ = res["hmcqu"][nm]; print(f"{nm:46s} all: pooled {r_['all']['pooled']:.3f} REGIONAL {r_['all']['regional']:.3f} {r_['all']['regional_ci']} patient {r_['all']['patient_mean']:.3f}/{r_['all']['patient_max']:.3f} | EF>=50: pooled {r_['EF>=50']['pooled']:.3f} REGIONAL {r_['EF>=50']['regional']:.3f} {r_['EF>=50']['regional_ci']} patient {r_['EF>=50']['patient_mean']:.3f}/{r_['EF>=50']['patient_max']:.3f}")
Sd = S; rel = Sd - Sd.mean(1, keepdims=True); res["alignment_matrix_detector"] = np.round(np.array([[auc(L[:, k], rel[:, j]) for k in range(6)] for j in range(6)]), 3).tolist(); print(np.array(res["alignment_matrix_detector"]).round(2))
json.dump(res, open("reports/hmcqu/lesion_detector.json", "w"), indent=1); np.save("reports/hmcqu/lesion_detector_scores.npy", S)
