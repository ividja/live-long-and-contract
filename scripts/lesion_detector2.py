"""Detector trained on the more realistic synthetic lesions (scripts.synth_lesions2) + real normal hearts; zero-shot on HMC-QU A4C and A2C. Usage: python -m scripts.lesion_detector2
Same inputs / network as scripts.lesion_detector (4 x 120 z-profiles against the training-normal template -> 1-D CNN -> 6 sixth outputs) but with SOFT severity targets (BCE): sev = mean lesion strength along each contour sixth (0 for global-only samples and real normals), so tethered neighbours get ~0.4 x severity and global attenuation is a negative.
Training windows 0-479 (real normals + their synthetic samples); held-out synthetic: windows 480-599. 3 seeds. HMC-QU A4C (septum-left assignment) and A2C (same a-priori assignment): pooled / regional-only / patient-level AUROC, EF >= 50 subset, vs the template z-score. Output reports/hmcqu/lesion_detector2.json"""
import glob
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0); DEV = "cuda"
tr = np.load("data/cache/contour_adult_train.npz"); Ls = [np.load(f) for f in sorted(glob.glob("data/cache/synth2_shard*.npz"))]; syn = {k: np.concatenate([l[k] for l in Ls]) for k in Ls[0].files}; print("synthetic samples", len(syn["win"]), "kinds", np.bincount(syn["kind"]).tolist(), flush=True)
real = {k: tr[k] for k in ("radial", "normal_in")}; train_w = np.arange(480)


def template(P):
    X = P[np.isfinite(P).all(1)]; Xs = X / X.mean(1, keepdims=True); f = lambda A: (gaussian_filter1d(np.median(A, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(A - np.median(A, 0)), 0), 2) + 1e-6); return f(X), f(Xs)


TP = {k: template(real[k][train_w]) for k in real}


def zprof(P, key):
    (mu, sd), (mus, sds) = TP[key]; Q = P / np.nanmean(P, 1, keepdims=True); return np.stack([(mu[None] - P) / sd[None], (mus[None] - Q) / sds[None]], 1)


feat = lambda d: np.nan_to_num(np.concatenate([zprof(d["radial"], "radial"), zprof(d["normal_in"], "normal_in")], 1)).astype(np.float32)
Xr = feat(real); Xs = feat(syn); sev = syn["sev"].astype(np.float32); tr_r = np.isin(np.arange(len(Xr)), train_w) & tr["ok"]; tr_s = np.isin(syn["win"], train_w); va_s = ~tr_s & (syn["win"] < 600)
Xtr = np.concatenate([Xr[tr_r], Xs[tr_s]]); Ytr = np.concatenate([np.zeros((tr_r.sum(), 6), np.float32), sev[tr_s]]); print("train", len(Xtr), flush=True)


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


nets = [train(s) for s in range(3)]; pred = lambda X: np.mean([n(torch.from_numpy(np.ascontiguousarray(X)).to(DEV)).detach().cpu().numpy() for n in nets], 0); res = {}
Pv = pred(Xs[va_s]); sv = sev[va_s]; sc_t = Xs[va_s][:, 3].reshape(-1, 6, 20).mean(2); pos = sv >= 0.3; neg = sv < 0.1; m_ = pos | neg
res["synthetic_heldout"] = dict(n=int(va_s.sum()), detector_auroc=round(auc(pos[m_].astype(int), Pv[m_]), 3), template_auroc=round(auc(pos[m_].astype(int), sc_t[m_]), 3), detector_loc_acc_main_lesion=round(float((Pv.argmax(1) == sv.argmax(1))[(syn["kind"][va_s] > 0)].mean()), 3), template_loc_acc=round(float((sc_t.argmax(1) == sv.argmax(1))[(syn["kind"][va_s] > 0)].mean()), 3))
glob_only = syn["kind"][va_s] == 0; res["synthetic_heldout"]["mean_max_output_global_only"] = round(float(Pv[glob_only].max(1).mean()), 3); res["synthetic_heldout"]["mean_max_output_lesion"] = round(float(Pv[~glob_only].max(1).mean()), 3); print(res, flush=True)


def evaluate(name, Xh, L, ef):
    n = len(L); out = {}
    for nm, SS in {"lesion detector 2 (realistic lesions)": pred(Xh), "template z-score (shape-only normal_in; baseline)": Xh[:, 3].reshape(-1, 6, 20).mean(2), "lesion detector 2, MIRRORED (control)": pred(Xh)[:, ::-1]}.items():
        out[nm] = {}
        for sn, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}.items():
            Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []; bp = []
            for _ in range(300):
                j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel())); bp.append(auc(Ld[j].any(1), Sd[j].mean(1)))
            out[nm][sn] = dict(pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)], patient_mean=round(auc(Ld.any(1), Sd.mean(1)), 3), patient_ci=[round(float(np.nanpercentile(bp, 2.5)), 3), round(float(np.nanpercentile(bp, 97.5)), 3)], per_label_regional=[round(auc(Ld[:, k], rel[:, k]), 2) for k in range(6)])
        r_ = out[nm]; print(f"{name} {nm[:52]:52s} all: pooled {r_['all']['pooled']:.3f} REGIONAL {r_['all']['regional']:.3f} {r_['all']['regional_ci']} patient {r_['all']['patient_mean']:.3f} | EF>=50: pooled {r_['EF>=50']['pooled']:.3f} REGIONAL {r_['EF>=50']['regional']:.3f} {r_['EF>=50']['regional_ci']}")
    return out


f4 = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); hm = np.load("data/cache/contour_hmcqu.npz"); L4 = f4["labels"][f4["ok"]]; ef4 = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; res["A4C"] = evaluate("A4C", feat(hm), L4, ef4)
f2 = np.load("data/cache/hmcqu_a2c_feats.npz", allow_pickle=True); ok2 = f2["ok"]; X2 = feat({"radial": f2["radial"][ok2], "normal_in": f2["normal_in"][ok2]}); res["A2C"] = evaluate("A2C", X2, f2["labels"][ok2], pd.read_csv("reports/hmcqu/a2c_ouyang_zeroshot.csv").ef_pred.values[ok2])
json.dump(res, open("reports/hmcqu/lesion_detector2.json", "w"), indent=1)
