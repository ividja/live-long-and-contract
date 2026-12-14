"""HMC-QU few-shot study: label-free representation + a small logistic read-out vs fine-tuned EchoNet (Ouyang) at 5-80 labelled recordings. Usage: python -m scripts.hmcqu_fewshot_eval
Same subsets, folds and repeats for all methods (scripts.hmcqu_fewshot_prep). Our read-outs are pooled logistic regressions over (recording, segment) in label order (septum-left / base-down assignment of scripts.hmcqu_eval) with a segment one-hot:
 A 'label-free representation': the 3 adult circuits' latents (12) + the 3 heads' mean z-break (3) per segment (15 dims); B raw tracker segment features (100 dims); C label-free scores only (heads z, circuits z: 2 dims).
Features are standardised with all recordings (no labels). Fixed regularisation chosen in advance (A 0.3, B 0.05, C 1.0), nothing tuned on held-out folds. EchoNet: reports/hmcqu/ouyang_fewshot.csv (steps = max(60, 15 m / 8)).
Metrics on the out-of-fold predictions of all 160 recordings: patient AUROC (mean over segments, any MI) and pooled segment AUROC, mean +- sd over 3 repeats. Output reports/hmcqu/fewshot.json, reports/figures/fig13_hmcqu_fewshot.png|pdf"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); F, brk, qs, cent = f["F"][ok], f["brk"][ok], f["qs"][ok], f["cent"][ok]
Z = np.load("data/cache/hmcqu_fewshot_subsets.npz"); S, B = Z["subsets"], Z["budgets"]; fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]; ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
y_pat = L.any(1); auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan


def assignment():  # septum on the LEFT of the image, base at the bottom (chosen label-free in scripts.hmcqu_eval)
    A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
    return A


A1 = assignment(); zs = lambda a: (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)
headz = -((brk - mu[None]) / sd[None]).mean(3).transpose(0, 2, 1)  # (n,6,3) mean z over time per head
circ = np.stack([-float(sign) * (((qs[:, c] - qmu) / qsd) @ w) for c, (sdict, std, qmu, qsd, w, sign) in enumerate(ck["circuits"])], 1)  # (n,3,6)
repA = np.concatenate([qs.transpose(0, 2, 1, 3).reshape(n, 6, 12), headz], -1); repB = F.reshape(n, 6, -1); repC = np.stack([headz.mean(-1), circ.mean(1)], -1)
REP = {"A": ("Label-free representation + logistic read-out", repA, 0.3), "B": ("Raw tracker features + logistic read-out", repB, 0.05), "C": ("Label-free scores only (2 numbers per segment)", repC, 1.0)}
feats = {}
for k, (_, X, _) in REP.items():
    X = (X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-6); X = np.take_along_axis(X, A1[:, :, None], 1); feats[k] = np.concatenate([X, np.eye(6)[None].repeat(n, 0)], -1)


def metrics(P):  # P (n,6) out-of-fold segment probabilities in label order
    return auc(y_pat, P.mean(1)), auc(L.ravel(), P.ravel())


res = {}
for k, (name, _, C) in REP.items():
    out = {}
    for bi, m in enumerate(B):
        vals = []
        for r in range(S.shape[1]):
            P = np.zeros((n, 6))
            for kk in range(5):
                tr = S[bi, r, kk, :m]; te = np.nonzero(fold == kk)[0]; clf = LogisticRegression(C=C, max_iter=3000).fit(feats[k][tr].reshape(-1, feats[k].shape[-1]), L[tr].ravel()); P[te] = clf.predict_proba(feats[k][te].reshape(-1, feats[k].shape[-1]))[:, 1].reshape(len(te), 6)
            vals.append(metrics(P))
        v = np.array(vals); out[int(m)] = dict(patient=[round(float(v[:, 0].mean()), 3), round(float(v[:, 0].std()), 3)], pooled=[round(float(v[:, 1].mean()), 3), round(float(v[:, 1].std()), 3)])
    P = np.zeros((n, 6))
    for kk in range(5):
        tr = np.nonzero(fold != kk)[0]; te = np.nonzero(fold == kk)[0]; clf = LogisticRegression(C=C, max_iter=3000).fit(feats[k][tr].reshape(-1, feats[k].shape[-1]), L[tr].ravel()); P[te] = clf.predict_proba(feats[k][te].reshape(-1, feats[k].shape[-1]))[:, 1].reshape(len(te), 6)
    a = metrics(P); out[128] = dict(patient=[round(a[0], 3), 0.0], pooled=[round(a[1], 3), 0.0]); res[name] = out
E_ = pd.read_csv("reports/hmcqu/ouyang_fewshot.csv"); out = {}
for m in B:
    vals = []
    for r in range(S.shape[1]):
        d = E_[(E_.m == m) & (E_.rep == r)].sort_values("idx"); P = d[[f"seg{j}" for j in range(6)]].values; assert len(P) == n; Pal = np.zeros((n, 6)); np.put_along_axis(Pal, A1, P, 1); vals.append(metrics(P))  # EchoNet outputs are already in label order
    v = np.array(vals); out[int(m)] = dict(patient=[round(float(v[:, 0].mean()), 3), round(float(v[:, 0].std()), 3)], pooled=[round(float(v[:, 1].mean()), 3), round(float(v[:, 1].std()), 3)])
c_ = pd.read_csv("reports/hmcqu/ouyang_cv.csv")[[f"seg{j}" for j in range(6)]].values; a = metrics(c_); out[128] = dict(patient=[round(a[0], 3), 0.0], pooled=[round(a[1], 3), 0.0]); res["EchoNet R(2+1)D (Ouyang), fine-tuned"] = out
zs_ = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; res["_zero_shot_EchoNet_EF"] = dict(patient=round(auc(y_pat, -zs_), 3), pooled=round(auc(L.ravel(), np.repeat(-zs_[:, None], 6, 1).ravel()), 3)); R0 = json.load(open("reports/hmcqu/results_r100.json"))["methods"]["fused"]; res["_zero_shot_label_free_fused"] = dict(patient=R0["patient_any_MI_auroc_mean_over_segments"], pooled=R0["pooled_auroc"])
json.dump(res, open("reports/hmcqu/fewshot.json", "w"), indent=1)
for k_, v_ in res.items():
    if not k_.startswith("_"):
        print(k_); [print("  m=%3d patient %.3f+-%.3f pooled %.3f+-%.3f" % (m, *d["patient"], *d["pooled"])) for m, d in v_.items()]
print({k_: v_ for k_, v_ in res.items() if k_.startswith("_")})
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"; COL = {"Label-free representation + logistic read-out": "#1baf7a", "Raw tracker features + logistic read-out": "#52514e", "Label-free scores only (2 numbers per segment)": "#6fd1ad", "EchoNet R(2+1)D (Ouyang), fine-tuned": "#2a78d6"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8)); fig.subplots_adjust(wspace=.22)
for ax, key, ttl in zip(axs, ("patient", "pooled"), ("Patient level (any MI)", "Segment level (pooled)")):
    for name, c in COL.items():
        xs = sorted(res[name]); mean = np.array([res[name][x][key][0] for x in xs]); sdv = np.array([res[name][x][key][1] for x in xs]); ax.plot(xs, mean, "-o", color=c, lw=2, ms=4, label=name); ax.fill_between(xs, mean - sdv, mean + sdv, color=c, alpha=.18, lw=0)
    ax.axhline(res["_zero_shot_EchoNet_EF"][key], color="#2a78d6", ls="--", lw=1.3); ax.axhline(res["_zero_shot_label_free_fused"][key], color="#1baf7a", ls="--", lw=1.3); ax.axhline(.5, color=MUTED, lw=1)
    ax.text(5.3, res["_zero_shot_EchoNet_EF"][key] + .006, "EchoNet zero-shot EF (0 labels)", color="#2a78d6", fontsize=8); ax.text(5.3, res["_zero_shot_label_free_fused"][key] + .006, "our label-free fused, zero-shot (0 labels)", color="#1baf7a", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 80, 128]); ax.set_xticklabels(["5", "10", "20", "40", "80", "~128"]); ax.set_xlabel("labelled recordings used for the read-out / fine-tuning"); ax.set_ylabel("AUROC (out-of-fold, mean ± sd of 3 repeats)"); ax.set_title(ttl, loc="left", fontsize=10.5, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=7.8, loc="lower right"); fig.suptitle("HMC-QU few-shot: label-free representation vs fine-tuned EchoNet (Ouyang) as the number of labels grows", x=0.06, ha="left", y=1.02, fontsize=12, fontweight="bold")
fig.savefig("reports/figures/fig13_hmcqu_fewshot.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig13_hmcqu_fewshot.pdf", bbox_inches="tight")
