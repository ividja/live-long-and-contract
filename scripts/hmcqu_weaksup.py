"""Weak regional supervision on top of the label-free contour-displacement representation, HMC-QU A4C and A2C. Usage: python -m scripts.hmcqu_weaksup
Representation per recording and arc-length sixth (label order; a-priori assignment as scripts.hmcqu_a2c_eval): the four template z-scores of the contour displacement profile (radial / normal-inward x absolute / shape-only; adult A4C template from 800 normal hearts) averaged over the sixth, + 2 global amplitude features (mean radial and normal-inward displacement), + sixth one-hot.
Read-outs trained with m = 5..80 labelled recordings (subsets / folds / repeats as scripts.hmcqu_fewshot_prep, out-of-fold predictions for all recordings, 3 repeats):
 CS contour + logistic, SEGMENT labels (C = 1); CM contour + multiple-instance read-out, PATIENT labels only (patient logit = smooth max over the six segment scores; segment scores read off for localisation); TS tracker segment features (100 dims) + logistic, segment labels (C = 0.05); TM the same with patient labels only (MIL);
 CTS contour + tracker features, segment labels (C = 0.05); E fine-tuned EchoNet (Ouyang) with segment labels (reports/hmcqu/*ouyang_fewshot.csv). References (0 labels): contour template z-score (headline variant), EchoNet zero-shot EF.
Metrics: regional-only AUROC (scores centred per recording), pooled segment AUROC, patient AUROC (mean over segments; MIL also its own smooth max). mean +- sd over repeats. Output reports/hmcqu/weaksup.json, reports/figures/fig15_weak_supervision.png|pdf"""
import json

import matplotlib
import matplotlib.ticker  # noqa: F401
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; DEV = "cuda"; tr = np.load("data/cache/contour_adult_train.npz")


def template(P, shape_only):
    X = P[np.isfinite(P).all(1)]; X = X / X.mean(1, keepdims=True) if shape_only else X; return gaussian_filter1d(np.median(X, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(X - np.median(X, 0)), 0), 2) + 1e-6


TPL = {(k, so): template(tr[k], so) for k in ("radial", "normal_in") for so in (False, True)}
sixth = lambda z: np.stack([z[:, np.minimum((np.linspace(0, 1, z.shape[1]) * 6).astype(int), 5) == j].mean(1) for j in range(6)], 1)


def contour_feats(P):  # dict radial / normal_in (n,120) -> (n,6,6) [4 z channels, 2 global]
    ch = []
    for k in ("radial", "normal_in"):
        for so in (False, True):
            mu, sd = TPL[(k, so)]; Q = P[k] / np.nanmean(P[k], 1, keepdims=True) if so else P[k]; ch.append(sixth((mu[None] - Q) / sd[None]))
    g = np.stack([np.nanmean(P["radial"], 1), np.nanmean(P["normal_in"], 1)], 1); g = -(g - g.mean(0)) / (g.std(0) + 1e-9); return np.concatenate([np.stack(ch, 2), np.repeat(g[:, None, :], 6, 1)], 2)


def assignment(cent, n):
    A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
    return A


def mil_fit(X, y_pat, steps=300):  # X (m,6,d) -> linear segment scorer, patient logit = smooth max over segments
    torch.manual_seed(0); Xt = torch.from_numpy(X.astype(np.float32)).to(DEV); yt = torch.from_numpy(y_pat.astype(np.float32)).to(DEV); w = torch.zeros(X.shape[2], device=DEV, requires_grad=True); opt = torch.optim.Adam([w], lr=0.05, weight_decay=1e-2)
    for _ in range(steps):
        s = Xt @ w; logit = torch.logsumexp(s, 1) - float(np.log(6)); loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt); opt.zero_grad(); loss.backward(); opt.step()
    return w.detach().cpu().numpy()


def run(view):
    if view == "a4c":
        f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; hm = np.load("data/cache/contour_hmcqu.npz"); P = {k: hm[k] for k in ("radial", "normal_in")}; F, cent = f["F"][ok], f["cent"][ok]
        fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]; Z = np.load("data/cache/hmcqu_fewshot_subsets.npz"); eco = pd.read_csv("reports/hmcqu/ouyang_fewshot.csv"); ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values
    else:
        f = np.load("data/cache/hmcqu_a2c_feats.npz", allow_pickle=True); ok = f["ok"]; assert ok.all(); L = f["labels"]; P = {k: f[k] for k in ("radial", "normal_in")}; F, cent = f["F"], f["cent"]
        fold = np.load("data/cache/hmcqu_a2c_raw112.npz", allow_pickle=True)["fold"]; Z = np.load("data/cache/hmcqu_a2c_fewshot_subsets.npz"); eco = pd.read_csv("reports/hmcqu/a2c_ouyang_fewshot.csv"); ef = pd.read_csv("reports/hmcqu/a2c_ouyang_zeroshot.csv").ef_pred.values
    n = len(L); S, B = Z["subsets"], Z["budgets"]; A1 = assignment(cent, n); y_pat = L.any(1); C6 = contour_feats(P); C6 = (C6 - C6.mean((0, 1))) / (C6.std((0, 1)) + 1e-9); oh = np.eye(6)[None].repeat(n, 0)
    Xc = np.concatenate([C6, oh], -1); Ft = F.reshape(n, 6, -1); Ft = (Ft - Ft.mean((0, 1))) / (Ft.std((0, 1)) + 1e-6); Ft = np.take_along_axis(Ft, A1[:, :, None], 1); Xt = np.concatenate([Ft, oh], -1); Xct = np.concatenate([C6, Ft, oh], -1)

    def metrics(Pm, lse=None):
        rel = Pm - Pm.mean(1, keepdims=True); d = dict(patient=auc(y_pat, Pm.mean(1)), pooled=auc(L.ravel(), Pm.ravel()), regional=auc(L.ravel(), rel.ravel()))
        if lse is not None:
            d["patient_lse"] = auc(y_pat, lse)
        return d
    res = {}; ref = {"template z-score (0 labels)": metrics(C6[:, :, 1] * 0 + (np.nan_to_num(C6[:, :, 3]))), "EchoNet zero-shot EF (0 labels)": dict(patient=auc(y_pat, -ef[:n]))}
    meths = {"contour + logistic, segment labels": ("seg", Xc, 1.0), "contour + MIL, patient labels only": ("mil", C6, None), "tracker features + logistic, segment labels": ("seg", Xt, 0.05), "tracker features + MIL, patient labels only": ("mil", Ft, None), "contour + tracker + logistic, segment labels": ("seg", Xct, 0.05)}
    for name, (kind, X, C) in meths.items():
        res[name] = {}
        for bi, m in enumerate(B):
            vals = []
            for r in range(S.shape[1]):
                Pm = np.zeros((n, 6)); lse = np.zeros(n)
                for k in range(5):
                    tri = S[bi, r, k, :m]; te = np.nonzero(fold == k)[0]
                    if kind == "seg":
                        clf = LogisticRegression(C=C, max_iter=3000).fit(X[tri].reshape(-1, X.shape[-1]), L[tri].ravel()); Pm[te] = clf.decision_function(X[te].reshape(-1, X.shape[-1])).reshape(len(te), 6)
                    else:
                        w = mil_fit(X[tri], y_pat[tri]); Pm[te] = X[te] @ w; lse[te] = np.log(np.exp(Pm[te]).sum(1))
                vals.append(metrics(Pm, lse if kind == "mil" else None))
            res[name][int(m)] = {k_: [round(float(np.nanmean([v[k_] for v in vals])), 3), round(float(np.nanstd([v[k_] for v in vals])), 3)] for k_ in vals[0]}
        print(view, name, {m: (res[name][m]["regional"][0], res[name][m]["patient"][0]) for m in res[name]}, flush=True)
    res["EchoNet (Ouyang) fine-tuned, segment labels"] = {}
    for m in B:
        vals = []
        for r in range(S.shape[1]):
            d = eco[(eco.m == m) & (eco.rep == r)].sort_values("idx"); vals.append(metrics(d[[f"seg{j}" for j in range(6)]].values))
        res["EchoNet (Ouyang) fine-tuned, segment labels"][int(m)] = {k_: [round(float(np.mean([v[k_] for v in vals])), 3), round(float(np.std([v[k_] for v in vals])), 3)] for k_ in vals[0]}
    print(view, "EchoNet", {m: (res["EchoNet (Ouyang) fine-tuned, segment labels"][m]["regional"][0], res["EchoNet (Ouyang) fine-tuned, segment labels"][m]["patient"][0]) for m in res["EchoNet (Ouyang) fine-tuned, segment labels"]}, flush=True)
    res["_references"] = {k: {kk: round(float(vv), 3) for kk, vv in v.items()} for k, v in ref.items()}; return res


import os  # noqa: E402
out = json.load(open("reports/hmcqu/weaksup.json")) if os.environ.get("REPLOT") else {v: run(v) for v in ("a4c", "a2c")}
if not os.environ.get("REPLOT"):
    json.dump(out, open("reports/hmcqu/weaksup.json", "w"), indent=1)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"; COL = {"contour + logistic, segment labels": "#0d7a55", "contour + MIL, patient labels only": "#6fd1ad", "tracker features + logistic, segment labels": "#52514e", "tracker features + MIL, patient labels only": "#a7a69f", "contour + tracker + logistic, segment labels": "#eb6834", "EchoNet (Ouyang) fine-tuned, segment labels": "#2a78d6"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, axs = plt.subplots(2, 3, figsize=(16, 8.4), sharex=True); fig.subplots_adjust(hspace=.3, wspace=.22)
for r_, view in enumerate(("a4c", "a2c")):
    for c_, (key, ttl) in enumerate((("regional", "Regional-only AUROC (localisation)"), ("pooled", "Pooled segment AUROC"), ("patient", "Patient AUROC (any MI)"))):
        ax = axs[r_, c_]
        for name, col in COL.items():
            d = out[view][name]; xs = sorted(d); mean = np.array([d[x][key][0] for x in xs]); sdv = np.array([d[x][key][1] for x in xs]); ax.plot(xs, mean, "o", color=col, lw=2, ms=3.5, label=name, ls="--" if "patient labels only" in name else "-"); ax.fill_between(xs, mean - sdv, mean + sdv, color=col, alpha=.12, lw=0)
        ref = out[view]["_references"]
        if key == "regional":
            ax.axhline(ref["template z-score (0 labels)"]["regional"], color="#0d7a55", ls=":", lw=1.4); ax.text(5.3, ref["template z-score (0 labels)"]["regional"] + .004, "contour template z-score, 0 labels", color="#0d7a55", fontsize=7.5)
        if key == "patient":
            ax.axhline(ref["EchoNet zero-shot EF (0 labels)"]["patient"], color="#2a78d6", ls=":", lw=1.4); ax.text(5.3, ref["EchoNet zero-shot EF (0 labels)"]["patient"] + .004, "EchoNet zero-shot EF, 0 labels", color="#2a78d6", fontsize=7.5)
        ax.axhline(.5, color=MUTED, lw=1); ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 80]); ax.set_xticklabels(["5", "10", "20", "40", "80"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_title(f"{'A4C' if view == 'a4c' else 'A2C'}: {ttl}", loc="left", fontsize=9.5, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
        if r_ == 1:
            ax.set_xlabel("labelled recordings")
axs[0, 0].legend(frameon=False, fontsize=7.4, loc="lower right"); fig.suptitle("Weak regional supervision on HMC-QU: segment labels vs patient-level labels only, contour-displacement representation vs tracker features vs fine-tuned EchoNet", x=0.06, ha="left", y=0.97, fontsize=11.5, fontweight="bold")
fig.savefig("reports/figures/fig15_weak_supervision.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig15_weak_supervision.pdf", bbox_inches="tight")
