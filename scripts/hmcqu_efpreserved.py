"""HMC-QU, recordings with preserved EF: can the methods still detect MI when a global EF score cannot? Usage: python -m scripts.hmcqu_efpreserved
Subset = recordings whose zero-shot EchoNet (Ouyang) predicted EF is >= 50% (selected by the model output, not by the labels). Compared on this subset: patient-level AUROC (any MI), pooled segment AUROC, and the REGIONAL pooled segment AUROC (each recording's scores centred on its own mean over the 6 segments).
Methods: ours label-free (adult zero-shot; HMC-QU-normals-trained, cross-validated), tracker strain baseline, supervised logistic regression on tracker features (CV), fine-tuned EchoNet R(2+1)D (CV), zero-shot EchoNet EF. 95% CI by bootstrap over recordings. Output reports/hmcqu/ef_preserved.json, reports/figures/fig12_hmcqu_ef_preserved.png|pdf"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

Z = np.load("reports/hmcqu/scores_r100.npz", allow_pickle=True); L = Z["labels"]; ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; n = len(L); rng = np.random.default_rng(0)
M = {"Label-free fused, adult-trained (zero-shot)": Z["fused"], "Tracker strain baseline": Z["strain_baseline"], "Supervised logreg on tracker features (CV)": Z["supervised_logreg_cv"], "EchoNet R(2+1)D (Ouyang), fine-tuned (CV)": Z["ouyang_finetuned_cv"], "EchoNet R(2+1)D (Ouyang), zero-shot EF": Z["ouyang_zeroshot_EF_global"]}
if Path("reports/hmcqu/domain_scores.npz").exists():
    D = np.load("reports/hmcqu/domain_scores.npz"); M["Label-free fused, trained on HMC-QU non-MI (CV)"] = D["HMC-QU-normals: fused (heads + circuits retrained)"]
auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan


def metrics(S, idx):
    Sd = S[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); return dict(patient=auc(Ld.any(1), Sd.mean(1)), pooled=auc(Ld.ravel(), Sd.ravel()), regional=auc(Ld.ravel(), rel.ravel()))


def ci(S, idx, B=300):
    v = []
    for _ in range(B):
        j = rng.choice(idx, len(idx)); m = metrics(S, j); v.append([m["patient"], m["pooled"], m["regional"]])
    return np.nanpercentile(np.array(v), [2.5, 97.5], axis=0).T.round(3).tolist()


sub = np.nonzero(ef >= 50)[0]; allr = np.arange(n); res = dict(n_subset=int(len(sub)), n_MI_in_subset=int(L[sub].any(1).sum()), n_nonMI_in_subset=int((~L[sub].any(1)).sum()), methods={})
print("subset: predicted EF >= 50:", len(sub), "recordings;", res["n_MI_in_subset"], "with MI,", res["n_nonMI_in_subset"], "without")
for name, S in M.items():
    a, s = metrics(S, allr), metrics(S, sub); res["methods"][name] = dict(all=a, ef_preserved=s, ef_preserved_ci=ci(S, sub)); print(f"{name:52s} all: patient {a['patient']:.2f} pooled {a['pooled']:.2f} regional {a['regional']:.2f} | EF>=50: patient {s['patient']:.2f} pooled {s['pooled']:.2f} regional {s['regional']:.2f}   CI(patient,pooled,regional) {res['methods'][name]['ef_preserved_ci']}")
json.dump(res, open("reports/hmcqu/ef_preserved.json", "w"), indent=1)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"; COL = ["#1baf7a", "#52514e", "#8fb8ea", "#2a78d6", "#2a78d6", "#6fd1ad"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
names = list(res["methods"]); order = ["Label-free fused, adult-trained (zero-shot)"] + (["Label-free fused, trained on HMC-QU non-MI (CV)"] if "Label-free fused, trained on HMC-QU non-MI (CV)" in names else []) + ["Tracker strain baseline", "Supervised logreg on tracker features (CV)", "EchoNet R(2+1)D (Ouyang), fine-tuned (CV)", "EchoNet R(2+1)D (Ouyang), zero-shot EF"]
cm = {"Label-free fused, adult-trained (zero-shot)": "#1baf7a", "Label-free fused, trained on HMC-QU non-MI (CV)": "#6fd1ad", "Tracker strain baseline": "#52514e", "Supervised logreg on tracker features (CV)": "#8fb8ea", "EchoNet R(2+1)D (Ouyang), fine-tuned (CV)": "#2a78d6", "EchoNet R(2+1)D (Ouyang), zero-shot EF": "#2a78d6"}
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True); fig.subplots_adjust(wspace=.08)
for ax, (key, ttl, ix) in zip(axs, (("patient", "Patient level (any MI)", 0), ("pooled", "Segment level (pooled)", 1), ("regional", "Regional only (within-recording centred)", 2))):
    for i, nme in enumerate(order):
        m = res["methods"][nme]; v = m["ef_preserved"][key]; lo, hi = m["ef_preserved_ci"][ix]; ax.barh(i, v, color=cm[nme], height=.62, hatch="//" if "zero-shot EF" in nme else None, edgecolor=SURF); ax.plot([lo, hi], [i, i], color=INK, lw=1.2); ax.text(1.02, i, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
    ax.axvline(.5, color=MUTED, lw=1); ax.set_xlim(.3, 1.1); ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold"); ax.set_xlabel("AUROC (95% CI)"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order, fontsize=8); axs[0].set_ylim(len(order) - .4, -.6)
fig.suptitle(f"HMC-QU recordings with preserved EF (zero-shot EchoNet EF >= 50%: {res['n_subset']} recordings, {res['n_MI_in_subset']} with MI): where a global EF score is weak", x=0.06, ha="left", y=1.04, fontsize=11.5, fontweight="bold")
fig.savefig("reports/figures/fig12_hmcqu_ef_preserved.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig12_hmcqu_ef_preserved.pdf", bbox_inches="tight")
