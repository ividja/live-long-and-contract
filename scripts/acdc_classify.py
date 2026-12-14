"""ACDC five-group classification with matched controls (reports/improve2/PREREG_ROUND7.md). Usage: python -m scripts.acdc_classify dev        (CV on the 100 TRAIN patients)
Feature sets: F0 tracked cavity ratio (EF-equivalent); F1 + simple geometry; F2 + tracker strain; F3 + Noether heads [ours]; F4 + Penrose circuit latent [ours, shared circuit trained label-free on the training slices]; F5 = F2 + outer field; F6 = F4 + outer field.
L2 multinomial logistic regression (C = 0.3), standardised; patient-level stratified 5-fold CV x 5 repeats; out-of-fold probabilities averaged over repeats. Metrics: macro one-vs-rest AUROC, balanced accuracy, pairwise AUROCs;
paired bootstrap over patients for macro-AUROC differences. Output reports/improve2/round7_acdc_dev.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p2_circuits import DEV, STEPS, Std, patient_split, train  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

TAG = os.environ.get("TPN_ACDC_TAG", "")
GROUPS = ["NOR", "MINF", "DCM", "HCM", "RV"]


def circuit_latent(traj_fit, key_fit, traj_all, seed=0):
    fit, inner = patient_split(key_fit, np.arange(len(traj_fit)), 0.2, np.random.default_rng(seed + 100)); std = Std(traj_fit[fit]); T_ = lambda a: torch.from_numpy(std(a)).float().to(DEV)
    torch.manual_seed(seed); m = make_model("shared", 6, f=4).to(DEV); train(m, T_(traj_fit[fit]), T_(traj_fit[inner]), STEPS)
    with torch.no_grad():
        q = m(T_(traj_all))[1].cpu().numpy()
    return np.concatenate([q.mean(1), q.min(1), q.max(1)], 1)


def patient_table(F, traj_lat=None):
    df = pd.DataFrame(F["X"], columns=[str(s) for s in F["names"]]); df["patient"] = F["patient"]; df["group"] = F["group"]
    if traj_lat is not None:
        for j in range(traj_lat.shape[1]):
            df[f"circ_{j}"] = traj_lat[:, j]
    return df.groupby("patient").agg({**{c: "mean" for c in df.columns if c not in ("patient", "group")}, "group": "first"})


def feature_sets(cols):
    g = lambda p: [c for c in cols if c.startswith(p)]; F0 = ["geom_cav_ratio"]; F1 = F0 + [c for c in g("geom_") if c != "geom_cav_ratio"]; F2 = F1 + g("strain_"); F3 = F2 + g("heads_"); F4 = F3 + g("circ_")
    return {"F0 EF-equivalent (tracked cavity ratio)": F0, "F1 + simple geometry [not ours]": F1, "F2 + tracker strain [not ours]": F2, "F3 + Noether heads [OURS]": F3, "F4 + Penrose circuit [OURS]": F4, "F5 = F2 + outer field": F2 + g("outer_"), "F6 = F4 + outer field": F4 + g("outer_")}


def cv_probs(X, y, seeds=5):
    P = np.zeros((len(y), len(GROUPS)))
    for rep in range(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(X[tr], y[tr]); P[te] += m.predict_proba(X[te])
    return P / seeds


def metrics(P, y):
    macro = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(5))); bacc = balanced_accuracy_score(y, P.argmax(1)); pw = {}
    for a, b, nm in ((3, 0, "HCM_vs_NOR"), (1, 2, "MINF_vs_DCM"), (4, 0, "RV_vs_NOR")):
        s = (y == a) | (y == b); pw[nm] = roc_auc_score(y[s] == a, P[s, a] / (P[s, a] + P[s, b] + 1e-9))
    pw["NOR_vs_others"] = roc_auc_score(y != 0, 1 - P[:, 0]); return macro, bacc, pw


def main():
    F = dict(np.load(f"data/cache/acdc_feats{TAG}_train.npz")); lat = circuit_latent(F["traj"], F["patient"], F["traj"]); T = patient_table(F, lat); y = np.array([GROUPS.index(g) for g in T["group"]]); cols = list(T.columns.drop("group")); sets = feature_sets(cols); rows = []; Ps = {}
    print("patients", len(T), "features", len(cols), dict(zip(GROUPS, np.bincount(y))))
    for nm, c in sets.items():
        P = cv_probs(T[c].values.astype(np.float64), y); Ps[nm] = P; macro, bacc, pw = metrics(P, y); rows.append(dict(features=nm, n_features=len(c), macro_auroc=round(macro, 3), balanced_acc=round(bacc, 3), **{k: round(v, 3) for k, v in pw.items()}))
    rng = np.random.default_rng(0); BI = [rng.choice(len(y), len(y)) for _ in range(1000)]; names = list(sets)
    def paired(a, b):
        d = [roc_auc_score(y[j], Ps[names[a]][j], multi_class="ovr", average="macro", labels=list(range(5))) - roc_auc_score(y[j], Ps[names[b]][j], multi_class="ovr", average="macro", labels=list(range(5))) for j in BI if len(np.unique(y[j])) == 5]
        return f"{np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
    df = pd.DataFrame(rows); df.to_csv(f"reports/improve2/round7_acdc_dev{TAG}.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 50); print(df.to_string(index=False))
    for a, b, nm in ((3, 2, "F3 (heads) - F2"), (4, 2, "F4 (heads + circuit) - F2"), (4, 3, "F4 - F3"), (5, 2, "F5 (outer) - F2"), (6, 4, "F6 (outer) - F4"), (2, 0, "F2 - F0 (everything not ours vs EF-equivalent)")):
        print("paired macro-AUROC", nm, paired(a, b))


if __name__ == "__main__":
    main()
