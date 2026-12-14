"""ACDC TEST (50 patients), frozen configurations (reports/improve2/TEST_FREEZE_ACDC.md). Needs TPN_ALLOW_TEST=1. Usage: python -m scripts.acdc_classify_test
Fits on the 100 TRAIN patients, scores the 50 TEST patients once. Output reports/improve2/acdc_test_results.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.acdc_classify import TAG, GROUPS, circuit_latent, feature_sets, patient_table  # noqa: E402

assert os.environ.get("TPN_ALLOW_TEST") == "1"
Ftr, Fte = dict(np.load(f"data/cache/acdc_feats{TAG}_train.npz")), dict(np.load(f"data/cache/acdc_feats{TAG}_test.npz")); Otr, Ote = dict(np.load(f"data/cache/acdc_outer{TAG}_train.npz")), dict(np.load(f"data/cache/acdc_outer{TAG}_test.npz"))
def tables(F, O, latin, latout):
    T = patient_table(F, latin); ex = pd.DataFrame(np.hstack([O["heads"], latout]), columns=[f"oh_{j}" for j in range(O["heads"].shape[1])] + [f"oc_{j}" for j in range(latout.shape[1])]); ex["patient"] = O["patient"]; return T.join(ex.groupby("patient").mean())
ntr = len(Ftr["traj"]); both_in = np.concatenate([Ftr["traj"], Fte["traj"]]); both_out = np.concatenate([Otr["traj"], Ote["traj"]]); key_tr = Ftr["patient"]
lat_in = circuit_latent(Ftr["traj"], key_tr, both_in); lat_out = circuit_latent(Otr["traj"], Otr["patient"], both_out)  # circuits fitted on TRAIN slices only
Ttr, Tte = tables(Ftr, Otr, lat_in[:ntr], lat_out[:ntr]), tables(Fte, Ote, lat_in[ntr:], lat_out[ntr:]); ytr = np.array([GROUPS.index(g) for g in Ttr["group"]]); yte = np.array([GROUPS.index(g) for g in Tte["group"]]); cols = list(Ttr.columns.drop("group"))
S = feature_sets([c for c in cols if not c.startswith(("oh_", "oc_"))]); g = lambda p: [c for c in cols if c.startswith(p)]; F2 = S["F2 + tracker strain [not ours]"]; F5 = S["F5 = F2 + outer field"]
sets = {**{k: v for k, v in S.items() if not k.startswith("F6")}, "F2 + OUR outer heads + circuit": F2 + g("oh_") + g("oc_"), "F5 + OUR outer heads + circuit": F5 + g("oh_") + g("oc_"), "OUR parts only (inner + outer heads + circuits)": g("heads_") + g("circ_") + g("oh_") + g("oc_")}
def fit_pred(c, Xtr, Xte):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(Xtr, ytr); return m.predict_proba(Xte)
def metr(P, y):
    macro = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(5))); pw = {}
    for a, b, nm in ((3, 0, "HCM_vs_NOR"), (1, 2, "MINF_vs_DCM"), (4, 0, "RV_vs_NOR")):
        s = (y == a) | (y == b); pw[nm] = roc_auc_score(y[s] == a, P[s, a] / (P[s, a] + P[s, b] + 1e-9))
    pw["NOR_vs_others"] = roc_auc_score(y != 0, 1 - P[:, 0]); return macro, balanced_accuracy_score(y, P.argmax(1)), accuracy_score(y, P.argmax(1)), pw
rng = np.random.default_rng(0); BI = [rng.choice(len(yte), len(yte)) for _ in range(2000)]; Ps = {}; rows = []
for nm, c in sets.items():
    P = fit_pred(c, Ttr[c].values.astype(np.float64), Tte[c].values.astype(np.float64)); Ps[nm] = P; macro, bacc, acc, pw = metr(P, yte)
    bs = [roc_auc_score(yte[j], P[j], multi_class="ovr", average="macro", labels=list(range(5))) for j in BI if len(np.unique(yte[j])) == 5]
    rows.append(dict(features=nm, n_features=len(c), macro_auroc=round(macro, 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), balanced_acc=round(bacc, 3), accuracy=round(acc, 3), **{k: round(v, 3) for k, v in pw.items()}))
# reference: true EF from the human 3D masks (labelled-mask-derived)
ef_tr = pd.Series(Ftr["ef"], index=Ftr["patient"]).groupby(level=0).first().loc[Ttr.index].values[:, None]; ef_te = pd.Series(Fte["ef"], index=Fte["patient"]).groupby(level=0).first().loc[Tte.index].values[:, None]
P = fit_pred(None, ef_tr, ef_te); macro, bacc, acc, pw = metr(P, yte); rows.append(dict(features="[reference] TRUE EF from human 3D masks only", n_features=1, macro_auroc=round(macro, 3), balanced_acc=round(bacc, 3), accuracy=round(acc, 3), **{k: round(v, 3) for k, v in pw.items()}))
df = pd.DataFrame(rows); df.to_csv(f"reports/improve2/acdc_test_results{TAG}.csv", index=False); pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 55); print(df.to_string(index=False))
def paired(a, b):
    d = [roc_auc_score(yte[j], Ps[a][j], multi_class="ovr", average="macro", labels=list(range(5))) - roc_auc_score(yte[j], Ps[b][j], multi_class="ovr", average="macro", labels=list(range(5))) for j in BI if len(np.unique(yte[j])) == 5]; return "%+.3f [%+.3f, %+.3f]" % (np.mean(d), *np.percentile(d, [2.5, 97.5]))
for a, b in (("F2 + OUR outer heads + circuit", "F2 + tracker strain [not ours]"), ("F5 + OUR outer heads + circuit", "F5 = F2 + outer field"), ("F2 + OUR outer heads + circuit", "F5 = F2 + outer field"), ("F3 + Noether heads [OURS]", "F2 + tracker strain [not ours]"), ("F5 = F2 + outer field", "F2 + tracker strain [not ours]")):
    print("paired macro AUROC", a, "minus", b, ":", paired(a, b))
