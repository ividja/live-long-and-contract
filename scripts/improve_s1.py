"""Improvement S1 (SUPERVISED track): readout trained WITH EF labels on our tracker's features. Adult A4C: train on the 2,500 cached training videos (features from the frozen refined tracker with the
human ED outline: per-segment [log det J, strain u, strain v, cavity-wedge area change] over 25 frames + tracked cavity-area curve), evaluate on adult VAL halves (even = dev, odd = check). Hyper-parameters
chosen by 5-fold CV INSIDE the training set only. Score = -predicted EF. TEST untouched. Output reports/improve2/s1_results.csv"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

tr = dict(np.load("data/cache/feats_adultW_train.npz", allow_pickle=True)); va = dict(np.load("data/cache/feats_adultW_val.npz", allow_pickle=True))


def X_of(d, kind):
    cav = d["cav"]; f = d["feats"]
    if kind == "cav_curve":
        return cav
    if kind == "cav_end":
        return cav[:, -1:]
    if kind == "wedge_curves":  # cavity-wedge area change channel only (6 segments x 25) + cavity curve
        return np.concatenate([cav, f[..., 3].reshape(len(f), -1)], 1)
    if kind == "all":
        return np.concatenate([cav, f.reshape(len(f), -1)], 1)
    if kind == "all_summary":  # curve ends + minima per segment/channel (compact)
        return np.concatenate([cav[:, [-1, 12]], f[:, :, -1].reshape(len(f), -1), f.min(2).reshape(len(f), -1), f.mean(2).reshape(len(f), -1)], 1)


def auroc(ef, s):
    k = (ef < 40) | (ef >= 50); return float(roc_auc_score(ef[k] < 40, s[k]))


def boot(ef, s, rng, n=500):
    k = np.nonzero((ef < 40) | (ef >= 50))[0]; y = ef < 40; v = [roc_auc_score(y[j], s[j]) for j in (rng.choice(k, len(k)) for _ in range(n)) if y[j].min() != y[j].max()]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


models = {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))),
          "gbm": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)}
rows = []; rng = np.random.default_rng(0); halves = {"dev": np.arange(0, len(va["ef"]), 2), "check": np.arange(1, len(va["ef"]), 2), "full": np.arange(len(va["ef"]))}
for kind in ("cav_end", "cav_curve", "wedge_curves", "all_summary", "all"):
    Xtr, Xva = X_of(tr, kind), X_of(va, kind)
    for mn, mk in models.items():
        cvp = cross_val_predict(mk(), Xtr, tr["ef"], groups=tr["key"], cv=GroupKFold(5)); m = mk().fit(Xtr, tr["ef"]); p = m.predict(Xva)
        r = dict(features=kind, model=mn, train_cv_mae=round(float(np.abs(cvp - tr["ef"]).mean()), 2), train_cv_auroc=round(auroc(tr["ef"], -cvp), 3), val_mae=round(float(np.abs(p - va["ef"]).mean()), 2))
        for h, ii in halves.items():
            r[h] = round(auroc(va["ef"][ii], -p[ii]), 3)
        lo, hi = boot(va["ef"], -p, rng); r["full_lo"], r["full_hi"] = round(lo, 3), round(hi, 3); rows.append(r); print(r, flush=True)
for name, s in (("tracker-only cavity ratio (no labels)", va["cav"][:, -1]),):
    print(name, {h: round(auroc(va["ef"][ii], s[ii]), 3) for h, ii in halves.items()})
pd.DataFrame(rows).to_csv("reports/improve2/s1_results.csv", index=False)
