"""Source x target matrix, OUR method. Usage: TPN_ALLOW_TEST=1 python -m scripts.matrix_ours SOURCE       SOURCE: adult | ped_a4c | ped_psax | camus | acdc
Trackers trained on SOURCE (ES-outline supervised `sup` and EF-only `weak`: adult trkS_sup / trkW_all; others tgt_{SOURCE}_sup / _weak), EF ridge readouts fitted on SOURCE's training windows (labelled ED->ES cycles, human ED outline):
 supervised-level = readout over BOTH trackers' summary features, weakly supervised = readout over the EF-only tracker; readouts only when source and target are in the same view family (A4C: adult, ped_a4c, camus; short-axis: ped_psax, acdc),
 otherwise the tracked cavity ratio of the respective tracker (cross-family cells, flagged). Every target window uses the target's HUMAN ED outline (so the comparison isolates how well motion estimation and the readout transfer; the supervised models need no outline).
Scored on the TEST split of ALL five datasets (EF<40 vs >=50; ACDC: mean over a patient's mid slices, EF from the human 3D masks). Output reports/phase4/matrix/ours_{SOURCE}_{TARGET}.csv and reports/phase4/matrix/ours_{SOURCE}_auroc.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.final_ours_source import summ, tracker  # noqa: E402
from scripts.final_ours_target import feats  # noqa: E402
from scripts.train_baseline import load  # noqa: E402

assert os.environ.get("TPN_ALLOW_TEST") == "1"
FAMILY = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "camus2": "a4c", "ped_psax": "sax", "acdc": "sax"}; TRACKERS = {"adult": ("trkS_sup", "trkW_all")}; [TRACKERS.__setitem__(d, (f"tgt_{d}_sup", f"tgt_{d}_weak")) for d in ("ped_a4c", "ped_psax", "camus", "acdc")]
ROOT = "data/EchoNet/raw/EchoNet-Dynamic"


def get(ds, split):
    if split == "train":
        if ds == "camus2":  # CAMUS apical two-chamber (extra target; same patients and EF labels as camus)
            z = dict(np.load("data/cache/camus_train_2ch.npz", allow_pickle=True)); return z["cycle"], z["ed"], z["ef"].astype(float), np.array([str(p) for p in z["names"]])
        if ds == "adult":
            d = load({"data_seed": 0, "data_root": ROOT}, "TRAIN", 2500)
        elif ds == "camus":
            d = load({"dataset": "camus"}, "TRAIN", 400)
        elif ds == "acdc":
            d = load({"dataset": "acdc"}, "TRAIN", 0)
        else:
            d = load({"dataset": ds, "data_seed": 0, "data_root": ""}, "TRAIN", 3100)
        return d["cycle"], d["ed"], d["ef"].astype(float), (np.array([str(p) for p in d["patient"]]) if "patient" in d else np.arange(len(d["ef"])).astype(str))
    if ds == "adult":
        d = load({"data_seed": 0, "data_root": ROOT}, "TEST", 1300); return d["cycle"], d["ed"], d["ef"].astype(float), np.arange(len(d["ef"])).astype(str)
    f = {"ped_a4c": "data/cache/ped_a4c_test_all.npz", "ped_psax": "data/cache/ped_psax_TEST_1000_s0.npz", "camus": "data/cache/camus_test_4ch.npz", "camus2": "data/cache/camus_test_2ch.npz", "acdc": "data/cache/acdc_test_sax.npz"}[ds]; z = dict(np.load(f, allow_pickle=True))
    return z["cycle"], z["ed"], z["ef"].astype(float), (np.array([str(p) for p in z["patient"]]) if "patient" in z else np.arange(len(z["ef"])).astype(str))


def window_table(models, cyc, ed, family, n=None):
    out = []
    for i in range(len(ed) if n is None else n):
        if ed[i].sum() < 50:
            out.append(None); continue
        out.append([feats(m, cyc[i].astype(np.float32), ed[i], family == "sax") for m in models])
    return out


def main(src):
    sup_t, weak_t = (tracker(n) for n in TRACKERS[src]); cyc, ed, ef, _ = get(src, "train"); fam = FAMILY[src]; W = window_table([sup_t, weak_t], cyc, ed, fam); ok = [w is not None for w in W]
    X1 = np.stack([summ(*w[0]) for w in W if w is not None]); X2 = np.stack([summ(*w[1]) for w in W if w is not None]); efT = ef[ok]
    fit = lambda X: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 14))).fit(X, efT); rd_both, rd_weak = fit(np.hstack([X1, X2])), fit(X2); rows = []; rng = np.random.default_rng(0)
    for tgt in ("adult", "ped_a4c", "ped_psax", "camus", "acdc"):
        cy, em, e, grp = get(tgt, "test"); same = FAMILY[tgt] == fam; Wt = window_table([sup_t, weak_t], cy, em, FAMILY[tgt]); res = []
        for w in Wt:
            if w is None:
                res.append((np.nan,) * 4); continue
            (fS, rS), (fW, rW) = w; res.append((float(-rd_both.predict(np.hstack([summ(fS, rS), summ(fW, rW)])[None])[0]) if same else rS, float(-rd_weak.predict(summ(fW, rW)[None])[0]) if same else rW, rS, rW))
        d = pd.DataFrame(res, columns=["supervised_level", "weak", "ratio_sup_tracker", "ratio_weak_tracker"]); d["ef"] = e; d["group"] = grp
        if tgt == "acdc":
            d = d.groupby("group").mean(numeric_only=True).reset_index()
        d.to_csv(f"reports/phase4/matrix/ours_{src}_{tgt}.csv", index=False); k = ((d.ef < 40) | (d.ef >= 50)).values; y = (d.ef < 40).values
        for col in ("supervised_level", "weak", "ratio_sup_tracker", "ratio_weak_tracker"):
            s = d[col].values.astype(float); okk = k & ~np.isnan(s); g = d["group"].values; ug = np.unique(g[okk]); bs = []
            for _ in range(500):
                gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((g == q) & okk)[0] for q in gg])
                if len(j) and y[j].min() != y[j].max():
                    bs.append(roc_auc_score(y[j], s[j]))
            rows.append(dict(source=src, target=tgt, method=col, auroc=round(roc_auc_score(y[okk], s[okk]), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), n=int(okk.sum()), n_abn=int(y[okk].sum()), readout=bool(same and col in ("supervised_level", "weak"))))
        print(src, "->", tgt, {r["method"]: r["auroc"] for r in rows if r["target"] == tgt}, flush=True)
    pd.DataFrame(rows).to_csv(f"reports/phase4/matrix/ours_{src}_auroc.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
