"""S1-on-S2: EF-supervised readout (ridge, alpha by group-CV inside TRAIN) on features of the label-trained tracker; TRAIN windows = labelled ED->ES cycles (human ED outline), VAL windows = the FULLY AUTOMATIC beat windows
from scripts.improve_s2_auto (predicted outline), score = -predicted EF, median over beats. Usage: python -m scripts.improve_s2_readout TRACKER SEGRUN. Appends to reports/improve2/s2_readout.csv"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

trk, seg = sys.argv[1:3]; tr = np.load(f"data/cache/s2train_{trk}.npz", allow_pickle=True); va = np.load(f"data/cache/s2auto_{trk}_{seg}.npz")


def X_of(f, cav_end, kind):
    f = f.astype(np.float32)
    if kind == "cav_end":
        return cav_end[:, None]
    return np.concatenate([cav_end[:, None], f[:, :, -1].reshape(len(f), -1), f.min(2).reshape(len(f), -1), f.mean(2).reshape(len(f), -1)], 1)


ef = va["ef"]; n = len(ef); vid = va["video"]; k = (ef < 40) | (ef >= 50); rows = []
for kind in ("cav_end", "summary"):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))).fit(X_of(tr["feats"], tr["cav"][:, -1], kind), tr["ef"]); p = m.predict(X_of(va["feats"], va["cavr"], kind))
    med = np.array([np.median(p[vid == i]) if (vid == i).any() else np.nan for i in range(n)]); ok = ~np.isnan(med); au = lambda ii: roc_auc_score(ef[ii & k & ok] < 40, -med[ii & k & ok]); idx = np.arange(n)
    r = dict(tracker=trk, seg=seg, readout=kind, auroc_dev=round(au(idx % 2 == 0), 3), auroc_check=round(au(idx % 2 == 1), 3), auroc_full=round(au(idx >= 0), 3), val_mae=round(float(np.abs(med[ok] - ef[ok]).mean()), 2)); rows.append(r); print(r)
pd.DataFrame(rows).to_csv("reports/improve2/s2_readout.csv", mode="a", header=not os.path.exists("reports/improve2/s2_readout.csv"), index=False)
