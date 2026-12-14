"""ACDC: OUR parts on the OUTER ring vs the simple outer-field features (exploratory follow-up to PREREG_ROUND7.md). Usage: python -m scripts.acdc_classify_outer
Control = F5 (F2 + simple outer-field statistics). Ours-outer = frozen PSAX ring heads on the outer-ring footprints (12 summaries) and a Penrose circuit (shared, label-free, trained on the training slices' outer-ring sector trajectories; 12 latent summaries).
Same classifier and CV as scripts/acdc_classify.py but 10 repeats. Output reports/improve2/round7_acdc_outer.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.acdc_classify import TAG, GROUPS, circuit_latent, cv_probs, feature_sets, metrics, patient_table  # noqa: E402

F = dict(np.load(f"data/cache/acdc_feats{TAG}_train.npz")); O = dict(np.load(f"data/cache/acdc_outer{TAG}_train.npz")); assert (F["patient"] == O["patient"]).all()
lat_in = circuit_latent(F["traj"], F["patient"], F["traj"]); lat_out = circuit_latent(O["traj"], O["patient"], O["traj"]); T = patient_table(F, lat_in)
ex = pd.DataFrame(np.hstack([O["heads"], lat_out]), columns=[f"oh_{j}" for j in range(O["heads"].shape[1])] + [f"oc_{j}" for j in range(lat_out.shape[1])]); ex["patient"] = O["patient"]; ex = ex.groupby("patient").mean(); T = T.join(ex)
y = np.array([GROUPS.index(g) for g in T["group"]]); cols = list(T.columns.drop("group")); S = feature_sets([c for c in cols if not c.startswith(("oh_", "oc_"))]); F2 = S["F2 + tracker strain [not ours]"]; F5 = S["F5 = F2 + outer field"]
g = lambda p: [c for c in cols if c.startswith(p)]
sets = {"F2": F2, "F5 = F2 + simple outer field (control)": F5, "F2 + OUR outer heads": F2 + g("oh_"), "F2 + OUR outer heads + circuit": F2 + g("oh_") + g("oc_"), "F5 + OUR outer heads": F5 + g("oh_"), "F5 + OUR outer heads + circuit": F5 + g("oh_") + g("oc_"),
        "F2 + OUR inner heads + circuit + OUR outer heads + circuit": F2 + g("heads_") + g("circ_") + g("oh_") + g("oc_"), "OUR parts only (inner + outer heads + circuits)": g("heads_") + g("circ_") + g("oh_") + g("oc_")}
Ps, rows = {}, []; rng = np.random.default_rng(2); BI = [rng.choice(len(y), len(y)) for _ in range(1000)]; mac = lambda P, j: roc_auc_score(y[j], P[j], multi_class="ovr", average="macro", labels=list(range(5)))
for nm, c in sets.items():
    P = cv_probs(T[c].values.astype(np.float64), y, seeds=10); Ps[nm] = P; m, b, pw = metrics(P, y); rows.append(dict(features=nm, n_features=len(c), macro_auroc=round(m, 3), balanced_acc=round(b, 3), **{k: round(v, 3) for k, v in pw.items()}))
df = pd.DataFrame(rows); df.to_csv(f"reports/improve2/round7_acdc_outer{TAG}.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); print(df.to_string(index=False))
def paired(a, b):
    d = [mac(Ps[a], j) - mac(Ps[b], j) for j in BI if len(np.unique(y[j])) == 5]; return "%+.3f [%+.3f, %+.3f]" % (np.mean(d), *np.percentile(d, [2.5, 97.5]))
ctrl = "F5 = F2 + simple outer field (control)"
for nm in ("F5 + OUR outer heads", "F5 + OUR outer heads + circuit"):
    print("paired macro AUROC", nm, "minus control F5:", paired(nm, ctrl))
for nm in ("F2 + OUR outer heads", "F2 + OUR outer heads + circuit"):
    print("paired macro AUROC", nm, "minus F2:", paired(nm, "F2"), "| minus control F5:", paired(nm, ctrl))
