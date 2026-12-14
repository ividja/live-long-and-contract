"""EchoNet-LVH numbers for the extension figure, VAL and TEST, with bootstrap sd over videos: (i) image-based wall estimate (septal steepest-drop and posterior argmax, normals-only density fitted on TRAIN normals) and (ii) EchoCLIP zero-shot (severe-LVH minus normal-thickness prompt contrast) for LVH (IVSd >= 1.3 vs <= 1.0 cm) and severe LVH (>= 1.5 vs <= 1.0). Output paper/tables/lvh_numbers.json. Usage: .venv/bin/python -m scripts.lvh_fig_numbers"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as A

from scripts.lvh_est import e_argmax, e_steep

Z = np.load("reports/phase3/lvh/profiles.npz"); m = pd.read_csv("reports/phase3/lvh/profiles_meta.csv"); m["est_sept"] = e_steep(Z["sept"]); m["est_post"] = e_argmax(Z["post"]); ec = np.load("reports/phase3/lvh/echoclip.npz"); S = pd.DataFrame(ec["S"], index=ec["names"]).reindex(m.name); m["eclip"] = (S[0] - S[3]).values
D_, S_ = m.LVIDd, m.LVIDs; m["EFt"] = (7 * D_ ** 3 / (2.4 + D_) - 7 * S_ ** 3 / (2.4 + S_)) / (7 * D_ ** 3 / (2.4 + D_)) * 100; tr = m[(m.split == "train") & (m.IVSd <= 1.1) & (m.LVPWd <= 1.1) & (m.EFt >= 50)]
X = tr[["est_sept"]].dropna().values; mu, sd = X.mean(0), X.std(0) + 1e-9; rng = np.random.default_rng(0); out = {}
for sp in ("val", "test"):
    T = m[m.split == sp].reset_index(drop=True); est = np.abs((T[["est_sept"]].values - mu) / sd)[:, 0]
    for kind, thr in (("LVH", 1.3), ("severe", 1.5)):
        pos = (T.IVSd >= thr).values; neg = (T.IVSd <= 1.0).values; k = pos | neg
        for name, sc in (("wall", est), ("echoclip", T.eclip.values)):
            ok = k & ~np.isnan(sc); y = pos[ok]; s = sc[ok]; a = A(y, s); b = []
            for _ in range(500):
                j = rng.integers(0, len(y), len(y))
                if 0 < y[j].sum() < len(y):
                    b.append(A(y[j], s[j]))
            out[f"{name}|{kind}|{sp}"] = dict(auroc=float(a), sd=float(np.std(b)), n_pos=int(y.sum()), n=int(len(y)))
json.dump(out, open("paper/tables/lvh_numbers.json", "w"), indent=1)
for k, v in out.items():
    print(k, round(v["auroc"], 3), "sd", round(v["sd"], 3), v["n_pos"], v["n"])
