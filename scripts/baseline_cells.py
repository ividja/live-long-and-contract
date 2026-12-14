"""AUROC (EF<40 vs EF>=50, cluster bootstrap CI over patients / videos) of the additional supervised baselines over the 25 source x target TEST cells. Reads reports/phase4/matrix_bl/{arch}_{source}_{target}.csv (columns patient, ef, pred, group; higher pred = higher EF = normal). Output reports/phase4/matrix_bl/baseline_cells_long.csv (method, source, target, auroc, lo, hi).
Usage: .venv/bin/python -m scripts.baseline_cells"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]
M = {"r3d18": "3D ResNet-18 (Kinetics)", "swin3d_t": "Video Swin-T (Kinetics)", "cnn_tf": "ResNet-18 + Transformer", "unet": "Supervised U-Net (ED/ES masks)", "echoclip": "EchoCLIP encoder + head", "echofm": "EchoFM encoder + head"}
rng = np.random.default_rng(0); rows = []
for a, name in M.items():
    for s in DS:
        for t in DS:
            f = Path(f"reports/phase4/matrix_bl/{a}_{s}_{t}.csv")
            if not f.exists():
                continue
            d = pd.read_csv(f); d = d[((d.ef < 40) | (d.ef >= 50)) & d.pred.notna()]
            if d.ef.lt(40).sum() == 0:
                continue
            y = (d.ef < 40).values.astype(int); sc = -d.pred.values; au = roc_auc_score(y, sc); g = d.group.astype(str).values; ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; b = []
            for _ in range(300):
                sel = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
                if y[sel].min() != y[sel].max():
                    b.append(roc_auc_score(y[sel], sc[sel]))
            rows.append(dict(method=name, source=s, target=t, auroc=au, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
d = pd.DataFrame(rows); d.to_csv("reports/phase4/matrix_bl/baseline_cells_long.csv", index=False); print(d.groupby("method").agg(cells=("auroc", "size"), mean=("auroc", "mean")).round(3))
