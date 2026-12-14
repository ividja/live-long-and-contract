"""Deviation score from optical flow on ACDC: per slice the area ratio of the ED outline (a) and of the k-pixel ring outside it (ring area change |1 - ratio|, delta) under Farneback flow; per patient means; Gaussian (shrinkage 0.3, as for the tracker version) fitted on NOR TRAIN patients; test score = Mahalanobis distance; AUROC per disease group vs NOR (patient level). Deficit score = a alone.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 PYTHONPATH=. .venv/bin/python -m scripts.rev_flow_acdc_dev [K]  -> reports/rev_flow/acdc_deviation_k{K}.json"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score as A

from scripts.rev_flow import ratio
from scripts.train_baseline import load

K = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def feats(args):
    win, m = args
    if m.sum() < 50:
        return (np.nan, np.nan)
    ring = binary_dilation(m, iterations=K) & ~m; return (ratio((win, m, {})), abs(1 - ratio((win, ring, {}))))


if __name__ == "__main__":
    d = load({"dataset": "acdc"}, "TRAIN", 0); z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); T = {}
    for nm, (cy, em, g, p) in (("train", (d["cycle"], d["ed"], d["group"], d["patient"])), ("test", (z["cycle"], z["ed"], z["group"], z["patient"]))):
        with Pool(16) as pool:
            F = pool.map(feats, [(np.asarray(cy[i], np.float32), np.asarray(em[i], bool)) for i in range(len(em))])
        df = pd.DataFrame(F, columns=["fac", "div"]); df["g"] = [str(x) for x in g]; df["p"] = [str(x) for x in p]; T[nm] = df.groupby(["p", "g"]).mean().reset_index()
    X = T["train"][T["train"].g == "NOR"][["fac", "div"]].values; mu, sd = X.mean(0), X.std(0) + 1e-9; C = np.cov(((X - mu) / sd).T) * 0.7 + 0.3 * np.eye(2)
    Zt = (T["test"][["fac", "div"]].values - mu) / sd; dev = np.einsum("ij,jk,ik->i", Zt, np.linalg.inv(C), Zt); g = T["test"].g.values; one = T["test"].fac.values; out = {}
    for k, s in (("deficit", one), ("deviation", dev)):
        out[k] = {gr: float(A(g[np.isin(g, [gr, "NOR"])] == gr, s[np.isin(g, [gr, "NOR"])])) for gr in ("HCM", "DCM", "MINF", "RV")}; out[k]["All"] = float(A(g != "NOR", s))
    json.dump(out, open(f"reports/rev_flow/acdc_deviation_k{K}.json", "w"), indent=1); print(json.dumps(out))
