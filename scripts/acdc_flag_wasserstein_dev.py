"""DEV (ACDC TRAIN only; the TEST split is NOT touched): replace the Mahalanobis distance of the two-sided flag by Wasserstein distances.
Slice-level features of the seed-0 tracker (tracked ED-cavity area ratio `fac`, mean |div D| in the 7-px ring `div`); reference = NOR training patients (leave-one-patient-out for the NOR patients themselves).
Scores (larger = more abnormal): maha (patient means, shrunk covariance; current flag) | eucl (standardised Euclidean = W2 between a point and the reference Gaussian up to a constant) |
ot2d (exact 2-D optimal transport between the patient's slice cloud and the reference slice cloud) | w1_sum / w2_sum (1-D Wasserstein-1 / -2 per feature between the patient's slice values and the reference slice values, standardised, summed) | bures (Gaussian-Gaussian W2: patient slice Gaussian, shrunk to the reference covariance, against the reference Gaussian).
Usage: PYTHONPATH=. TPN_NORMALS_ONLY=0 .venv/bin/python -m scripts.acdc_flag_wasserstein_dev -> reports/improve2/acdc_flag_wasserstein_dev.csv"""
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.linalg import sqrtm
from scipy.optimize import linprog
from scipy.stats import wasserstein_distance as W
from sklearn.metrics import roc_auc_score as A

from scripts.ring_echo import fac_of
from scripts.ring_extract import NAMES, feats
from scripts.train_baseline import load
from src.models.unet import RegUNet

IX = NAMES.index("absdiv_k7"); d = load({"dataset": "acdc"}, "TRAIN", 0); cy, em, grp, pat = d["cycle"], d["ed"], np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])
c = yaml.safe_load(open("runs/tk32_acdc/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load("runs/tk32_acdc/model.pt")); trk.eval()
rows = [(fac_of(trk, cy[i], em[i]), feats(trk, cy[i], em[i])[IX]) if em[i].sum() >= 50 else (np.nan, np.nan) for i in range(len(em))]
S = pd.DataFrame(rows, columns=["fac", "div"]); S["g"] = grp; S["p"] = pat; S = S.dropna(); P = S.groupby("p").agg(fac=("fac", "mean"), div=("div", "mean"), g=("g", "first"))
nor = P.index[P.g == "NOR"].tolist(); print("patients", len(P), "NOR", len(nor), "slices", len(S))


def ot2(X, Y):
    """exact 2-D optimal-transport (W2) distance between two point clouds with uniform weights (transport LP, squared Euclidean cost)"""
    m, n = len(X), len(Y); Cm = ((X[:, None] - Y[None]) ** 2).sum(-1).ravel(); Aeq = np.zeros((m + n, m * n))
    for i in range(m): Aeq[i, i * n:(i + 1) * n] = 1
    for j in range(n): Aeq[m + j, j::n] = 1
    r = linprog(Cm, A_eq=Aeq, b_eq=np.r_[np.full(m, 1 / m), np.full(n, 1 / n)], bounds=(0, None), method="highs"); return float(np.sqrt(r.fun))


def shrunk(X, k=0.3):
    return np.cov(X.T) * (1 - k) + k * np.eye(2)


def scores(p, ref):
    Xs = S[S.p.isin(ref)][["fac", "div"]].values; mu, sd = Xs.mean(0), Xs.std(0) + 1e-9; Z = (Xs - mu) / sd; Xp = (S[S.p == p][["fac", "div"]].values - mu) / sd
    Pm = P.loc[ref, ["fac", "div"]].values; pm_mu, pm_sd = Pm.mean(0), Pm.std(0) + 1e-9; Zm = (Pm - pm_mu) / pm_sd; zp = (P.loc[p, ["fac", "div"]].values - pm_mu) / pm_sd
    C = shrunk(Zm); out = {"maha": float(zp @ np.linalg.inv(C) @ zp), "eucl": float(zp @ zp)}
    w1 = [W(Xp[:, j], Z[:, j]) for j in range(2)]; out["w1_sum"] = float(sum(w1)); out["w2_sum"] = float(np.sqrt(sum(W(Xp[:, j], Z[:, j]) ** 2 for j in range(2))))
    C0 = shrunk(Z, 0.0); m1 = Xp.mean(0); C1 = (np.cov(Xp.T) * 0.5 + 0.5 * C0) if len(Xp) > 2 else C0; r0 = sqrtm(C0).real; bur = np.trace(C1 + C0 - 2 * sqrtm(r0 @ C1 @ r0).real)
    out["ot2d"] = ot2(Xp, Z); out["bures"] = float(np.sqrt(max(float(m1 @ m1) + bur, 0)))
    return out


R = {p: scores(p, [q for q in nor if q != p]) for p in P.index}; g = P.g.values; res = []
for m in ("maha", "eucl", "w1_sum", "w2_sum", "ot2d", "bures"):
    s = np.array([R[p][m] for p in P.index]); row = {"score": m}
    for gr in ("HCM", "DCM", "MINF", "RV"):
        k = np.isin(g, [gr, "NOR"]); row[gr] = float(A(g[k] == gr, s[k]))
    row["All"] = float(A(g != "NOR", s)); res.append(row)
df = pd.DataFrame(res); pd.set_option("display.width", 200); print(df.round(3).to_string(index=False)); df.to_csv("reports/improve2/acdc_flag_wasserstein_dev.csv", index=False)
