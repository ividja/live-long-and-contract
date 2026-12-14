"""TEST (ACDC official TEST patients, 5 seeds as scripts/acdc_flag_seeds.py; configuration frozen on dev: scripts/acdc_flag_wasserstein_dev.py): replace the Mahalanobis distance of the two-sided flag by Wasserstein distances.
Slice-level features of the seed-0 tracker (tracked ED-cavity area ratio `fac`, mean |div D| in the 7-px ring `div`); reference = NOR training patients (leave-one-patient-out for the NOR patients themselves).
Scores (larger = more abnormal): maha (patient means, shrunk covariance; current flag) | eucl (standardised Euclidean = W2 between a point and the reference Gaussian up to a constant) |
ot2d (exact 2-D optimal transport between the patient's slice cloud and the reference slice cloud) | w1_sum / w2_sum (1-D Wasserstein-1 / -2 per feature between the patient's slice values and the reference slice values, standardised, summed) | bures (Gaussian-Gaussian W2: patient slice Gaussian, shrunk to the reference covariance, against the reference Gaussian).
Usage: PYTHONPATH=. TPN_NORMALS_ONLY=0 .venv/bin/python -m scripts.acdc_flag_wasserstein_dev -> reports/improve2/acdc_flag_wasserstein_test.csv"""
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



IX = NAMES.index("absdiv_k7"); d = load({"dataset": "acdc"}, "TRAIN", 0); tr = (d["cycle"], d["ed"], np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])); z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); te = (z["cycle"], z["ed"], z["group"].astype(str), z["patient"].astype(str))
METHODS = ("maha", "eucl", "w1_sum", "w2_sum", "ot2d", "bures"); allres = []
for seed in range(5):
    name = "tk32_acdc" if seed == 0 else f"tk32_acdc_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval(); T = {}
    for nm, (cy, em, g_, p_) in (("train", tr), ("test", te)):
        rows = [(fac_of(trk, cy[i], em[i]), feats(trk, cy[i], em[i])[IX]) if em[i].sum() >= 50 else (np.nan, np.nan) for i in range(len(em))]; Sx = pd.DataFrame(rows, columns=["fac", "div"]); Sx["g"] = g_; Sx["p"] = p_; Sx = Sx.dropna(); T[nm] = (Sx, Sx.groupby("p").agg(fac=("fac", "mean"), div=("div", "mean"), g=("g", "first")))
    (Str, Ptr), (Ste, Pte) = T["train"], T["test"]; nor = Ptr.index[Ptr.g == "NOR"].tolist()
    # reference = NOR TRAIN patients; test patients scored against it (scores() reads the module-level S and P: set them to a joint frame)
    S = pd.concat([Str, Ste]); P = pd.concat([Ptr, Pte]); R = {p: scores(p, nor) for p in Pte.index}; g = Pte.g.values; row = {"seed": seed}
    for m in METHODS:
        s_ = np.array([R[p][m] for p in Pte.index])
        for gr in ("HCM", "DCM", "MINF", "RV"):
            k = np.isin(g, [gr, "NOR"]); row[f"{m}|{gr}"] = float(A(g[k] == gr, s_[k]))
        row[f"{m}|All"] = float(A(g != "NOR", s_))
    allres.append(row); print(seed, {k: round(v, 3) for k, v in row.items() if k.endswith("|All")}, flush=True)
df = pd.DataFrame(allres).drop(columns="seed"); out = pd.DataFrame([{"score": m, **{gr: f"{df[f'{m}|{gr}'].mean():.3f} +- {df[f'{m}|{gr}'].std(ddof=1):.3f}" for gr in ("HCM", "DCM", "MINF", "RV", "All")}} for m in METHODS])
pd.set_option("display.width", 220); print(out.to_string(index=False)); out.to_csv("reports/improve2/acdc_flag_wasserstein_test.csv", index=False); pd.DataFrame(allres).to_csv("reports/improve2/acdc_flag_wasserstein_test_seeds.csv", index=False)
