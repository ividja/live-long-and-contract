"""ACDC two-sided flag over five seeds (tracker of the seed): per patient mean of the tracked ED-cavity area ratio (fac) and the mean |div D| in the 7-px ring (absdiv_k7). Density (Gaussian, shrinkage 0.3) fitted on NOR TRAIN patients; test AUROC vs NOR per disease group (patient level; one-sided score = tracker area change alone). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 PYTHONPATH=. .venv/bin/python -m scripts.acdc_flag_seeds -> paper/tables/acdc_flag_seeds.json"""
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score as A

from scripts.ring_echo import fac_of
from scripts.ring_extract import NAMES, feats
from scripts.train_baseline import load
from src.models.unet import RegUNet

IX = NAMES.index("absdiv_k7"); res = {}
d = load({"dataset": "acdc"}, "TRAIN", 0); tr = (d["cycle"], d["ed"], np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])); z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); te = (z["cycle"], z["ed"], z["group"].astype(str), z["patient"].astype(str))
for seed in range(5):
    name = "tk32_acdc" if seed == 0 else f"tk32_acdc_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval(); T = {}
    for nm, (cy, em, g, p) in (("train", tr), ("test", te)):
        rows = [(fac_of(trk, cy[i], em[i]), feats(trk, cy[i], em[i])[IX]) if em[i].sum() >= 50 else (np.nan, np.nan) for i in range(len(em))]; df = pd.DataFrame(rows, columns=["fac", "div"]); df["g"] = g; df["p"] = p; T[nm] = df.groupby("p").agg(fac=("fac", "mean"), div=("div", "mean"), g=("g", "first"))
    X = T["train"][T["train"].g == "NOR"][["fac", "div"]].values; mu, sd = X.mean(0), X.std(0) + 1e-9; C = np.cov(((X - mu) / sd).T) * 0.7 + 0.3 * np.eye(2); Zt = (T["test"][["fac", "div"]].values - mu) / sd; flag = np.einsum("ij,ij->i", Zt @ np.linalg.inv(C), Zt); g = T["test"].g.values; one = T["test"].fac.values; out = {}
    for k, s in (("one-sided", one), ("flag", flag)):
        out[k] = {gr: float(A(g[np.isin(g, [gr, "NOR"])] == gr, s[np.isin(g, [gr, "NOR"])])) for gr in ("HCM", "DCM", "MINF", "RV")}; out[k]["All"] = float(A(g != "NOR", s))
    res[seed] = out; print(seed, {k: {a: round(b, 2) for a, b in v.items()} for k, v in out.items()}, flush=True)
json.dump(res, open("paper/tables/acdc_flag_seeds.json", "w"), indent=1)
