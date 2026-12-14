"""How much does the per-video refinement buy? Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.refine_ablation STEPS   (STEPS = optimiser steps per blur level; 100 = the pipeline used so far, 0 = no refinement, chained tracker fields only)
Floating label-free adult pipeline (tracker lf_adult_trk, 3 heads, 3 circuits; normals only) on adult VAL (development split, no test data): heads score (reference = first 500 of the 1,000 normal train windows, same variant), circuit score, fused z-sum. Output reports/phase3/refine_ablation_dev.csv"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import circ_score  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

STEPS = int(sys.argv[1]); DEV = "cuda"
if STEPS < 0:
    from src.models.amortised_refiner import AmortisedRefiner
    REF = AmortisedRefiner().cuda().eval(); REF.load_state_dict(torch.load(os.environ.get("REFINER", "runs/refiner_adult.pt")))
trk = tracker_of("adult"); P = part("a4c")
heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).to(DEV); h.load_state_dict(torch.load(f"runs/lf_adult_heads_s{s}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); circuits = []
for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
    m = make_model("shared", 6, f=4).to(DEV); m.load_state_dict(sdict); circuits.append((m.eval(), std, qmu, qsd, w, sign))


def fields(cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).to(DEV); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    if STEPS < 0:  # amortised refiner (feed-forward replacement); STEPS <= -100: refiner followed by -(STEPS+100) optimiser steps per blur level
        with torch.no_grad():
            D = REF(x, D)
        if STEPS <= -100:
            D = refine(x, D, steps=-(STEPS + 100), lam=0.5, inc_mask=torch.from_numpy(band)[None, None].to(DEV), lam_inc=20.0, lam_fold=100.0).detach()
    elif STEPS > 0:
        D = refine(x, D, steps=STEPS, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].to(DEV), lam_inc=20.0, lam_fold=100.0).detach()
    return D, band


def window(cyc, m):
    D, band = fields(cyc, m); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; Dn = D.cpu().numpy()
    F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, cyc.astype(np.float32), wedge, Dn) for h in heads)])
    return F, brk


cyc, em, ef, _ = get("adult", "train"); idx = np.sort(np.random.default_rng(1).permutation(len(em))[:1000])[:500]; t0 = time.time(); Fr, Br = [], []
for i in idx:
    if em[i].sum() >= 50:
        F, b = window(cyc[i], em[i]); Br.append(b)
Br = np.stack(Br); mu, sd = Br.mean(0), Br.std(0) + 1e-6; t_ref = (time.time() - t0) / len(Br)
d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); Hs, Fs = [], []
for i in range(len(d["ef"])):
    if d["ed"][i].sum() < 50:
        Hs.append(np.nan); Fs.append(np.zeros((6, 25, 4), np.float32)); continue
    F, b = window(d["cycle"][i], d["ed"][i]); Fs.append(F); Hs.append(np.mean([-((b[s] - mu[s]) / sd[s]).mean() for s in range(3)]))
Hs = np.array(Hs); Cs = circ_score(circuits, np.stack(Fs)); Cs[np.isnan(Hs)] = np.nan; z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); e = d["ef"].astype(float); k = ((e < 40) | (e >= 50)) & ~np.isnan(Hs)
au = lambda s: round(float(roc_auc_score(e[k] < 40, s[k])), 3)
row = dict(steps=STEPS, heads=au(Hs), circuits=au(Cs), fused=au(z(Hs) + z(Cs)), sec_per_window=round(t_ref, 2), n=int(k.sum())); print(row, flush=True)
pd.DataFrame([row]).to_csv("reports/phase3/refine_ablation_dev.csv", mode="a", header=not Path("reports/phase3/refine_ablation_dev.csv").exists(), index=False)
