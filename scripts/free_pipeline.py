"""Label-free adult pipeline with a chosen field generator, circuits RE-TRAINED on the features that generator produces (no train/test mismatch). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.free_pipeline MODE
MODE: r0 (chained tracker fields only) | r5 | r20 | r100 (per-video refinement, optimiser steps per blur level) | net:PATH (amortised refiner) | direct:PATH (direct ED-anchored tracker, src/models/direct_tracker.py).
Tracker and the 3 heads are the existing label-free ones (normals only); circuits (3) and the head reference statistics are retrained on 800 NORMAL adult TRAIN windows with this generator. Evaluation on adult VAL (development only): AUROC heads / circuits / fused (EF<40 vs >=50).
Output reports/phase3/free_pipeline_dev.csv, runs/lf_adult_circ_{MODE}.pt"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import circ_score, train_circuits  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.warp import warp  # noqa: E402

MODE = sys.argv[1]; DEV = "cuda"; trk = tracker_of("adult"); P = part("a4c"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).to(DEV); h.load_state_dict(torch.load(f"runs/lf_adult_heads_s{s}/model.pt")); heads.append(h.eval())
if MODE.startswith("net:"):
    from src.models.amortised_refiner import AmortisedRefiner
    REF = AmortisedRefiner().cuda().eval(); REF.load_state_dict(torch.load(MODE[4:]))
if MODE.startswith("direct:"):
    from src.models.direct_tracker import DirectTracker
    DT = DirectTracker().cuda().eval(); DT.load_state_dict(torch.load(MODE[7:]))


def fields(cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).to(DEV); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        if MODE.startswith("direct:"):
            return DT(x), band
        D = chain_fields(predict_fields(trk, x))
        if MODE.startswith("net:"):
            D = REF(x, D)
    if MODE.startswith("r") and int(MODE[1:]) > 0:
        D = refine(x, D, steps=int(MODE[1:]), lam=0.5, inc_mask=torch.from_numpy(band)[None, None].to(DEV), lam_inc=20.0, lam_fold=100.0).detach()
    return D, band


def window(cyc, m):
    D, band = fields(cyc, m); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; Dn = D.cpu().numpy(); e = torch.from_numpy(m.astype(np.float32))[None, None].to(DEV)
    F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, cyc.astype(np.float32), wedge, Dn) for h in heads)])
    return F, brk, float(warp(e, D[-1:]).sum() / e.sum())


t0 = time.time(); cyc, em, ef, keys = get("adult", "train"); assert (ef >= 50).all(); sub = np.random.default_rng(0).permutation(len(em))[:800]; Fs, Bs, Cs, Ks = [], [], [], []
for i in sub:
    if em[i].sum() >= 50:
        F, b, r = window(cyc[i], em[i]); Fs.append(F); Bs.append(b); Cs.append(r); Ks.append(keys[i])
Fs, Bs, Cs = np.stack(Fs), np.stack(Bs), np.array(Cs); circuits = train_circuits(Fs, Cs, np.array(Ks)); ref = np.random.default_rng(0).permutation(len(Bs))[:500]; mu, sd = Bs[ref].mean(0), Bs[ref].std(0) + 1e-6
torch.save(dict(circuits=[(m.state_dict(), std, qmu, qsd, w, sign) for m, std, qmu, qsd, w, sign in circuits], mu=mu, sd=sd), f"runs/lf_adult_circ_{MODE.replace(':', '_').replace('/', '_')}.pt"); t_tr = time.time() - t0
d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); Hs, Fv = [], []; t0 = time.time(); nv = 0
for i in range(len(d["ef"])):
    if d["ed"][i].sum() < 50:
        Hs.append(np.nan); Fv.append(np.zeros((6, 25, 4), np.float32)); continue
    F, b, r = window(d["cycle"][i], d["ed"][i]); Fv.append(F); Hs.append(np.mean([-((b[s] - mu[s]) / sd[s]).mean() for s in range(3)])); nv += 1
sec = (time.time() - t0) / nv; Hs = np.array(Hs); Cv = circ_score(circuits, np.stack(Fv)); Cv[np.isnan(Hs)] = np.nan; z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); e = d["ef"].astype(float); k = ((e < 40) | (e >= 50)) & ~np.isnan(Hs); au = lambda s: round(float(roc_auc_score(e[k] < 40, s[k])), 3)
row = dict(mode=MODE, heads=au(Hs), circuits=au(Cv), fused=au(z(Hs) + z(Cv)), sec_per_window=round(sec, 2), n=int(k.sum())); print(row, flush=True)
pd.DataFrame([row]).to_csv("reports/phase3/free_pipeline_dev.csv", mode="a", header=not Path("reports/phase3/free_pipeline_dev.csv").exists(), index=False)
