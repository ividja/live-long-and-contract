"""Add the revision methods to paper/tables/seeds.json (same structure as scripts.seed_analysis: per_seed 25-cell means, kinds per seed, cell_means): optical flow (Ours, training-free), optical flow + gated segmenter, optical flow + circuit, learned tracker without incompressibility (alone and + gated segmenter + circuit), BiomedParse area on all frames, normal-only autoencoder. Missing outputs are skipped. Idempotent (overwrites these keys).
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_inject"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as AU

DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; FAMK = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
kind = lambda s, t: "in" if s == t else ("same" if FAMK[s] == FAMK[t] else "cross")
zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); nz = lambda a: np.where(np.isnan(a), 0, a)


def cell_auc(sc, ef, g, tgt):
    ok = ~np.isnan(sc); df = pd.DataFrame(dict(s=sc[ok], ef=np.asarray(ef, float)[ok], g=np.asarray(g)[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(AU(df.ef[k] < 40, df.s[k]))


def entry(per):  # per[(seed, s, t)] = auc
    seeds = sorted({k[0] for k in per}); cells = [(s, t) for s in DS for t in DS]
    ps = [float(np.mean([per[(sd, s, t)] for s, t in cells])) for sd in seeds]
    kinds = {kd: [float(np.mean([per[(sd, s, t)] for s, t in cells if kind(s, t) == kd])) for sd in seeds] for kd in ("in", "same", "cross")}
    return dict(n_seeds=len(seeds), mean=float(np.mean(ps)), sd=float(np.std(ps, ddof=1)) if len(seeds) > 1 else 0.0, per_seed=ps, kinds=kinds, cell_means={str(c): float(np.mean([per[(sd, *c)] for sd in seeds])) for c in cells})


S = json.load(open("paper/tables/seeds.json")); F = {t: np.load(f"reports/rev_baselines/optflow_{t}.npz", allow_pickle=True) for t in DS}; new = {}
# optical flow alone (deterministic: identical for every seed and source)
per = {}
for sd in range(5):
    for s in DS:
        for t in DS:
            per[(sd, s, t)] = cell_auc(F[t]["fac"], F[t]["ef"], F[t]["group"], t)
new["Optical flow (Ours)"] = entry(per)
# combinations with our learned parts (main-run caches of each seed)
for nm, fn in (("Optical flow + gated segmenter", lambda f, a, b, h, g: f + g * b), ("Optical flow + circuit", lambda f, a, b, h, g: f + h), ("Optical flow + gated segmenter + circuit", lambda f, a, b, h, g: f + g * b + h)):
    per = {}
    for sd in range(5):
        for s in DS:
            for t in DS:
                z = np.load(f"reports/phase3/seeds/s{sd}_{s}_{t}.npz", allow_pickle=True); f = zs(F[t]["fac"]); sc = fn(f, zs(z["fac"]), nz(zs(-z["segf"])), nz(zs(z["heads"])), float(float(z["dice"]) >= 0.85)); sc = np.where(np.isnan(F[t]["fac"]), np.nan, sc)
                per[(sd, s, t)] = cell_auc(sc, z["ef"], z["group"], t)
    new[nm] = entry(per)
# learned tracker without incompressibility (3 seeds)
R = Path("reports/rev_noinc")
if all((R / f"s{sd}_{s}_{t}.npz").exists() for sd in range(3) for s in DS for t in DS):
    for nm, fn in (("Tracker without incompressibility", lambda a, b, h, g: a), ("Tracker without incompressibility + gated segmenter + circuit", lambda a, b, h, g: a + g * b + h)):
        per = {}
        for sd in range(3):
            for s in DS:
                for t in DS:
                    z = np.load(R / f"s{sd}_{s}_{t}.npz", allow_pickle=True); per[(sd, s, t)] = cell_auc(fn(zs(z["fac"]), nz(zs(-z["segf"])), nz(zs(z["heads"])), float(float(z["dice"]) >= 0.85)), z["ef"], z["group"], t)
        new[nm] = entry(per)
# BiomedParse area on all frames (no tracker; training-free, deterministic)
B = Path("reports/rev_baselines")
if all((B / f"bpall_{t}.npz").exists() for t in DS):
    per = {}
    for sd in range(5):
        for s in DS:
            for t in DS:
                z = np.load(B / f"bpall_{t}.npz", allow_pickle=True); per[(sd, s, t)] = cell_auc(z["ratio"], z["ef"], z["group"], t)
    new["BiomedParse area, all frames"] = entry(per)
# normal-only autoencoder (3 seeds)
if all((B / f"ae_s{sd}_{s}_{t}.npz").exists() for sd in range(3) for s in DS for t in DS):
    per = {}
    for sd in range(3):
        for s in DS:
            for t in DS:
                z = np.load(B / f"ae_s{sd}_{s}_{t}.npz", allow_pickle=True); per[(sd, s, t)] = cell_auc(z["err"], z["ef"], z["group"], t)
    new["Normal-only autoencoder"] = entry(per)
S.update(new); json.dump(S, open("paper/tables/seeds.json", "w"), indent=1)
for k, v in new.items():
    print(f"{k:62s} {v['mean']:.3f} +- {v['sd']:.3f}  in {np.mean(v['kinds']['in']):.3f} same {np.mean(v['kinds']['same']):.3f} cross {np.mean(v['kinds']['cross']):.3f}")
