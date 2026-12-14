"""Five-seed analysis. Ours: per seed, 25-cell mean AUROC of tracker, gated tracker+segmenter, and v2 + heads (own-source models; each seed = independent tracker + segmenter + shared head; gate = Dice >= 0.85 recomputed per seed). Baselines: same per-seed mean over the 25 cells from reports/phase4/matrix_bl/{arch}[-s{seed}]_{source}_{target}.csv. Significance: (i) per-seed means (mean +- sd over seeds), (ii) paired Wilcoxon test over the 25 cells of the seed-averaged AUROC, (iii) paired t-test over seeds of the 25-cell means, (iv) number of seeds in which ours beats the baseline. Output paper/tables/seeds.json, paper/tables/seeds.tex. Usage: .venv/bin/python -m scripts.seed_analysis"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score

FAMK = {'adult': 'a4c', 'ped_a4c': 'a4c', 'camus': 'a4c', 'ped_psax': 'sax', 'acdc': 'sax'}; kind = lambda c: 'in' if c[0] == c[1] else ('same' if FAMK[c[0]] == FAMK[c[1]] else 'cross')
DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); nz = lambda a: np.where(np.isnan(a), 0, a)


def auc(s, ef, g, tgt):
    ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=g[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(roc_auc_score(df.ef[k] < 40, df.s[k]))


def ours(seed):
    out = {"Tracker only": {}, "Segmenter only (always on)": {}, "Heads only (shared head)": {}, "Tracker + segmenter, no gate": {}, "Tracker + segmenter (gated)": {}, "Ours (v2 + heads)": {}, "Heads: longer recipe": {}, "Add trajectory autoencoders": {}, "Add heads and autoencoders": {}, "Tracker, penalty with ES mask": {}, "Heads read out by Boolean network": {}}
    for s in DS:
        for t in DS:
            f = Path(f"reports/phase3/seeds/s{seed}_{s}_{t}.npz")
            if not f.exists():
                return None
            z = np.load(f, allow_pickle=True); a = zs(z["fac"]); b = nz(zs(-z["segf"])); h = nz(zs(z["heads"])); g = float(z["dice"] >= 0.85); ef, gr = z["ef"], z["group"]
            out["Tracker only"][(s, t)] = auc(a, ef, gr, t); out["Segmenter only (always on)"][(s, t)] = auc(b, ef, gr, t); out["Heads only (shared head)"][(s, t)] = auc(h, ef, gr, t); out["Tracker + segmenter, no gate"][(s, t)] = auc(a + b, ef, gr, t); out["Tracker + segmenter (gated)"][(s, t)] = auc(a + g * b, ef, gr, t); out["Ours (v2 + heads)"][(s, t)] = auc(a + g * b + h, ef, gr, t)
            vl = np.load(f"reports/phase3/seeds/vlong{seed}_{s}_{t}.npz", allow_pickle=True); vc = np.load(f"reports/phase3/seeds/vcirc{seed}_{s}_{t}.npz", allow_pickle=True); ve = np.load(f"reports/phase3/seeds/vesaware{seed}_{s}_{t}.npz", allow_pickle=True) if Path(f"reports/phase3/seeds/vesaware{seed}_{s}_{t}.npz").exists() else None
            hl = nz(zs(vl["score"])); cc = nz(zs(vc["score"])); out["Heads: longer recipe"][(s, t)] = auc(a + g * b + hl, ef, gr, t); out["Add trajectory autoencoders"][(s, t)] = auc(a + g * b + cc, ef, gr, t); out["Add heads and autoencoders"][(s, t)] = auc(a + g * b + h + cc, ef, gr, t)
            bf = Path(f"data/cache/y_scores_test_{s}_N4096_full_r0_s1_refv2s{seed}.npz")
            if bf.exists():
                bz = np.load(bf)[f"{t}|heads|student|0|0"]; out["Heads read out by Boolean network"][(s, t)] = auc(a + g * b + nz(zs(bz)), ef, gr, t)
            if ve is not None:
                out["Tracker, penalty with ES mask"][(s, t)] = auc(zs(ve["score"]), ef, gr, t)

    for kk in ("Tracker, penalty with ES mask", "Heads read out by Boolean network"):
        if len(out[kk]) < 25:
            out.pop(kk)
    return out


def baseline(arch, seed):
    tag = arch if seed == 0 else f"{arch}-s{seed}"; r = {}
    for s in DS:
        for t in DS:
            f = Path(f"reports/phase4/matrix_bl/{tag}_{s}_{t}.csv")
            if not f.exists():
                return None
            d = pd.read_csv(f); d = d[((d.ef < 40) | (d.ef >= 50)) & d.pred.notna()]; r[(s, t)] = float(roc_auc_score(d.ef < 40, -d.pred))
    return r


def ouyang(seed):
    r = {}
    for s_ in DS:
        for t in DS:
            tag = "sup" if (seed == 0 or s_ == "adult") else f"sup-s{seed}"; f = Path(f"reports/phase4/matrix/{tag}_{s_}_{t}.csv")
            if not f.exists():
                return None
            d = pd.read_csv(f); d = d[((d.ef < 40) | (d.ef >= 50)) & d.pred.notna()]; r[(s_, t)] = float(roc_auc_score(d.ef < 40, -d.pred))
    return r


R = {}
for seed in range(5):
    o = ours(seed)
    if o:
        for k, v in o.items():
            R.setdefault(k, {})[seed] = v
NAMES = {"echofm": "EchoFM encoder + head", "echoclip": "EchoCLIP encoder + head", "unet": "U-Net, ED/ES masks", "cnn_tf": "ResNet-18 + Transformer", "r3d18": "3D ResNet-18"}
for a, nm in NAMES.items():
    for seed in range(5):
        b = baseline(a, seed)
        if b:
            R.setdefault(nm, {})[seed] = b
for seed in range(5):
    b = ouyang(seed)
    if b:
        R.setdefault("EchoNet R(2+1)D-18", {})[seed] = b
res = {}; ref = R.get("Ours (v2 + heads)", {})
for k, d in R.items():
    seeds = sorted(d); means = [np.mean(list(d[s].values())) for s in seeds]; cell = {c: np.mean([d[s][c] for s in seeds]) for c in d[seeds[0]]}; res[k] = dict(n_seeds=len(seeds), mean=float(np.mean(means)), sd=float(np.std(means, ddof=1)) if len(means) > 1 else None, per_seed=[float(m) for m in means], kinds={kd: [float(np.mean([v for c, v in d[s_].items() if kind(c) == kd])) for s_ in seeds] for kd in ('in', 'same', 'cross')}, cell_means={str(c): float(v) for c, v in cell.items()})
    if k != "Ours (v2 + heads)" and ref:
        common = sorted(set(seeds) & set(ref)); co = np.array([np.mean(list(ref[s].values())) for s in common]); cb = np.array([np.mean(list(d[s].values())) for s in common]); cells = list(ref[common[0]]); ao = np.array([np.mean([ref[s][c] for s in common]) for c in cells]); ab = np.array([np.mean([d[s][c] for s in common]) for c in cells])
        res[k].update(diff=float(np.mean(co - cb)), wilcoxon_cells=float(wilcoxon(ao - ab).pvalue), ttest_seeds=float(ttest_rel(co, cb).pvalue) if len(common) > 2 else None, seeds_won=int((co > cb).sum()), n_common=len(common), cells_won=int((ao > ab).sum()))
json.dump(res, open("paper/tables/seeds.json", "w"), indent=1)
for k, v in res.items():
    print(f"{k:34s} n={v['n_seeds']} mean {v['mean']:.3f} sd {v['sd'] if v['sd'] is None else round(v['sd'], 3)} per-seed {[round(x, 3) for x in v['per_seed']]}" + (f" | diff {v['diff']:+.3f} Wilcoxon(cells) p={v['wilcoxon_cells']:.1e} t(seeds) p={v['ttest_seeds']} seeds won {v['seeds_won']}/{v['n_common']} cells won {v['cells_won']}/25" if "diff" in v else ""))
