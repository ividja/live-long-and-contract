"""Numbers for the paper: component ablation, sensitivity sweeps (gate threshold, head weight, segmenter weight) over the 25 source x target TEST cells, dataset statistics, compute table. Output paper/tables/*.json (+ printed). Usage: .venv/bin/python -m scripts.paper_tables"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; TAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}; NEW = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
gate = pd.read_csv("reports/phase3/segED/gate_own.csv").set_index(["source", "target"]).train_ED_dice; zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); nz = lambda a: np.where(np.isnan(a), 0, a)


def auc(s, ef, g, tgt):
    ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=g[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(roc_auc_score(df.ef[k] < 40, df.s[k]))


C = {}
for s in DS:
    for t in DS:
        tr = np.load(f"reports/phase3/ratio_matrix/fac_{NEW[s]}_r0_{t}.npz", allow_pickle=True); sg = np.load(f"reports/phase3/segED/v2_{TAG[s]}_{t}.npz", allow_pickle=True); hc = np.load(f"reports/phase3/v2hc/{s}_{t}.npz", allow_pickle=True); ms = np.load(f"reports/phase3/v2hc_ms/{s}_{t}.npz", allow_pickle=True)
        C[(s, t)] = dict(ef=tr["ef"].astype(float), g=tr["group"], a=zs(-tr["fac"]), b=nz(zs(-sg["fac_min"])), hp=nz(zs(hc["heads"])), hf=nz(zs(ms["H"][0].mean(0))), cc=nz(zs(hc["circ"])), dice=float(gate[(s, t)]), kind="in-domain" if s == t else ("same-view" if FAM[s] == FAM[t] else "cross-view"))


def run(fn):
    r = {k: auc(fn(c), c["ef"], c["g"], k[1]) for k, c in C.items()}; kinds = {kd: float(np.mean([v for k, v in r.items() if C[k]["kind"] == kd])) for kd in ("in-domain", "same-view", "cross-view")}; sds = {"sd_" + kd: float(np.std([v for k, v in r.items() if C[k]["kind"] == kd], ddof=1)) for kd in ("in-domain", "same-view", "cross-view")}; return dict(mean=float(np.mean(list(r.values()))), sd=float(np.std(list(r.values()), ddof=1)), min=float(np.min(list(r.values()))), **kinds, **sds)


on = lambda c, th=0.85: float(c["dice"] >= th)
abl = {
    "Tracker only": run(lambda c: c["a"]), "Segmenter only (always on)": run(lambda c: c["b"]), "Heads only (shared head, fast recipe)": run(lambda c: c["hf"]),
    "Tracker + segmenter, no gate": run(lambda c: c["a"] + c["b"]), "Tracker + segmenter, gated (v2)": run(lambda c: c["a"] + on(c) * c["b"]),
    "v2 + heads (ours)": run(lambda c: c["a"] + on(c) * c["b"] + c["hf"]), "v2 + heads, production recipe (3,000 steps, all windows)": run(lambda c: c["a"] + on(c) * c["b"] + c["hp"]),
    "v2 + Penrose circuits (weight 1)": run(lambda c: c["a"] + on(c) * c["b"] + c["cc"]), "v2 + heads + circuits": run(lambda c: c["a"] + on(c) * c["b"] + c["hf"] + c["cc"]),
}
sens = {"gate threshold": {th: run(lambda c, th=th: c["a"] + on(c, th) * c["b"] + c["hf"]) for th in (0.0, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)}, "head weight": {w: run(lambda c, w=w: c["a"] + on(c) * c["b"] + w * c["hf"]) for w in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)}, "segmenter weight": {w: run(lambda c, w=w: c["a"] + w * on(c) * c["b"] + c["hf"]) for w in (0.0, 0.5, 1.0, 1.5, 2.0)}}
n_on = {th: int(sum(on(c, th) for c in C.values())) for th in (0.0, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)}
M = pd.read_csv("reports/phase3/v2_matrix_long.csv"); ext = {m: float(M[M.method == m].auroc.mean()) for m in M.method.unique()}
stats = {}
for t in DS:
    c = C[(t, t)]; ef = c["ef"]; g = c["g"]
    if t == "acdc":
        d = pd.DataFrame(dict(ef=ef, g=g)).groupby("g").mean(); ef = d.ef.values
    stats[t] = dict(n=int(len(ef)), n_low=int((ef < 40).sum()), n_normal=int((ef >= 50).sum()), n_mid=int(((ef >= 40) & (ef < 50)).sum()))
json.dump(dict(ablation=abl, sensitivity={k: {str(a): b for a, b in v.items()} for k, v in sens.items()}, gate_on_cells={str(k): v for k, v in n_on.items()}, matrix_means=ext, dataset_stats=stats), open("paper/tables/paper_numbers.json", "w"), indent=1)
for k, v in abl.items():
    print(f"{k:58s} mean {v['mean']:.3f}  in {v['in-domain']:.3f} same {v['same-view']:.3f} cross {v['cross-view']:.3f}  worst cell {v['min']:.2f}")
for k, v in sens.items():
    print(k, {a: round(b["mean"], 3) for a, b in v.items()})
print("gate on in cells:", n_on); print(stats); print({k: round(v, 3) for k, v in ext.items()})
