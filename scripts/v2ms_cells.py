"""25 source x target TEST cells: v2 + Noether heads with (a) the production heads (3 seeds, 6 wedges, 3000 steps over all training windows), (b) the same fast recipe at 6 wedges (3-seed mean), (c) 12 wedges, (d) 24 wedges, (e) the multi-scale ensemble (z-sum over 6 / 12 / 24 wedges). Fusion as scripts.v2plus_cells: z(tracker) + gate * z(ED-trained segmenter) + 1 x z(heads variant). Output reports/phase3/v2hc_ms/v2ms_cells.csv. Usage: .venv/bin/python -m scripts.v2ms_cells"""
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


rows = []
for s in DS:
    for t in DS:
        tr = np.load(f"reports/phase3/ratio_matrix/fac_{NEW[s]}_r0_{t}.npz", allow_pickle=True); sg = np.load(f"reports/phase3/segED/v2_{TAG[s]}_{t}.npz", allow_pickle=True); hc = np.load(f"reports/phase3/v2hc/{s}_{t}.npz", allow_pickle=True); ms = np.load(f"reports/phase3/v2hc_ms/{s}_{t}.npz", allow_pickle=True); ef = tr["ef"].astype(float); g = tr["group"]
        a = zs(-tr["fac"]); b = nz(zs(-sg["fac_min"])); on = float(gate[(s, t)] >= 0.85); H = ms["H"]
        hv = {"prod": nz(zs(hc["heads"])), "w6": nz(zs(H[0].mean(0))), "w12": nz(zs(H[1].mean(0))), "w24": nz(zs(H[2].mean(0)))}; hv["multi"] = nz(zs(sum(zs(H[i].mean(0)) for i in range(3))))
        r = dict(source=s, target=t, kind="in-domain" if s == t else ("same-view" if FAM[s] == FAM[t] else "cross-view"), v2=auc(a + on * b, ef, g, t))
        for k, h in hv.items():
            r[f"heads_{k}"] = auc(h, ef, g, t); r[f"v2+{k}"] = auc(a + on * b + h, ef, g, t)
        rows.append(r)
d = pd.DataFrame(rows); d.to_csv("reports/phase3/v2hc_ms/v2ms_cells.csv", index=False); cols = [c for c in d.columns if c not in ("source", "target", "kind")]
print(d[cols].mean().round(3).to_string()); print(d.groupby("kind")[cols].mean().round(3).T.to_string())
for k in ("w6", "w12", "w24", "multi"):
    print(f"v2+{k} vs v2+prod: better in {(d[f'v2+{k}'] > d['v2+prod'] + 1e-9).sum()} cells, worse in {(d[f'v2+{k}'] < d['v2+prod'] - 1e-9).sum()}; vs v2+w6: better {(d[f'v2+{k}'] > d['v2+w6'] + 1e-9).sum()}, worse {(d[f'v2+{k}'] < d['v2+w6'] - 1e-9).sum()}")
