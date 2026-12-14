"""Consolidated source x target results with method v2 (reports/phase3/v2_matrix_long.csv) for all v2 figures. Usage: python -m scripts.build_v2_matrix
Methods: the earlier ones copied from reports/figures/matrix_long.csv (Supervised, Ours supervised-level, Ours weakly supervised, Ours label-free v1 = old heads + circuits); NEW (own-source models, TEST, cluster-bootstrap 95% CI over patients / windows):
 'Ours v2: tracker + ED-trained segmenter' (tracker area change + the a-priori-gated segmenter), 'Ours v2 + Noether heads' (+ the v2 floating heads), 'Boolean Noether heads (hybrid read-out, v2)' alone and 'Ours v2 + Boolean Noether heads' (the heads replaced by their Boolean students, scripts.turing_y_train 'full', N = 4,096; if the Boolean results exist).
Each component is z-scored over the cell's test windows. Columns: method, source, target, auroc, lo, hi, cross."""
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; TAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}; NEW = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
gate = pd.read_csv("reports/phase3/segED/gate_own.csv").set_index(["source", "target"]).train_ED_dice; M = pd.read_csv("reports/figures/matrix_long.csv"); zs = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9); rng = np.random.default_rng(0)
keep = ["Supervised", "Ours, supervised-level", "Ours, weakly supervised", "Ours, label-free (heads + circuits)"]; rows = [r for r in M[M.method.isin(keep)].itertuples()]; out = [dict(method=("Ours, label-free v1 (heads + circuits)" if r.method.startswith("Ours, label-free") else r.method), source=r.source, target=r.target, auroc=r.auroc, lo=r.lo, hi=r.hi, cross=FAM[r.source] != FAM[r.target]) for r in rows]


def cell_auc(s, ef, g, tgt, B=300):
    ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=np.asarray(ef)[ok], g=np.asarray(g)[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean().reset_index()
    k = (df.ef < 40) | (df.ef >= 50); df = df[k]; y = (df.ef < 40).values; sc = df.s.values; a = float(roc_auc_score(y, sc)); gi = df.g.values; ug = np.unique(gi); idx = {u: np.nonzero(gi == u)[0] for u in ug}; bs = []
    for _ in range(B):
        j = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], sc[j]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boolean_ens(path, tgt):
    z = np.load(path, allow_pickle=True); v = [zs(z[k]) for k in z.files if k.startswith(f"{tgt}|heads|student|")]; return np.nanmean(v, 0) if v else None


for s in DS:
    for t in DS:
        tr = np.load(f"reports/phase3/ratio_matrix/fac_{NEW[s]}_r0_{t}.npz", allow_pickle=True); sg = np.load(f"reports/phase3/segED/v2_{TAG[s]}_{t}.npz", allow_pickle=True); hc = np.load(f"reports/phase3/v2hc/{s}_{t}.npz", allow_pickle=True); ef, g = tr["ef"].astype(float), tr["group"]; on = float(gate[(s, t)] >= 0.85)
        a = zs(-tr["fac"]); b = zs(-sg["fac_min"]); b = np.where(np.isnan(b), 0, b); h = zs(np.load(f"reports/phase3/v2hc_ms/{s}_{t}.npz")["H"][0].mean(0)); h = np.where(np.isnan(h), 0, h); sets = {"Ours v2: tracker only": a, "Ours v2: tracker + ED-trained segmenter": a + on * b, "Ours v2 + Noether heads": a + on * b + h, "Noether heads (floating, v2)": h}
        p = glob.glob(f"data/cache/y_scores_test_{s}_N4096_full_r0_s1_refv2_cv2.npz")
        if p:
            bh = boolean_ens(p[0], t)
            if bh is not None:
                bh = np.where(np.isnan(bh), 0, bh); sets["Boolean Noether heads (hybrid read-out, v2)"] = bh; sets["Ours v2 + Boolean Noether heads"] = a + on * b + bh
        for nm, sc in sets.items():
            au, lo, hi = cell_auc(sc, ef, g, t); out.append(dict(method=nm, source=s, target=t, auroc=au, lo=lo, hi=hi, cross=FAM[s] != FAM[t]))
d = pd.DataFrame(out); d.to_csv("reports/phase3/v2_matrix_long.csv", index=False); print(d.groupby("method").auroc.agg(["mean", "count"]).round(3))
