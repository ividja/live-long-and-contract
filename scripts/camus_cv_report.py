"""Pool the out-of-fold CAMUS scores (scripts/camus_cv.py) -> AUROC with patient bootstrap CIs. Usage: python -m scripts.camus_cv_report
Tracker-only rows are labelled separately from the heads/circuits rows. Writes reports/camus/cv_results.csv."""
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

F = [dict(np.load(p)) for p in sorted(glob.glob("data/cache/camus_cv/fold*.npz"))]; print("folds", len(F))
cat = lambda k: np.concatenate([f[k] for f in F]); ef = cat("ef"); q = cat("quality"); idx = cat("idx")
z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); fill = lambda a: np.where(np.isnan(a), np.nanmedian(a), a)
S = {}
for tag, nm in (("pred", "predicted ED outline (automatic)"), ("hum", "human ED outline")):
    h, c, r = (fill(cat(f"{k}_{tag}")) for k in ("heads", "circuits", "cavity_ratio"))
    S[f"Cavity heads | {nm}"] = h; S[f"Circuits | {nm}"] = c; S[f"Heads + circuits fused | {nm}"] = z(h) + z(c)
    S[f"[tracker only] cavity ratio | {nm}"] = r; S[f"Heads + circuits + cavity ratio | {nm}"] = z(h) + z(c) + z(r)
# Baselines on the SAME patients (idx indexes the TRAIN+VAL concatenation used by camus_cv): supervised EchoNet model and EchoNet-trained zero-shot runs, scripts/camus_eval.py + eval_supervised_camus.py
zs = pd.read_csv("reports/camus/zeroshot.csv").iloc[idx].reset_index(drop=True); sup = pd.read_csv("reports/camus/supervised_echonet_zeroshot.csv").iloc[idx].reset_index(drop=True); assert (zs.name.values == sup.name.values).all()
S["[baseline] Supervised EchoNet-Dynamic model, zero-shot (-pred EF)"] = -sup.ef_pred.values
S["[baseline] Segmentation area ratio only, EchoNet-trained zero-shot"] = zs.seg_ratio.values
S["[baseline] Tracker only (EchoNet-trained, zero-shot) | predicted ED outline"] = zs.ratio_pred_raw.values
S["[baseline] Tracker only (EchoNet-trained, zero-shot) | human ED outline"] = zs.ratio_hum_raw.values
zm = pd.read_csv("reports/camus/zeroshot_method.csv").iloc[idx].reset_index(drop=True); assert (zm.name.values == sup.name.values).all()
for tag, nm in (("pred", "predicted ED outline (automatic)"), ("hum", "human ED outline")):
    h, c = fill(zm[f"heads_{tag}"].values), fill(zm[f"circuits_{tag}"].values)
    S[f"Cavity heads, EchoNet-trained zero-shot | {nm}"] = h; S[f"Circuits, EchoNet-trained zero-shot | {nm}"] = c; S[f"Heads + circuits fused, EchoNet-trained zero-shot | {nm}"] = z(h) + z(c)
rows = []; rng = np.random.default_rng(0)
defs = {"EF<40 vs >=50": ((ef < 40) | (ef >= 50), ef < 40), "EF<50 vs >=50": (np.ones(len(ef), bool), ef < 50)}
for dn, (keep, y) in defs.items():
    for n, s in S.items():
        a = roc_auc_score(y[keep], s[keep]); ii = np.nonzero(keep)[0]; bs = []
        for _ in range(1000):
            j = rng.choice(ii, len(ii))
            if y[j].min() != y[j].max():
                bs.append(roc_auc_score(y[j], s[j]))
        rows.append(dict(definition=dn, score=n, auroc=round(a, 3), lo=round(np.percentile(bs, 2.5), 3), hi=round(np.percentile(bs, 97.5), 3), n=int(keep.sum())))
df = pd.DataFrame(rows); df.to_csv("reports/camus/cv_results.csv", index=False); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70); print(df.to_string(index=False))
keep, y = defs["EF<40 vs >=50"]; print("\nBy image quality (EF<40 vs >=50), automatic outline:")
for qq in ("Good", "Medium", "Poor"):
    m = keep & (q == qq); print(qq, int(m.sum()), {n.split(" | ")[0]: round(roc_auc_score(y[m], s[m]), 3) for n, s in S.items() if n.endswith("(automatic)")})
print("predicted-ED outline Dice vs human (held-out):", round(float(np.mean(cat("human_dice_ed"))), 3))
