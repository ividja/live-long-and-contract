"""ACDC TRAIN patients only (development; TEST untouched). Does regional heterogeneity of contraction separate MINF (regional infarct) from DCM (global) when both have low EF? Upper bound from the HUMAN masks:
per slice, 6 angular sectors around the ED cavity centroid (same partition as ring_segments: sector 0 starts at the image x axis); per sector the fractional cavity-area change ED->ES and the radial wall thickening
(mean myocardial radial extent ES/ED); heterogeneity = std across sectors; patient score = mean over the mid slices. Output reports/acdc/regional_oracle.csv"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

z = np.load("data/cache/acdc_train_sax.npz"); n = len(z["ef"]); H = 112; yy, xx = np.mgrid[:H, :H]; rows = []
for i in range(n):
    ed, es, edm, esm = z["ed"][i], z["es"][i], z["edm"][i], z["esm"][i]; ys, xs = np.nonzero(ed); cy, cx = ys.mean(), xs.mean()
    sec = np.minimum(((np.arctan2(yy - cy, xx - cx) % (2 * np.pi)) / (2 * np.pi) * 6).astype(int), 5); r = np.hypot(yy - cy, xx - cx)
    cav = []; thick = []
    for k in range(6):
        m = sec == k; a0, a1 = (ed & m).sum(), (es & m).sum(); cav.append(1 - a1 / max(a0, 1))
        t0, t1 = [(mm & m).sum() / max((mm & m & (r > 0)).sum() ** 0, 1) for mm in (edm, esm)]; thick.append(t1 / max(t0, 1) - 1)  # myocardial area ratio in sector (thickening proxy)
    rows.append(dict(patient=z["patient"][i], group=z["group"][i], ef=z["ef"][i], cav_mean=np.mean(cav), cav_std=np.std(cav), cav_min=np.min(cav), thick_mean=np.mean(thick), thick_std=np.std(thick)))
P = pd.DataFrame(rows).groupby("patient").agg({"group": "first", "ef": "first", "cav_mean": "mean", "cav_std": "mean", "cav_min": "mean", "thick_mean": "mean", "thick_std": "mean"})
P["cav_cv"] = P.cav_std / P.cav_mean.clip(lower=0.02); P["cav_min_rel"] = P.cav_min / P.cav_mean.clip(lower=0.02)
def auc(a, b, col, sign=1):
    s = P[P.group.isin([a, b])]; return round(roc_auc_score(s.group == a, sign * s[col]), 3), len(s)
out = []
for col in ("ef", "cav_mean", "cav_std", "cav_cv", "cav_min", "cav_min_rel", "thick_mean", "thick_std"):
    out.append(dict(score=col, MINF_vs_DCM=auc("MINF", "DCM", col)[0], MINF_vs_NOR=auc("MINF", "NOR", col)[0], DCM_vs_NOR=auc("DCM", "NOR", col)[0], HCM_vs_NOR=auc("HCM", "NOR", col)[0]))
df = pd.DataFrame(out); df.to_csv("reports/acdc/regional_oracle.csv", index=False); print(df.to_string(index=False)); print(P.groupby("group")[["ef", "cav_mean", "cav_std", "cav_cv"]].mean().round(3))
