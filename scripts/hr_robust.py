"""Robustness of the heart-rate estimators to probe drift on HMC-QU: every frame gets a smooth random shift and rotation (random walk, low-pass), none / mild (max ~4 px, 3 deg) / strong (max ~8 px, 8 deg).
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_robust"""
import cv2, numpy as np, pandas as pd
from scripts.hr_estimate import load, read, estimate
from scripts.hr_tracker import load_trk, signals, hr_ac
from scripts.hr_hmcqu_ref import ITEMS

def drift(v, px, deg, rng):
    T = len(v); k = np.ones(9) / 9
    def walk(a):
        w = np.convolve(np.cumsum(rng.standard_normal(T)), k, mode="same"); w = w - w.mean(); return a * w / (np.abs(w).max() + 1e-9)
    dx, dy, r = walk(px), walk(px), walk(deg); out = []
    for t in range(T):
        M = cv2.getRotationMatrix2D((56, 56), r[t], 1.0); M[:, 2] += (dx[t], dy[t]); out.append(cv2.warpAffine(v[t], M, (112, 112), borderMode=cv2.BORDER_REFLECT))
    return np.stack(out)

if __name__ == "__main__":
    seg = load("adult_b48e40_c50"); trk = load_trk("b32d4_edonly_s4000"); rows = []; rng = np.random.default_rng(0)
    for name, p, a, b in ITEMS:
        v, fps = read(p); v = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in v]); ref = 60 * fps / (b - a)
        for lv, (px, dg) in {"none": (0, 0), "mild": (4, 3), "strong": (8, 8)}.items():
            w = v if lv == "none" else drift(v, px, dg, rng); e = estimate(w, fps, seg, (40, 160)); _, sp = signals(w, trk)
            rows.append(dict(name=name, level=lv, ref=ref, seg_ac=e["seg_ac"], ss=e["ss"], trk_spd=hr_ac(sp, fps)))
    df = pd.DataFrame(rows); df.to_csv("reports/hr/hr_robust_hmcqu.csv", index=False)
    for lv in ["none", "mild", "strong"]:
        d = df[df.level == lv]; print(lv, {k: "MAE %.1f (n %d, within10 %.2f)" % ((d[k] - d.ref).abs().mean(), d[k].notna().sum(), ((d[k] - d.ref).abs() < 10).mean()) for k in ["ss", "seg_ac", "trk_spd"]})
