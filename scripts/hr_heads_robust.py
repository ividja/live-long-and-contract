"""Heart rate from the Noether heads after a linear detrend of the head trajectory (the raw trajectory is dominated by tracker drift over the clip), aligned and under the same simulated probe drift as scripts.hr_robust (same random stream, so the drifted clips are identical).
Output reports/hr/hr_heads_det.csv (name, ref, hd_det_none, hd_det_strong). Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_heads_robust"""
import cv2, numpy as np, pandas as pd, torch
from scipy.signal import detrend
from scripts.hr_estimate import load, read, best_lag
from scripts.hr_tracker import load_trk
from scripts.hr_hmcqu_ref import ITEMS
from scripts.hr_heads import Shared, run
from scripts.hr_robust import drift


def hr_q(q, fps):
    T = q.shape[1]; X = detrend(q.transpose(1, 0, 2).reshape(T, -1), axis=0, type="linear"); X = X - X.mean(0); a = np.array([np.mean(np.sum(X[:T - l] * X[l:], -1)) for l in range(int(.6 * T) + 2)]); a = a / (a[0] + 1e-9)
    l0 = max(2, int(round(60 * fps / 160))); l1 = min(int(round(60 * fps / 40)), int(.6 * T)); hi = min(l1, len(a) - 1)
    if hi <= l0 + 1: return np.nan
    lag, _ = best_lag(a, np.arange(l0, hi + 1)); return 60 * fps / lag


trk = load_trk("b32d4_edonly_s4000"); seg = load("adult_b48e40_c50"); head = Shared().cuda(); head.load_state_dict(torch.load("runs/v2seedhead_adult_s0.pt")); head.eval(); rng = np.random.default_rng(0); rows = []
for name, p, a, b in ITEMS:
    v, fps = read(p); v = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in v]); ref = 60 * fps / (b - a); _ = drift(v, 4, 3, rng); ws = drift(v, 8, 8, rng)  # mild is drawn to keep the stream identical to hr_robust
    r = dict(name=name, ref=ref)
    for lv, w in (("none", v), ("strong", ws)):
        q = run(w, trk, seg, head); r["hd_det_" + lv] = hr_q(q, fps) if q is not None else np.nan
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv("reports/hr/hr_heads_det.csv", index=False)
for k in ("hd_det_none", "hd_det_strong"):
    e = (df[k] - df.ref).abs(); print(k, "MAE %.1f within10 %.2f n %d" % (e.mean(), (e < 10).mean(), e.notna().sum()))
