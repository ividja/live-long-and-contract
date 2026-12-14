"""Review baseline: classical optical flow (Farneback, OpenCV; no training, no labels) chained over the ED->ES window warps the human ED outline; score = area of the warped outline at the last frame / ED area (the same read-out as our tracker, with the learned tracker replaced by optical flow). Source-independent, so one value per target window.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_optflow  -> reports/rev_baselines/optflow_{TGT}.npz (fac, ef, group)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402

OUT = Path("reports/rev_baselines"); OUT.mkdir(parents=True, exist_ok=True)


def u8w(win):
    lo, hi = np.percentile(win, [1, 99]); return (255 * np.clip((win - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


def track(win, m):
    w = u8w(np.asarray(win, np.float32)); H, W = m.shape; gy, gx = np.mgrid[0:H, 0:W].astype(np.float32); cur = m.astype(np.float32)
    for t in range(1, len(w)):
        fb = cv2.calcOpticalFlowFarneback(w[t], w[t - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)  # flow from frame t back to t-1: pull the mask forward
        cur = cv2.remap(cur, gx + fb[..., 0], gy + fb[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(cur.sum() / m.sum())


for tgt in ("adult", "ped_a4c", "camus", "ped_psax", "acdc"):
    if (OUT / f"optflow_{tgt}.npz").exists():
        continue
    cy, em, ef, grp = get(tgt, "test"); fac = np.full(len(cy), np.nan)
    for i in range(len(cy)):
        if em[i].sum() >= 50:
            fac[i] = track(cy[i], em[i])
    np.savez(OUT / f"optflow_{tgt}.npz", fac=fac, ef=ef, group=np.asarray(grp).astype(str)); print(tgt, "done", flush=True)
