"""Review baseline: regional wall-motion localisation on HMC-QU with classical optical flow (Farneback, no training). Each of the six ED cavity wedges (same wedges and segment order as the circuit) is warped through the beat; wedge score = area ratio at the frame of peak contraction (high = little contraction = suspect). Regional AUROC as in the paper (scores centred per recording).
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_optflow_hmcqu -> reports/rev_baselines/optflow_hmcqu.npz"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from scripts.rev_optflow import u8w  # noqa: E402

P6 = part("a4c"); W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
S = np.zeros((n, 6)); Smean = np.zeros((n, 6))
for i in range(n):
    w = u8w(np.asarray(win[i], np.float32)); m = edm[i]; wedge = np.asarray(P6(m, m.astype(np.float32))[0], np.float32)  # (6, H, W)
    H, Wd = m.shape; gy, gx = np.mgrid[0:H, 0:Wd].astype(np.float32); cur = wedge.copy(); a0 = wedge.reshape(6, -1).sum(1) + 1e-6; R = [np.ones(6)]
    for t in range(1, len(w)):
        fb = cv2.calcOpticalFlowFarneback(w[t], w[t - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        cur = np.stack([cv2.remap(c, gx + fb[..., 0], gy + fb[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for c in cur]); R.append(cur.reshape(6, -1).sum(1) / a0)
    R = np.array(R); S[i] = R.min(0); Smean[i] = R.mean(0)
al = lambda s: np.take_along_axis(s, A, 1); S, Smean = al(S), al(Smean)
from sklearn.metrics import roc_auc_score as AU
reg = lambda X: AU(L.ravel(), (X - X.mean(1, keepdims=True)).ravel())
print("regional AUROC, peak:", round(reg(S), 3), " beat mean:", round(reg(Smean), 3), " n =", n)
Path("reports/rev_baselines").mkdir(exist_ok=True, parents=True); np.savez("reports/rev_baselines/optflow_hmcqu.npz", peak=S, mean=Smean, L=L)
