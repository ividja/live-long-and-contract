"""Review: fixed-wedge (Eulerian) read-out on HMC-QU A4C. The whole ED cavity is carried to every frame by classical optical flow (Farneback, as scripts.rev_optflow_hmcqu) or by the cached learned-tracker fields (data/cache/hmcqu_windows.npz 'D'); ES = frame of the smallest carried area; wedge score = carried ES cavity inside the FIXED ED wedge / ED wedge area (high = little inward motion = suspect). Same wedges and label order as the circuit.
Usage: PYTHONPATH=. .venv/bin/python -m scripts.rev_flow_hmcqu_fixed -> reports/rev_baselines/fixed_wedge_hmcqu.npz (flow, tracker, L)"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from scripts.rev_optflow import u8w  # noqa: E402
from src.models.warp import warp  # noqa: E402

P6 = part("a4c"); W = np.load("data/cache/hmcqu_windows.npz"); win, edm, D = W["win"], W["ed"], W["D"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
FL = np.zeros((n, 6)); TR = np.zeros((n, 6))
for i in range(n):
    m = edm[i].astype(np.float32); wedge = np.asarray(P6(edm[i], m)[0], np.float32) > 0.5; H, Wd = m.shape; gy, gx = np.mgrid[0:H, 0:Wd].astype(np.float32)
    w = u8w(np.asarray(win[i], np.float32)); cur = m.copy(); frames = [m]
    for t in range(1, len(w)):
        fb = cv2.calcOpticalFlowFarneback(w[t], w[t - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0); cur = cv2.remap(cur, gx + fb[..., 0], gy + fb[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0); frames.append(cur)
    es = frames[int(np.argmin([x.sum() for x in frames]))]; FL[i] = [(es * wd).sum() / max(wd.sum(), 1) for wd in wedge]
    with torch.no_grad():
        mt = warp(torch.from_numpy(m)[None, None].expand(len(D[i]), 1, H, Wd).contiguous(), torch.from_numpy(D[i].astype(np.float32)))[:, 0].numpy()
    est = mt[int(mt.sum((1, 2)).argmin())]; TR[i] = [(est * wd).sum() / max(wd.sum(), 1) for wd in wedge]
al = lambda s: np.take_along_axis(s, A, 1); FL, TR = al(FL), al(TR)
from sklearn.metrics import roc_auc_score as AU
reg = lambda X: AU(L.ravel(), (X - X.mean(1, keepdims=True)).ravel())
print("fixed-wedge regional AUROC: flow", round(reg(FL), 3), " learned tracker (cached fields)", round(reg(TR), 3))
np.savez("reports/rev_baselines/fixed_wedge_hmcqu.npz", flow=FL, tracker=TR, L=L)
