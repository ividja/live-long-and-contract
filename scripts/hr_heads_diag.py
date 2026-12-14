"""Why do the Noether heads give a poor heart rate? Saves the head trajectories q (6 wedges, T, 4) of every HMC-QU clip and tests estimators (no training).
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_heads_diag"""
import cv2, numpy as np, torch
from scripts.hr_estimate import load, read
from scripts.hr_tracker import load_trk
from scripts.hr_hmcqu_ref import ITEMS
from scripts.hr_heads import Shared, run

trk = load_trk("b32d4_edonly_s4000"); seg = load("adult_b48e40_c50"); head = Shared().cuda(); head.load_state_dict(torch.load("runs/v2seedhead_adult_s0.pt")); head.eval(); Q = {}
for name, p, a, b in ITEMS:
    v, fps = read(p); v = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in v]); q = run(v, trk, seg, head)
    if q is not None: Q[name] = dict(q=q, fps=fps, ref=60 * fps / (b - a))
np.save("reports/hr/hr_heads_q.npy", Q, allow_pickle=True); print(len(Q), "saved")
