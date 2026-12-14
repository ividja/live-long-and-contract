"""Cost of the per-video refinement variants (25 frames x 112 x 112): optimiser steps per blur level 100 / 20 / 5, amortised refiner (+5 steps). Run: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.cost_refine"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import tracker_of  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.models.amortised_refiner import AmortisedRefiner  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402

z = np.load("data/cache/camus_test_4ch.npz", allow_pickle=True); cyc, m = z["cycle"][0].astype(np.float32), z["ed"][0]; trk = tracker_of("adult"); x = torch.from_numpy(cyc).cuda(); band = torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda()
with torch.no_grad():
    D0 = chain_fields(predict_fields(trk, x))
REF = AmortisedRefiner().cuda().eval(); REF.load_state_dict(torch.load("runs/refiner_adult_v2.pt"))


def meas(fn, reps=3):
    with FlopCounterMode(display=False) as fc:
        fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t)
    return fc.get_total_flops() / 2e9, sorted(ts)[len(ts) // 2] * 1e3


R = lambda D, k: refine(x, D, steps=k, lam=0.5, inc_mask=band, lam_inc=20.0, lam_fold=100.0)
for name, fn in (("100 steps", lambda: R(D0, 100)), ("20 steps", lambda: R(D0, 20)), ("5 steps", lambda: R(D0, 5)), ("refiner only", lambda: REF(x, D0)), ("refiner + 5 steps", lambda: R(REF(x, D0).detach(), 5))):
    g, t = meas(fn); print(f"{name}: {g:.1f} GMACs (counted), {t:.0f} ms")
