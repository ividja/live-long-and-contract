"""Amortised refiner trained directly on the refinement ENERGY (label-free; the distillation version of scripts/refiner_train.py failed for the circuits): for each NORMAL adult TRAIN video the network (src/models/amortised_refiner.py) outputs ED-anchored fields D_t = chained field + residual and is trained to minimise
the same objective the per-video optimisation minimises: multi-scale local NCC(warp(ED frame, D_t), frame t) + smoothness + incompressibility in the wall band + fold penalty + temporal smoothness of the trajectory. Usage: TPN_NORMALS_ONLY=1 TPN_ALLOW_TEST=1 python -m scripts.refiner_train_energy [STEPS=6000] [OUT] [SRC=adult]
Output runs/refiner_adult_energy.pt"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import tracker_of  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.losses.registration import incompressibility, jacobian_det, ncc, smoothness  # noqa: E402
from src.models.amortised_refiner import AmortisedRefiner  # noqa: E402
from src.models.refine import chain_fields, gaussian_blur  # noqa: E402
from src.models.warp import warp  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000; OUT = sys.argv[2] if len(sys.argv) > 2 else "runs/refiner_adult_energy.pt"; SRC = sys.argv[3] if len(sys.argv) > 3 else "adult"; cyc, em, ef, _ = get(SRC, "train"); assert (ef >= 50).all(); n = len(em); print("train videos", n, flush=True)
trk = tracker_of(SRC); net = AmortisedRefiner().cuda(); opt = torch.optim.Adam(net.parameters(), lr=3e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=3e-5); torch.manual_seed(0); t0 = time.time()


def energy(x, D, band):
    T = len(x); tot = 0.0
    for sg in (4.0, 2.0, 0.0):
        x0 = gaussian_blur(x[0:1, None], sg).expand(T - 1, -1, -1, -1); xt = gaussian_blur(x[1:, None], sg); tot = tot + ncc(warp(x0, D[1:]), xt, win=9 + 2 * int(round(sg * 2)))
    Dt = D
    return tot + 0.5 * smoothness(D[1:]) + 20.0 * incompressibility(D[1:], band.expand(T - 1, -1, -1, -1)) + 100.0 * torch.relu(0.3 - jacobian_det(D[1:])).pow(2).mean() + 1.0 * (Dt[2:] - 2 * Dt[1:-1] + Dt[:-2]).pow(2).mean()


for s in range(STEPS):
    loss = 0.0
    for j in np.random.randint(0, n, 3):
        if em[j].sum() < 50:
            continue
        x = torch.from_numpy(cyc[j].astype(np.float32)).cuda(); band = torch.from_numpy(band_masks(em[j][None], 7)[0])[None, None].cuda()
        with torch.no_grad():
            D0 = chain_fields(predict_fields(trk, x))
        loss = loss + energy(x, net(x, D0), band)
    opt.zero_grad(); (loss / 3).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if s % 250 == 0 or s == STEPS - 1:
        print(f"step {s} energy {float(loss)/3:.4f} [{time.time()-t0:.0f}s]", flush=True)
torch.save(net.state_dict(), OUT)
