"""Train the amortised refiner to reproduce the 100-step per-video refinement (distillation) with a small label-free NCC term. Usage: python -m scripts.refiner_train [STEPS=6000]
Data data/cache/refiner_train.npz (normal adult TRAIN windows); the last 50 windows are held out for monitoring (end-point error of the refined fields in pixels). Output runs/refiner_adult.pt"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.losses.registration import ncc  # noqa: E402
from src.models.amortised_refiner import AmortisedRefiner  # noqa: E402
from src.models.warp import warp  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000; z = np.load("data/cache/refiner_train.npz"); X, D0, DR = z["x"], z["D0"], z["Dref"]; n = len(X); nv = 50; ntr = n - nv; torch.manual_seed(0)
net = AmortisedRefiner().cuda(); opt = torch.optim.Adam(net.parameters(), lr=3e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=3e-5); t0 = time.time()


def epe(a, b):
    return float(((a - b) ** 2).sum(1).sqrt().mean())


def evaluate():
    e0, e1 = [], []
    with torch.no_grad():
        for i in range(ntr, n):
            x = torch.from_numpy(X[i].astype(np.float32)).cuda(); d0 = torch.from_numpy(D0[i].astype(np.float32)).cuda(); dr = torch.from_numpy(DR[i].astype(np.float32)).cuda(); e0.append(epe(d0, dr)); e1.append(epe(net(x, d0), dr))
    return float(np.mean(e0)), float(np.mean(e1))


for s in range(STEPS):
    net.train(); i = np.random.randint(0, ntr, 4); loss = 0.0
    for j in i:
        x = torch.from_numpy(X[j].astype(np.float32)).cuda(); d0 = torch.from_numpy(D0[j].astype(np.float32)).cuda(); dr = torch.from_numpy(DR[j].astype(np.float32)).cuda(); d = net(x, d0)
        gd = lambda a: torch.cat([(a[..., :, 1:] - a[..., :, :-1]).flatten(1), (a[..., 1:, :] - a[..., :-1, :]).flatten(1)], 1)
        loss = loss + (d - dr).abs().mean() + 10.0 * (gd(d) - gd(dr)).abs().mean() + 0.05 * ncc(warp(x[0:1, None].expand(24, -1, -1, -1), d[1:]), x[1:, None], win=9)
    opt.zero_grad(); (loss / 4).backward(); opt.step(); sched.step()
    if s % 500 == 0 or s == STEPS - 1:
        net.eval(); print(f"step {s} loss {float(loss)/4:.4f} held-out EPE chained->ref {evaluate()[0]:.3f} px, refiner->ref {evaluate()[1]:.3f} px [{time.time()-t0:.0f}s]", flush=True)
torch.save(net.state_dict(), sys.argv[2] if len(sys.argv) > 2 else "runs/refiner_adult.pt")
