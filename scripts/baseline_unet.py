"""Supervised segmentation baseline (EchoNet-Dynamic style): a U-Net trained with the HUMAN ED and ES masks of ALL training hearts (normal and abnormal) of SOURCE, EF-like score = 1 - min_t A_t / A_0 from the predicted masks of every window frame (area ratio; higher = better contraction), evaluated on the test windows of all five datasets (ACDC: patient mean). Same SegUNet (base 48, depth 4) as the label-free segmenter, 25 epochs.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 .venv/bin/python -m scripts.baseline_unet SOURCE -> reports/phase4/matrix_bl/unet_{SOURCE}_{TARGET}.csv (pred = 100 x EF-like score)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

import os
src = sys.argv[1]; EP = 25; SEED = int(os.environ.get('SEED', '0')); TAG = 'unet' if SEED == 0 else f'unet-s{SEED}'; DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]
d = {"adult": lambda: load({"data_seed": 0, "data_root": ROOT}, "TRAIN", 2500), "camus": lambda: load({"dataset": "camus"}, "TRAIN", 400), "acdc": lambda: load({"dataset": "acdc"}, "TRAIN", 0)}.get(src, lambda: load({"dataset": src, "data_seed": 0, "data_root": ""}, "TRAIN", 3100))()
X = np.concatenate([np.asarray(d["cycle"][:, 0], np.float32), np.asarray(d["cycle"][:, -1], np.float32)]); Y = np.concatenate([np.asarray(d["ed"], np.float32), np.asarray(d["es"], np.float32)]); keep = Y.sum((1, 2)) > 20; X, Y = X[keep], Y[keep]; print(src, "training frames", len(X), "hearts incl. abnormal (EF min %.0f)" % float(np.min(d["ef"])), flush=True)
torch.manual_seed(SEED); np.random.seed(SEED); net = SegUNet(in_ch=1, base=48, depth=4).cuda(); opt = torch.optim.Adam(net.parameters(), lr=1e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (len(X) // 32), eta_min=1e-5)
for ep in range(EP):
    p = np.random.permutation(len(X)); net.train()
    for b in range(0, len(p) - 31, 32):
        j = p[b:b + 32]; x = torch.from_numpy(X[j])[:, None].cuda(); y = torch.from_numpy(Y[j])[:, None].cuda(); sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(sh), (2, 3)); y = torch.roll(y, tuple(sh), (2, 3)); x = x * (0.85 + 0.3 * torch.rand(len(j), 1, 1, 1, device="cuda")) + 0.1 * torch.randn(len(j), 1, 1, 1, device="cuda")
        o = net(x); pr = torch.sigmoid(o); loss = Fn.binary_cross_entropy_with_logits(o, y) + 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"epoch {ep + 1} loss {loss.item():.3f}", flush=True)
net.eval()
for tgt in DS:
    cy, em, ef, grp = get(tgt, "test"); P = np.full(len(cy), np.nan)
    with torch.no_grad():
        for i in range(len(cy)):
            x = torch.from_numpy(np.asarray(cy[i], np.float32))[:, None].cuda(); a = (torch.sigmoid(net(x))[:, 0] > 0.5).sum((1, 2)).cpu().numpy().astype(float)
            if a[0] > 20:
                P[i] = 100 * (1 - a.min() / a[0])
    df = pd.DataFrame(dict(patient=np.asarray(grp).astype(str), ef=ef, pred=P))
    if tgt == "acdc":
        df = df.groupby("patient").mean().reset_index()
    df["group"] = df["patient"]; df.to_csv(f"reports/phase4/matrix_bl/{TAG}_{src}_{tgt}.csv", index=False); print("predicted", tgt, len(df), flush=True)
print("done")
