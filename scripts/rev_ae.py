"""Review baseline: normal-only spatio-temporal autoencoder (unsupervised anomaly detection). A 3D convolutional autoencoder is trained to reconstruct the ED->ES windows of NORMAL training hearts of one source dataset (TPN_NORMALS_ONLY=1); the anomaly score of a test window is its mean squared reconstruction error (high = abnormal). Same windows, splits and seeds as our method; no outline, no EF label beyond the choice of normal training hearts.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_ae SEED SOURCE   -> reports/rev_baselines/ae_s{SEED}_{SRC}_{TGT}.npz (err, ef, group)"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402

SEED, src = int(sys.argv[1]), sys.argv[2]; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; OUT = Path("reports/rev_baselines"); OUT.mkdir(parents=True, exist_ok=True); DEV = "cuda"
TG = [t for t in DS if not (OUT / f"ae_s{SEED}_{src}_{t}.npz").exists()]
if not TG:
    raise SystemExit("all cells done")
torch.manual_seed(SEED); np.random.seed(SEED)


def blk(i, o, s):
    return nn.Sequential(nn.Conv3d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


def up(i, o):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False), nn.Conv3d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())


class AE(nn.Module):  # input 1 x 24 x 112 x 112 -> bottleneck 16 x 3 x 7 x 7 (2,352 values, 0.8 % of the input)
    def __init__(s):
        super().__init__(); s.e = nn.Sequential(blk(1, 16, 2), blk(16, 32, 2), blk(32, 64, 2), blk(64, 64, (1, 2, 2)), nn.Conv3d(64, 16, 1))
        s.d = nn.Sequential(nn.Conv3d(16, 64, 1), nn.GELU(), nn.Upsample(scale_factor=(1, 2, 2), mode="trilinear", align_corners=False), nn.Conv3d(64, 64, 3, 1, 1), nn.GELU(), up(64, 32), up(32, 16), up(16, 16), nn.Conv3d(16, 1, 3, 1, 1))

    def forward(s, x):
        return s.d(s.e(x))


prep = lambda c: torch.from_numpy(np.asarray(c, np.float32)[:24])[None]  # first 24 of the 25 frames (divisible by 8)
cyc, ed, ef, _ = get(src, "train"); X = torch.stack([prep(c) for c in cyc]).half(); print(src, "normal training windows", len(X), flush=True)
net = AE().to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); steps = 3000; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
for it in range(steps):
    b = X[torch.randint(0, len(X), (8,))].float().to(DEV); loss = ((net(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if it % 500 == 0:
        print(it, float(loss), flush=True)
net.eval(); del X
for tgt in TG:
    cy, em, efv, grp = get(tgt, "test"); err = np.zeros(len(cy))
    with torch.no_grad():
        for i in range(0, len(cy), 16):
            b = torch.stack([prep(c) for c in cy[i:i + 16]]).to(DEV); err[i:i + len(b)] = ((net(b) - b) ** 2).mean((1, 2, 3, 4)).cpu().numpy()
    np.savez(OUT / f"ae_s{SEED}_{src}_{tgt}.npz", err=err, ef=efv, group=np.asarray(grp).astype(str)); print(SEED, src, tgt, "done", flush=True)
