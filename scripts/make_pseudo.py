"""Pseudo-labels for later frames: the human ED outline carried to frames t = 6, 12, 18, 24 by the refined tracker (trk6_s0, baseline refinement
settings). First N_VIDEOS training videos. Saves data/cache/pseudo_masks_train.npz (masks (N,4,H,W) bool, frames)."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def main(n):
    n = int(n); cfg = yaml.safe_load(open("runs/trk6_s0/config.yaml"))
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trk6_s0/model.pt")); model.eval()
    tr = load({"data_seed": 0, "data_root": cfg["data_root"]}, "TRAIN", 7000); bands = band_masks(tr["ed"][:n], 7); frames = [6, 12, 18, 24]; out = []
    for i in range(n):
        cyc = torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(model, cyc))
        D = refine(cyc, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
        e = torch.from_numpy(tr["ed"][i].astype(np.float32))[None, None].cuda().expand(len(frames), -1, -1, -1).contiguous()
        out.append((warp(e, D[frames]) > 0.5)[:, 0].cpu().numpy())
        if i % 500 == 0:
            print(i, n, flush=True)
    np.savez("data/cache/pseudo_masks_train.npz", masks=np.stack(out), frames=np.array(frames)); print("saved", len(out))


if __name__ == "__main__":
    main(sys.argv[1])
