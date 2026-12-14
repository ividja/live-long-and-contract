"""Noether inside the refined tracker: add a g-conservation term to the per-video refinement. Usage:
  python -m scripts.eval_refine_g G5_SEED N START LAM_G [LAM_G ...]
Tracker: trk6_s0 (fixed B) + refinement (100 steps/level, smooth 0.5, ED-only wall ring inc 20, fold 100). Reports tracking, shrinkage
recovered, correlation of tracked shrinkage with EF (evaluation only) with and without the g term."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_refine import metrics, summarize  # noqa: E402
from scripts.train_baseline import band_masks, dilate, load, predict_fields  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402


def main(seed, n, start, *lams):
    cfg = yaml.safe_load(open("runs/trk6_s0/config.yaml"))
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trk6_s0/model.pt")); model.eval()
    head = ConsHead(k=4).cuda(); head.load_state_dict(torch.load(f"runs/g5_s{seed}/model.pt")["head"]); head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    n, start = int(n), int(start)
    va = load({"data_seed": 0, "data_root": cfg["data_root"]}, "VAL", 300); va = {k: v[start:start + n] for k, v in va.items()}
    bands = band_masks(va["ed"], 7)
    for lam_g in [float(x) for x in lams]:
        R = []
        for i in range(n):
            cyc = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()
            wall = torch.from_numpy(dilate(va["ed"][i], 7).astype(np.float32)).cuda()[None, None]
            with torch.no_grad():
                D0 = chain_fields(predict_fields(model, cyc))
            D1 = refine(cyc, D0, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0,
                        g_fn=lambda x: head(x * wall), lam_g=lam_g)
            with torch.no_grad():
                R.append(metrics(D1, va, i, bands))
        m = summarize(R, va["ef"])
        print(f"g5 seed {seed} lam_g {lam_g:6.1f} | dice {m['dice']:.3f} hd95 {m['hd95']:.2f} drift {m['drift']:.3f} negJ {m['negj']:.3f}% | captured {m['captured']:.2f} corr(true) {m['corr_true']:.2f} corr(EF) {m['corr_EF']:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
