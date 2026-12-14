"""Per-segment motion features from a trained tracker. Usage:
  python -m scripts.p2_features TRACKER_RUN DATASET SPLIT N TAG [REFINE 0/1]     (DATASET: echonet | ped_a4c | ped_psax)
Writes data/cache/feats_TAG.npz with feats (N,6,T,3), cav (N,T) tracked cavity-area ratio vs ED, ef, key (patient id or file)."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import a4c_segments, ring_segments, segment_features  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


@torch.no_grad()
def main(run, dataset, split, n, tag, do_refine="0"):
    cfg = yaml.safe_load(open(f"runs/{run}/config.yaml"))
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda()
    model.load_state_dict(torch.load(f"runs/{run}/model.pt")); model.eval()
    data = load({"dataset": dataset, "data_seed": 0, "data_root": cfg["data_root"]}, split, int(n))
    bands = band_masks(data["ed"], cfg["band_k"]); segfn = ring_segments if dataset == "ped_psax" else a4c_segments
    feats, cav = [], []
    for i in range(len(data["cycle"])):
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()
        d = predict_fields(model, cyc); Ds = chain_fields(d)  # (T,2,H,W)
        if int(do_refine):  # per-video refinement, penalty region = ED-only wall ring (no ES information)
            with torch.enable_grad():
                Ds = refine(cyc, Ds, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
        seg, U, V = segfn(data["ed"][i], bands[i])
        feats.append(segment_features(Ds, seg, U, V))
        ed = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].cuda().expand(len(Ds), -1, -1, -1)
        cav.append((warp(ed, Ds).sum((1, 2, 3)) / ed[0].sum()).cpu().numpy())
    key = data["patient"] if "patient" in data else data["names"]
    np.savez(f"data/cache/feats_{tag}.npz", feats=np.stack(feats), cav=np.stack(cav), ef=data["ef"], key=key)
    F = np.stack(feats); print(tag, F.shape, "abs max", float(np.abs(F).max()), "videos with any |feature|>5:", int((np.abs(F) > 5).any(axis=(1, 2, 3)).sum()))
    assert np.abs(F).max() < 5, "extreme feature values: tracking field probably folded"


if __name__ == "__main__":
    main(*sys.argv[1:7])
