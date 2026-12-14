"""Features with a cavity-wedge channel (T1) from cached refined fields. Usage: python -m scripts.make_wedge_feats SPLIT TAG   (SPLIT: TRAIN|VAL)
Reads data/cache/fields_adult_{train|val}.npz; writes data/cache/feats_adultW_{train|val}.npz with feats (N,6,T,4) =
[log det J, strain u, strain v, cavity-wedge area change], cav (N,T), ef, key. Same segment definitions as p2_features (A4C slabs x walls)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.warp import warp  # noqa: E402


def main(split, n):
    tag = "train" if split == "TRAIN" else "val"
    data = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, split, int(n)); sfx = os.environ.get("TPN_SUFFIX", ""); F = dict(np.load(f"data/cache/fields_adult_{tag}{sfx}.npz"))
    idx = F["idx"]; bands = band_masks(data["ed"][idx], 7); feats, cav = [], []
    for k, i in enumerate(idx):
        Ds = torch.from_numpy(F["fields"][k].astype(np.float32)).cuda()
        seg, U, V = a4c_segments(data["ed"][i], bands[k]); wedge = a4c_segments(data["ed"][i], data["ed"][i].astype(np.float32))[0]
        feats.append(np.concatenate([segment_features(Ds, seg, U, V), cavity_wedge_features(Ds, wedge)], -1))
        e = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].cuda().expand(len(Ds), -1, -1, -1)
        cav.append((warp(e, Ds).sum((1, 2, 3)) / e[0].sum()).cpu().numpy())
    Fe = np.stack(feats); print(tag, Fe.shape, "abs max", float(np.abs(Fe).max())); assert np.abs(Fe).max() < 5
    np.savez(f"data/cache/feats_adultW_{tag}{sfx}.npz", feats=Fe, cav=np.stack(cav), ef=data["ef"][idx], key=data["names"][idx])


if __name__ == "__main__":
    main(*sys.argv[1:3])
