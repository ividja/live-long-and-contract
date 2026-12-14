"""Segment feature trajectories F (6 segments x 25 frames x 4) of the chained v2-tracker field plus the tracked area curve (25), for the dynamics (DMD / oscillator) fingerprint. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.dmd_extract SOURCE train|val|test
Output reports/phase3/dmd/{SOURCE}_{split}.npz (F (n,6,25,4), area (n,25), ef, group)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.v2_hc_train as T  # noqa: E402
from scripts.matrix_ours import FAMILY, ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

if __name__ == "__main__":
    src, split = sys.argv[1], sys.argv[2]; trk = T.tracker_v2(src); T.P = T.part(FAMILY[src]); Path("reports/phase3/dmd").mkdir(parents=True, exist_ok=True)
    if split == "train":
        cy, em, ef, grp = get(src, "train"); assert (ef >= 50).all(); sub = np.array([i for i in np.random.default_rng(1).permutation(len(em))[:600] if em[i].sum() >= 50]); cy, em, ef, grp = cy[sub], em[sub], ef[sub], grp[sub]
    elif split == "val":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
    else:
        cy, em, ef, grp = get(src, "test")
    n = len(em); F = np.full((n, 6, 25, 4), np.nan, np.float32); AR = np.full((n, 25), np.nan, np.float32)
    for i in range(n):
        if em[i].sum() < 50:
            continue
        x = torch.from_numpy(cy[i].astype(np.float32)).cuda(); band = band_masks(em[i][None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x)); sg, U, V = T.P(em[i], band); wedge = T.P(em[i], em[i].astype(np.float32))[0]; F[i] = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1); e = torch.from_numpy(em[i].astype(np.float32))[None, None].cuda(); AR[i] = (warp(e.expand(len(D), -1, -1, -1), D).flatten(1).sum(1) / e.sum()).cpu().numpy()
    np.savez(f"reports/phase3/dmd/{src}_{split}.npz", F=F, area=AR, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, split, flush=True)
