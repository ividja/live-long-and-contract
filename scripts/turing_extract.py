"""Per-segment feature trajectories for the Turing (Boolean) phase. Usage: python -m scripts.turing_extract train|val|test   (test needs TPN_ALLOW_TEST=1 and is run only for the frozen configuration)
Label-free adult tracker lf_adult_trk (trained on NORMAL hearts only) + per-video refinement, the human ED outline, labelled ED->ES windows (matrix protocol); A4C segments: log det J, strain along, strain across of the 6 wall segments + the cavity-wedge area change -> (6,25,4).
train = 1,500 random NORMAL (EF >= 50%) adult TRAIN windows; val = all 1,275 adult VAL windows; test = all adult TEST windows. Output data/cache/turing_feats_{split}.npz (F, ef, ratio)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part, refined, tracker_of  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.warp import warp  # noqa: E402

split = sys.argv[1]
if split in ("test", "ped_a4c", "camus"):
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}
if split in ("ped_a4c", "camus"):  # transfer check: the target TEST windows (human ED outline, labelled ED->ES cycle), as in the matrix
    from scripts.matrix_ours import get
    cy, em, ef_, _ = get(split, "test"); d = dict(cycle=cy, ed=em, ef=ef_)
else:
    d = load(cfg, {"train": "TRAIN", "val": "VAL", "test": "TEST"}[split], 2500 if split == "train" else 1300)
idx = np.arange(len(d["ef"]))
if split == "train":
    idx = idx[d["ef"] >= 50]; idx = np.sort(np.random.default_rng(1).permutation(idx)[:1500])
trk = tracker_of("adult"); P = part("a4c"); F, R, ef = [], [], []
for n, i in enumerate(idx):
    m = d["ed"][i]
    if m.sum() < 50:
        continue
    x, D, band = refined(trk, d["cycle"][i], m); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    F.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); R.append(float(warp(e, D[-1:]).sum() / e.sum())); ef.append(float(d["ef"][i]))
    if n % 200 == 0:
        print(n, len(idx), flush=True)
np.savez(f"data/cache/turing_feats_{split}.npz", F=np.stack(F), ratio=np.array(R), ef=np.array(ef)); print("saved", len(F))
