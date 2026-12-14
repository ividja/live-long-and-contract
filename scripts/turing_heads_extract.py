"""Inputs and teacher outputs for the Boolean Noether heads (reports/phase3_heads_PREREG.md). Usage: python -m scripts.turing_heads_extract train|val|test|ped_a4c|camus   (test splits need TPN_ALLOW_TEST=1)
Label-free adult tracker lf_adult_trk + per-video refinement, human ED outline, labelled ED->ES windows (matrix protocol), A4C wedges. Per window: X = frames x tracked wedge footprints, average-pooled 8x -> (6,25,14,14) float16;
Q = the 3 floating label-free heads' (runs/lf_adult_heads_s{0,1,2}) per-frame quantities (3,6,25,4). train = 1,000 random NORMAL (EF >= 50%) adult TRAIN windows. Output data/cache/turing_heads_{split}.npz (X, Q, ef, group)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part, refined, tracker_of  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402

split = sys.argv[1]
if split != "train" and split != "val":
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}
if split in ("ped_a4c", "camus"):
    from scripts.matrix_ours import get
    cy, em, ef_, grp = get(split, "test"); d = dict(cycle=cy, ed=em, ef=ef_, group=grp)
else:
    d = load(cfg, {"train": "TRAIN", "val": "VAL", "test": "TEST"}[split], 2500 if split == "train" else 1300); d["group"] = np.arange(len(d["ef"]))
idx = np.arange(len(d["ef"]))
if split == "train":
    idx = idx[d["ef"] >= 50]; idx = np.sort(np.random.default_rng(1).permutation(idx)[:1000])
trk = tracker_of("adult"); P = part("a4c"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lf_adult_heads_s{s}/model.pt")); heads.append(h.eval())
X, Q, ef, G = [], [], [], []
for n, i in enumerate(idx):
    m = d["ed"][i]
    if m.sum() < 50:
        continue
    x, D, band = refined(trk, d["cycle"][i], m); wedge = torch.from_numpy(P(m, m.astype(np.float32))[0]).cuda()
    with torch.no_grad():
        mf = x[None] * sector_footprints(wedge, D.detach())  # (6,25,H,W)
        X.append(Fn.adaptive_avg_pool2d(mf, 14).half().cpu().numpy()); Q.append(np.stack([h(mf[None])[0].cpu().numpy() for h in heads])); ef.append(float(d["ef"][i])); G.append(d["group"][i])
    if n % 200 == 0:
        print(n, len(idx), flush=True)
np.savez(f"data/cache/turing_heads_{split}.npz", X=np.stack(X), Q=np.stack(Q).astype(np.float32), ef=np.array(ef), group=np.array(G)); print("saved", len(X))
