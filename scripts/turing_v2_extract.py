"""Inputs for the Boolean (Turing) distillation from the v2 Noether heads and Penrose circuits. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.turing_v2_extract SRC [TARGET ...]
Per window (v2 tracker of SRC, chained fields, the target's human ED outline and partition, ED->ES windows as the matrix): F (6,25,4) segment trajectories (circuit input), Q (3,6,25,4) the floating v2 heads' per-frame quantities (teachers), C (3,6,25,64,2,2) their pooled last-convolution features (the hybrid read-out's input), ef, group.
TARGET: train (up to 1,000 NORMAL windows of SRC's TRAIN split) | adult_val | adult | ped_a4c | camus | ped_psax | acdc. Output data/cache/th_{SRC}_{TARGET}_rv2.npz (the file pattern read by scripts.turing_y_train with TH_REFINE=v2, CIRC=_v2)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.v2_hc_train as T  # noqa: E402
from scripts.matrix_ours import FAMILY, ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402

src = sys.argv[1]; todo = sys.argv[2:] or (["train", "adult_val"] if src == "adult" else ["train"]) + ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; trk = T.tracker_v2(src); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_{src}_heads_s{s}/model.pt")); heads.append(h.eval())
for tgt in todo:
    out = f"data/cache/th_{src}_{tgt}_rv2.npz"
    if os.path.exists(out):
        continue
    if tgt == "train":
        cy, em, ef_, grp = get(src, "train"); assert (ef_ >= 50).all(); idx = np.sort(np.random.default_rng(1).permutation(len(em))[:1000]); fam = FAMILY[src]
    elif tgt == "adult_val":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef_, grp = d["cycle"], d["ed"], d["ef"].astype(float), np.arange(len(d["ef"])).astype(str); idx = np.arange(len(em)); fam = "a4c"
    else:
        cy, em, ef_, grp = get(tgt, "test"); idx = np.arange(len(em)); fam = FAMILY[tgt]
    P = T.part(fam); Fe, Q, C, ef, G = [], [], [], [], []
    for n, i in enumerate(idx):
        m = em[i]
        if m.sum() < 50:
            Fe.append(np.full((6, 25, 4), np.nan, np.float32)); Q.append(np.full((3, 6, 25, 4), np.nan, np.float32)); C.append(np.zeros((3, 6, 25, 64, 2, 2), np.float16)); ef.append(float(ef_[i])); G.append(grp[i]); continue
        x = torch.from_numpy(cy[i].astype(np.float32)).cuda(); band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x)); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; Fe.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); mf = x[None] * sector_footprints(torch.from_numpy(wedge).cuda(), D)
            Q.append(np.stack([h(mf[None])[0].cpu().numpy() for h in heads])); C.append(np.stack([Fn.adaptive_avg_pool2d(h.heads[0].f[:9](mf.reshape(-1, 1, *mf.shape[-2:])), 2).reshape(6, 25, 64, 2, 2).half().cpu().numpy() for h in heads]))
        ef.append(float(ef_[i])); G.append(grp[i])
        if n % 400 == 0:
            print(src, tgt, n, len(idx), flush=True)
    np.savez(out, F=np.stack(Fe), Q=np.stack(Q).astype(np.float32), C=np.stack(C), ef=np.array(ef), group=np.array(G)); print("saved", out, flush=True)
