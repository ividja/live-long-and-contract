"""Inputs for the PURE Boolean heads: masked frames (frame x tracked wedge footprint) average-pooled to 56 x 56 (float16) and the floating heads' per-frame quantities. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.turing_h_extract SRC TARGET REFINE
TARGET train | adult_val | adult | ped_a4c | camus | ped_psax | acdc (as scripts.turing_x_extract); REFINE = optimiser steps per blur level of the per-video refinement (20 = the cheaper pipeline, 100 = the original) or 'net' (amortised refiner runs/refiner_adult*.pt via env REFINER).
Output data/cache/th_{SRC}_{TARGET}_r{REFINE}.npz (X56 (n,6,25,56,56) f16, Q (n,3,6,25,4), F (n,6,25,4) circuit features, C (3,6,25,64,2,2) the frozen heads' last-conv features pooled 2x2 (hybrid read-out input), ef, group)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert os.environ.get("TPN_NORMALS_ONLY") == "1" and os.environ.get("TPN_ALLOW_TEST") == "1"
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.matrix_ours import FAMILY, ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402

src, tgt, R = sys.argv[1], sys.argv[2], sys.argv[3]; out = f"data/cache/th_{src}_{tgt}_r{R}.npz"
if os.path.exists(out):
    sys.exit()
trk = tracker_of(src); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lf_{src}_heads_s{s}/model.pt")); heads.append(h.eval())
if R == "net":
    from src.models.amortised_refiner import AmortisedRefiner
    REF = AmortisedRefiner().cuda().eval(); REF.load_state_dict(torch.load(os.environ.get("REFINER", "runs/refiner_adult_v2.pt")))
if tgt == "train":
    cy, em, ef_, grp = get(src, "train"); assert (ef_ >= 50).all(); idx = np.sort(np.random.default_rng(1).permutation(len(em))[:1000]); fam = FAMILY[src]
elif tgt == "adult_val":
    d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef_, grp = d["cycle"], d["ed"], d["ef"].astype(float), np.arange(len(d["ef"])).astype(str); idx = np.arange(len(em)); fam = "a4c"
else:
    cy, em, ef_, grp = get(tgt, "test"); idx = np.arange(len(em)); fam = FAMILY[tgt]
P = part(fam); X, Q, Fe, C, ef, G = [], [], [], [], [], []
for n, i in enumerate(idx):
    m = em[i]
    if m.sum() < 50:
        X.append(np.zeros((1,), np.float16) if os.environ.get('NOX56') else np.zeros((6, 25, 56, 56), np.float16)); Q.append(np.full((3, 6, 25, 4), np.nan, np.float32)); Fe.append(np.full((6, 25, 4), np.nan, np.float32)); C.append(np.zeros((3, 6, 25, 64, 2, 2), np.float16)); ef.append(float(ef_[i])); G.append(grp[i]); continue
    x = torch.from_numpy(cy[i].astype(np.float32)).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
        if R == "net":
            D = REF(x, D)
    if R not in ("net", "0"):
        D = refine(x, D, steps=int(R), lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]
    with torch.no_grad():
        Fe.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); mf = x[None] * sector_footprints(torch.from_numpy(wedge).cuda(), D)
        X.append(Fn.adaptive_avg_pool2d(mf, 56).half().cpu().numpy() if not os.environ.get('NOX56') else np.zeros((1,), np.float16)); Q.append(np.stack([h(mf[None])[0].cpu().numpy() for h in heads])); C.append(np.stack([Fn.adaptive_avg_pool2d(h.heads[0].f[:9](mf.reshape(-1, 1, *mf.shape[-2:])), 2).reshape(6, 25, 64, 2, 2).half().cpu().numpy() for h in heads]))
    ef.append(float(ef_[i])); G.append(grp[i])
    if n % 200 == 0:
        print(src, tgt, n, len(idx), flush=True)
np.savez(out, X56=np.stack(X), Q=np.stack(Q).astype(np.float32), F=np.stack(Fe), C=np.stack(C), ef=np.array(ef), group=np.array(G)); print("saved", out)
