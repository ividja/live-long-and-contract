"""Boolean-substrate study, every source x target (reports/phase3_all_PREREG.md). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.turing_x_extract SRC [train|TARGET ...]
Source SRC's label-free chain (tracker lf_SRC_trk, heads lf_SRC_heads_s0-2; NORMAL hearts only) applied to the windows of a target (target's human ED outline, labelled ED->ES windows, the TARGET's segment partition, as in the matrix; cross-view targets included).
Per window: F (6,25,4) circuit features (segment strains + cavity-wedge area change), X (6,25,14,14) pooled frames x tracked footprints (float16), Q (3,6,25,4) the floating heads' per-frame quantities, C (3,6,25,64,2,2) the frozen heads' last conv features pooled to 2x2 (input of the hybrid Boolean readout). 'train' = up to 1,000 NORMAL windows of SRC's TRAIN split.
Output data/cache/tx_{SRC}_{TARGET|train}.npz (F, X, Q, ef, group)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert os.environ.get("TPN_NORMALS_ONLY") == "1" and os.environ.get("TPN_ALLOW_TEST") == "1"
from scripts.matrix_labelfree import part, refined, tracker_of  # noqa: E402
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402

src = sys.argv[1]; todo = sys.argv[2:] or (["adult_val"] if src == "adult" else []) + ["train", "adult", "ped_a4c", "camus", "ped_psax", "acdc"]
trk = tracker_of(src); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lf_{src}_heads_s{s}/model.pt")); heads.append(h.eval())
for tgt in todo:
    out = f"data/cache/tx_{src}_{tgt}.npz"
    if os.path.exists(out):
        continue
    if tgt == "train":
        cy, em, ef_, grp = get(src, "train"); assert (ef_ >= 50).all(); idx = np.sort(np.random.default_rng(1).permutation(len(em))[:1000]); fam = FAMILY[src]
    elif tgt == "adult_val":  # development split (adult VAL), only for freezing the Boolean configuration
        from scripts.matrix_ours import ROOT
        from scripts.train_baseline import load
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef_, grp = d["cycle"], d["ed"], d["ef"].astype(float), np.arange(len(d["ef"])).astype(str); idx = np.arange(len(em)); fam = "a4c"
    else:
        cy, em, ef_, grp = get(tgt, "test"); idx = np.arange(len(em)); fam = FAMILY[tgt]
    P = part(fam); F, X, Q, C, ef, G = [], [], [], [], [], []
    for n, i in enumerate(idx):
        m = em[i]
        if m.sum() < 50:  # no usable ED outline: keep a NaN slot so rows stay aligned with the matrix tables
            F.append(np.full((6, 25, 4), np.nan, np.float32)); X.append(np.zeros((6, 25, 14, 14), np.float16)); Q.append(np.full((3, 6, 25, 4), np.nan, np.float32)); C.append(np.zeros((3, 6, 25, 64, 2, 2), np.float16)); ef.append(float(ef_[i])); G.append(grp[i]); continue
        x, D, band = refined(trk, cy[i], m); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]
        with torch.no_grad():
            F.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32))
            mf = x[None] * sector_footprints(torch.from_numpy(wedge).cuda(), D.detach()); X.append(Fn.adaptive_avg_pool2d(mf, 14).half().cpu().numpy()); Q.append(np.stack([h(mf[None])[0].cpu().numpy() for h in heads])); C.append(np.stack([Fn.adaptive_avg_pool2d(h.heads[0].f[:9](mf.reshape(-1, 1, *mf.shape[-2:])), 2).reshape(6, 25, 64, 2, 2).half().cpu().numpy() for h in heads]))
        ef.append(float(ef_[i])); G.append(grp[i])
        if n % 200 == 0:
            print(src, tgt, n, len(idx), flush=True)
    np.savez(out, F=np.stack(F), X=np.stack(X), Q=np.stack(Q).astype(np.float32), C=np.stack(C), ef=np.array(ef), group=np.array(G)); print("saved", out, len(F), flush=True)
