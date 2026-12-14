"""ACDC outliner training data (TRAIN patients only): every slice of the ED and ES frames on the 256 x 256 canvas at 1.5 mm with the human cavity / myocardium masks, 5 folds by patient stratified by group.
Output data/cache/acdc_seg_train.npz: imgs (N,256,256) f16, m (N,2,256,256) bool, patient, z, kind (0 ED, 1 ES), fold."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import acdc  # noqa: E402

R = "data/acdc/ACDC/database"; pids = acdc.patients(R, "TRAIN"); cfgs = {p: acdc.read_cfg(Path(R) / "training" / p / "Info.cfg") for p in pids}; fold = {}
for g in ("NOR", "MINF", "DCM", "HCM", "RV"):
    for i, p in enumerate([p for p in pids if cfgs[p]["Group"] == g]):
        fold[p] = i % 5
I, M, P, Z, K, Fd = [], [], [], [], [], []
for p in pids:
    for kind, key in ((0, "ED"), (1, "ES")):
        f1 = int(cfgs[p][key]); img = acdc.canvas_images(R, "TRAIN", p, [f1 - 1])[:, 0]; gt = acdc.canvas_gt(R, "TRAIN", p, f1)
        for z in range(len(img)):
            I.append(img[z].astype(np.float16)); M.append(gt[z]); P.append(p); Z.append(z); K.append(kind); Fd.append(fold[p])
np.savez_compressed("data/cache/acdc_seg_train.npz", imgs=np.stack(I), m=np.stack(M), patient=np.array(P), z=np.array(Z), kind=np.array(K), fold=np.array(Fd)); print("slices", len(I), "with LV cavity", int(np.stack(M)[:, 0].any((1, 2)).sum()))
