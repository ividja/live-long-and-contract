"""CAMUS 4CH ED images + ED myocardium (label 2) masks at 112x112 for validating image-based wall-thickness estimators. Output data/cache/camus_myo_ed_{train,val,test}.npz (img (n,112,112) float32 z-scored, cav (n,112,112), myo (n,112,112), names). Same square pad + resize as src.datasets.camus."""
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.camus import _square112, split_ids  # noqa: E402
import glob

root = "data/camus/CAMUS_public"; print("root", root)
for split in ("TRAIN", "VAL", "TEST"):
    ids = split_ids(root, split); I, C, M = [], [], []
    for pid in ids:
        pre = Path(root) / "database_nifti" / pid / f"{pid}_4CH_"; img = np.asarray(nib.load(str(pre) + "ED.nii.gz").dataobj).astype(np.float32).T; gt = np.asarray(nib.load(str(pre) + "ED_gt.nii.gz").dataobj).T
        im = _square112(img, cv2.INTER_AREA); im = (im - im.mean()) / (im.std() + 1e-6); I.append(im.astype(np.float32)); C.append(_square112((gt == 1).astype(np.uint8), cv2.INTER_NEAREST).astype(bool)); M.append(_square112((gt == 2).astype(np.uint8), cv2.INTER_NEAREST).astype(bool))
    np.savez_compressed(f"data/cache/camus_myo_ed_{split.lower()}.npz", img=np.stack(I), cav=np.stack(C), myo=np.stack(M), names=np.array(ids)); print(split, len(ids), flush=True)
