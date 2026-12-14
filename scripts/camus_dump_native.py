"""Dump CAMUS A4C ED->ES sequences at native frame count (112x112, raw 0-255 intensities, aspect kept by padding) for the standalone supervised-model script.
Usage: python scripts/camus_dump_native.py [TRAINVAL|TEST]   (default TRAINVAL = 450 patients). Output: data/cache/camus_native_4ch.npz / camus_native_test_4ch.npz"""
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import camus  # noqa: E402

R = "data/camus/CAMUS_public"; which = sys.argv[1] if len(sys.argv) > 1 else "TRAINVAL"; ids = camus.split_ids(R, "TEST") if which == "TEST" else camus.split_ids(R, "TRAIN") + camus.split_ids(R, "VAL"); seqs, ef, q = [], [], []
for p in ids:
    pre = f"{R}/database_nifti/{p}/{p}_4CH_"; cfg = camus.read_cfg(f"{R}/database_nifti/{p}/Info_4CH.cfg")
    a = np.asarray(nib.load(pre + "half_sequence.nii.gz").dataobj).astype(np.float32).transpose(2, 1, 0)
    seqs.append(np.clip(camus._square112(a, cv2.INTER_AREA), 0, 255).astype(np.uint8)); ef.append(float(cfg["EF"])); q.append(cfg["ImageQuality"])
np.savez_compressed("data/cache/camus_native_test_4ch.npz" if which == "TEST" else "data/cache/camus_native_4ch.npz", **{f"s{i}": s for i, s in enumerate(seqs)}, ef=np.array(ef), quality=np.array(q), names=np.array(ids), n=len(seqs))
print(len(seqs), min(len(s) for s in seqs), max(len(s) for s in seqs))
