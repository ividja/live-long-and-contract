"""CAMUS loader (Leclerc et al., IEEE TMI 2019; CC BY-NC-SA 4.0). Layout: root/database_nifti/patientXXXX/ with
patientXXXX_{4CH,2CH}_{ED,ES,half_sequence}[_gt].nii.gz and Info_{view}.cfg, root/database_split/subgroup_{training,validation,testing}.txt.
half_sequence is the ED -> ES half beat (same kind of window as the EchoNet cycle). Only the ED and ES masks are human;
the masks inside half_sequence_gt are interpolated and are not used here. Label 1 = LV cavity.
Images are padded to a square (aspect kept) and resized to 112 x 112, then resampled to n_frames and z-scored like EchoNet."""
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

from .common import MissingDataError, resample_time, zscore


def read_cfg(p):
    d = {}
    for line in Path(p).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1); d[k.strip()] = v.strip()
    return d


def split_ids(root, split):
    f = Path(root) / "database_split" / f"subgroup_{ {'TRAIN': 'training', 'VAL': 'validation', 'TEST': 'testing'}[split] }.txt"
    if not f.exists():
        raise MissingDataError(f"CAMUS split file missing: {f}")
    return [l.strip() for l in f.read_text().split() if l.strip()]


def _square112(a, interp):
    """a (H,W) or (T,H,W) -> padded to square, resized to 112."""
    a = np.asarray(a); h, w = a.shape[-2:]; s = max(h, w); ph, pw = (s - h) // 2, (s - w) // 2
    pad = [(0, 0)] * (a.ndim - 2) + [(ph, s - h - ph), (pw, s - w - pw)]
    a = np.pad(a, pad)
    if a.ndim == 2:
        return cv2.resize(a, (112, 112), interpolation=interp)
    return np.stack([cv2.resize(f, (112, 112), interpolation=interp) for f in a])


def load_patient(root, pid, view="4CH", n_frames=25):
    d = Path(root) / "database_nifti" / pid; pre = d / f"{pid}_{view}_"
    cfg = read_cfg(d / f"Info_{view}.cfg")
    seq = np.asarray(nib.load(str(pre) + "half_sequence.nii.gz").dataobj).astype(np.float32).transpose(2, 1, 0)  # (T,H,W)
    ed = np.asarray(nib.load(str(pre) + "ED_gt.nii.gz").dataobj).T == 1
    es = np.asarray(nib.load(str(pre) + "ES_gt.nii.gz").dataobj).T == 1
    m = lambda x: _square112(x.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
    return {"cycle": zscore(resample_time(_square112(seq, cv2.INTER_AREA), n_frames)).astype(np.float32), "ed": m(ed), "es": m(es),
            "ef": float(cfg["EF"]), "quality": cfg["ImageQuality"], "frame_rate": float(cfg["FrameRate"]), "nframes": int(cfg["NbFrame"])}


def build_cache(root, split, out, view="4CH", n_frames=25):
    out = Path(out)
    if out.exists():
        return out
    ids = split_ids(root, split); rec = [load_patient(root, p, view, n_frames) for p in ids]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cycle=np.stack([r["cycle"] for r in rec]).astype(np.float16), ed=np.stack([r["ed"] for r in rec]), es=np.stack([r["es"] for r in rec]),
                        ef=np.array([r["ef"] for r in rec]), quality=np.array([r["quality"] for r in rec]), names=np.array(ids),
                        frame_rate=np.array([r["frame_rate"] for r in rec]), nframes=np.array([r["nframes"] for r in rec]))
    return out
