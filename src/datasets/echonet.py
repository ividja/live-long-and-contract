"""EchoNet-Dynamic loader. Expected layout:
  root/FileList.csv  (FileName, EF, ..., NumberOfFrames, Split in TRAIN/VAL/TEST)
  root/VolumeTracings.csv (FileName, X1, Y1, X2, Y2, Frame)  -- 21 line segments per labelled frame (ED and ES)
  root/Videos/<FileName>.avi  (112x112)
Only two frames per video (ED and ES) are labelled, so a full ED->ES->ED beat is not available from labels.
The cycle used is the span between the two labelled frames in time order (the systolic or diastolic half), resampled to
n_frames. `first_is_ed` records which end is ED (the larger traced area).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import MissingDataError, resample_time, zscore


def load_index(root):
    root = Path(root)
    for f in ("FileList.csv", "VolumeTracings.csv", "Videos"):
        if not (root / f).exists():
            raise MissingDataError(f"EchoNet-Dynamic file missing: {root / f}")
    fl = pd.read_csv(root / "FileList.csv")
    tr = pd.read_csv(root / "VolumeTracings.csv")
    return fl, tr


def tracing_mask(rows, size=112):
    """rows: the 21 tracing rows of one frame. Row 0 is the long axis (apex to base midpoint) and is skipped; rows 1-20
    are chords whose endpoints (X1,Y1) / (X2,Y2) lie on the two walls. Polygon through them -> filled mask."""
    rows = rows.iloc[1:]
    p1 = rows[["X1", "Y1"]].to_numpy(); p2 = rows[["X2", "Y2"]].to_numpy()
    poly = np.concatenate([p1, p2[::-1]]).round().astype(np.int32)
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [poly], 1)
    return m.astype(bool)


def read_video(path):
    cap = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not fr:
        raise MissingDataError(f"Could not read video {path}")
    return np.stack(fr).astype(np.float32)


def load_video(root, fname, tracings, n_frames=25):
    """Returns dict with cycle (n_frames,112,112), mask at the two labelled frames, EF."""
    root = Path(root)
    name = fname if fname.endswith(".avi") else fname + ".avi"
    rows = tracings[tracings.FileName == name.replace(".avi", "") + ".avi"]
    frames = sorted(rows.Frame.unique())
    if len(frames) != 2:
        raise ValueError(f"{fname}: expected 2 labelled frames, got {len(frames)}")
    vid = read_video(root / "Videos" / name)
    f0, f1 = frames
    masks = [tracing_mask(rows[rows.Frame == f]) for f in (f0, f1)]
    areas = [m.sum() for m in masks]
    ed_first = areas[0] >= areas[1]
    return {"cycle": zscore(resample_time(vid[f0:f1 + 1], n_frames)).astype(np.float32),
            "mask_first": masks[0], "mask_last": masks[1], "first_is_ed": bool(ed_first), "file": name}
