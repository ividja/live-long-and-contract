"""EchoNet-Pediatric loader. Layout (per view V in A4C, PSAX): V/{FileList.csv, VolumeTracings.csv, Videos/*.avi}.
FileList: FileName, EF, Sex, Age, Weight, Height, Split (fold 0-9). VolumeTracings: one row per polygon vertex (X, Y, Frame);
two traced frames per video (ED, ES by larger/smaller area). Rows with Frame 'No Systolic'/'No Diastolic' mark a missing
annotation and such videos are dropped, as are videos whose tracing has fewer than 10 vertices.
Patient id = FileName prefix before the first '-'; folds never share a patient (checked). Our split: train folds 0-6,
val fold 7, test folds 8-9 (test untouched until a report). Videos are 112 x 112."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import MissingDataError, resample_time, zscore
from .echonet import read_video

SPLITS = {"TRAIN": range(0, 7), "VAL": [7], "TEST": [8, 9]}


def load_index(root, view):
    base = Path(root) / view
    for f in ("FileList.csv", "VolumeTracings.csv", "Videos"):
        if not (base / f).exists():
            raise MissingDataError(f"EchoNet-Pediatric file missing: {base / f}")
    fl = pd.read_csv(base / "FileList.csv")
    tr = pd.read_csv(base / "VolumeTracings.csv")
    tr["Frame"] = pd.to_numeric(tr.Frame, errors="coerce")
    missing = set(tr.FileName[tr.Frame.isna()])
    tr = tr.dropna(subset=["Frame"])
    n = tr.groupby(["FileName", "Frame"]).size().groupby("FileName").agg(["min", "count"])
    ok = set(n.index[(n["min"] >= 10) & (n["count"] == 2)]) - missing
    fl = fl[fl.FileName.isin(ok)].copy()
    fl["patient"] = fl.FileName.str.split("-").str[0]
    return fl, tr[tr.FileName.isin(ok)]


def split_files(fl, split):
    return fl[fl.Split.isin(list(SPLITS[split]))]


def polygon_mask(rows, size=112):
    pts = rows[["X", "Y"]].to_numpy().round().astype(np.int32)
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def load_video(root, view, fname, tracings, n_frames=25):
    rows = tracings[tracings.FileName == fname]
    f0, f1 = sorted(rows.Frame.unique())
    masks = [polygon_mask(rows[rows.Frame == f]) for f in (f0, f1)]
    vid = read_video(Path(root) / view / "Videos" / fname)
    return {"cycle": zscore(resample_time(vid[int(f0):int(f1) + 1], n_frames)).astype(np.float32),
            "mask_first": masks[0], "mask_last": masks[1], "first_is_ed": bool(masks[0].sum() >= masks[1].sum()), "file": fname}
