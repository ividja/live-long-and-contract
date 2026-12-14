"""Raw 112 x 112 uint8 cycle frames of the 160 HMC-QU A2C recordings for the EchoNet (Ouyang) baselines + 5 folds (KFold shuffle seed 0). Output data/cache/hmcqu_a2c_raw112.npz (frames, labels, names, fold). Run the baselines with HMCQU_RAW=data/cache/hmcqu_a2c_raw112.npz scripts/hmcqu_ouyang.py (zeroshot | cv)."""
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.hmcqu import a2c_table, read_video_ffmpeg  # noqa: E402

R = "data/hmcqu_raw/extracted/HMC-QU Dataset-Kaggle v1.0"; tab = a2c_table(R); fr = np.empty(len(tab), object)
for i, t in enumerate(tab):
    v = read_video_ffmpeg(t["path"])[t["ref"]:t["end"] + 1]; fr[i] = np.stack([cv2.resize(cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_AREA) for x in v]).astype(np.uint8)
fold = np.zeros(len(tab), int)
for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(np.arange(len(tab)))):
    fold[te] = k
np.savez("data/cache/hmcqu_a2c_raw112.npz", frames=fr, labels=np.stack([t["labels"] for t in tab]), names=np.array([t["name"] for t in tab]), fold=fold); print("saved", len(tab))
