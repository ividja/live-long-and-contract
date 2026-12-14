"""Raw (un-normalised) 112 x 112 uint8 frames of the marked cardiac cycle of each usable HMC-QU A4C recording, for the supervised EchoNet (Ouyang) R(2+1)D baseline. Usage: python -m scripts.build_hmcqu_raw112
Same recordings and order as data/cache/hmcqu_feats_r100.npz (ok mask), plus 5-fold assignment (KFold shuffle seed 0 over the usable recordings, the same folds as the logistic-regression baseline in scripts.hmcqu_eval). Output data/cache/hmcqu_raw112.npz"""
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.hmcqu import a4c_table, read_video  # noqa: E402

R = "data/hmcqu_raw/extracted/HMC-QU Dataset-Kaggle v1.0"; tab = a4c_table(R); f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; assert [t["name"] for t in tab] == list(f["names"])
sel = [t for t, o in zip(tab, ok) if o]; fr = np.empty(len(sel), object)
for i, t in enumerate(sel):
    v = read_video(f"{R}/HMC-QU/A4C/{t['name']}.avi")[t["ref"]:t["end"] + 1]; fr[i] = np.stack([cv2.resize(cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_AREA) for x in v]).astype(np.uint8)
fold = np.zeros(len(sel), int)
for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(np.arange(len(sel)))):
    fold[te] = k
np.savez("data/cache/hmcqu_raw112.npz", frames=fr, labels=np.stack([t["labels"] for t in sel]), names=np.array([t["name"] for t in sel]), fold=fold); print("saved", len(sel))
