"""BiomedParse ED outlines for the NORMAL training videos (EF >= 50) of the adult (caches of 7000 and 2500 videos) and pediatric A4C (3100) sources, so that the whole pipeline can be trained without human outlines.
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.bp_train_masks export | ingest   (between the two: run scripts/outline_external_runner.py in external/BiomedParse on external/frames_trainbp.npz -> external/masks_trainbp.npz)"""
import hashlib
import sys

import numpy as np

sys.path.insert(0, ".")
from scripts.train_baseline import _load_raw  # noqa: E402

CF = [({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, 7000), ({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, 2500), ({"dataset": "ped_a4c", "data_seed": 0, "data_root": ""}, 3100)]


def u8(f):
    lo, hi = np.percentile(f, [1, 99]); return (255 * np.clip((f - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


if sys.argv[1] == "export":
    seen, frames, hashes = set(), [], []
    for cfg, n in CF:
        d = _load_raw(cfg, "TRAIN", n); ef = np.asarray(d["ef"]); cnt = 0
        for i in np.where(ef >= 50)[0]:
            h = hashlib.md5(np.ascontiguousarray(d["cycle"][i][0]).tobytes()).hexdigest()
            if h not in seen:
                seen.add(h); frames.append(u8(d["cycle"][i][0])); hashes.append(h); cnt += 1
        print(cfg.get("dataset", "adult"), n, "normal videos added", cnt, flush=True)
    np.savez("external/frames_trainbp.npz", frames=np.stack(frames), hashes=np.array(hashes)); print("total", len(frames))
else:
    F = np.load("external/frames_trainbp.npz"); M = np.load("external/masks_trainbp.npz")["masks"]; assert len(M) == len(F["hashes"])
    np.savez_compressed("data/cache/bp_train_masks.npz", hashes=F["hashes"], masks=M.astype(bool)); print("saved", len(M), "masks;", int((M.sum((1, 2)) < 50).sum()), "without outline")
