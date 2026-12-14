"""BiomedParse ED outlines for the NORMAL training videos of CAMUS, pediatric PSAX and ACDC (adds to data/cache/bp_train_masks.npz). Usage: ... -m scripts.bp_train_masks2 export | ingest (between: run outline_external_runner.py on external/frames_trainbp2.npz -> masks_trainbp2.npz)"""
import hashlib
import sys

import numpy as np

sys.path.insert(0, ".")
from scripts.train_baseline import _load_raw  # noqa: E402

CF = [({"dataset": "camus"}, 400, "camus"), ({"dataset": "ped_psax", "data_seed": 0, "data_root": ""}, 3100, "ped_psax"), ({"dataset": "acdc"}, 0, "acdc")]


def u8(f):
    lo, hi = np.percentile(f, [1, 99]); return (255 * np.clip((f - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


if sys.argv[1] == "export":
    have = set(np.load("data/cache/bp_train_masks.npz")["hashes"]); seen, frames, hashes = set(have), [], []
    for cfg, n, name in CF:
        d = _load_raw(cfg, "TRAIN", n); ef = np.asarray(d["ef"]); keep = ef >= 50
        if "group" in d:
            keep = keep & (np.array([str(g) for g in d["group"]]) == "NOR")
        c = 0
        for i in np.where(keep)[0]:
            h = hashlib.md5(np.ascontiguousarray(d["cycle"][i][0]).tobytes()).hexdigest()
            if h not in seen:
                seen.add(h); frames.append(u8(d["cycle"][i][0])); hashes.append(h); c += 1
        print(name, "normal videos added", c, flush=True)
    np.savez("external/frames_trainbp2.npz", frames=np.stack(frames), hashes=np.array(hashes)); print("total", len(frames))
else:
    F = np.load("external/frames_trainbp2.npz"); M = np.load("external/masks_trainbp2.npz")["masks"]; Z = np.load("data/cache/bp_train_masks.npz"); assert len(M) == len(F["hashes"])
    np.savez_compressed("data/cache/bp_train_masks.npz", hashes=np.concatenate([Z["hashes"], F["hashes"]]), masks=np.concatenate([Z["masks"], M.astype(bool)])); print("merged", len(M), "new masks;", int((M.sum((1, 2)) < 50).sum()), "without outline")
