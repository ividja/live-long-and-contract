"""Image-based wall thickness (mean radial profile argmax, frozen on CAMUS TRAIN) for echo windows: h_img, h_img / r, plus tracked fac. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.wall_img_echo SOURCE train|val|test"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from scripts.wall_profile import TS, profiles, rays  # noqa: E402


def h_img(img, cav):
    ys, xs, nr = rays(cav)
    if len(ys) < 10:
        return np.nan, np.nan
    P, _, _ = profiles(img, ys, xs, nr); mp = ndi.gaussian_filter1d(P.mean(0), 2); k = 4 + int(np.argmax(mp[4:])); return float(TS[k]), float(TS[k] / np.sqrt(cav.sum() / np.pi))


if __name__ == "__main__":
    src, split = sys.argv[1], sys.argv[2]
    if split == "train":
        cy, em, ef, grp = get(src, "train"); assert (ef >= 50).all(); sub = np.array([i for i in np.random.default_rng(1).permutation(len(em))[:600] if em[i].sum() >= 50]); cy, em, ef, grp = cy[sub], em[sub], ef[sub], grp[sub]
    elif split == "val":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
    else:
        cy, em, ef, grp = get(src, "test")
    H = np.array([h_img(np.asarray(cy[i][0], np.float32), em[i]) if em[i].sum() >= 50 else (np.nan, np.nan) for i in range(len(em))]); np.savez(f"reports/phase3/ring/himg_{src}_{split}.npz", H=H, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, split, flush=True)
