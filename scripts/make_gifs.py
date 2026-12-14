"""Sanity check: save GIFs of 5 random cycles with segmentations overlaid. Usage:
  python scripts/make_gifs.py acdc DATA_ROOT OUT_DIR   |   python scripts/make_gifs.py echonet DATA_ROOT OUT_DIR"""
import random
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import acdc, echonet  # noqa: E402


def to_rgb(frame, mask=None, colour=(255, 0, 0)):
    g = np.clip((frame - frame.min()) / (np.ptp(frame) + 1e-6) * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([g] * 3, -1)
    if mask is not None:
        rgb[mask] = (0.6 * rgb[mask] + 0.4 * np.array(colour)).astype(np.uint8)
    return rgb


def main(kind, root, out, n=5, seed=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(seed)
    if kind == "acdc":
        ps = rnd.sample(acdc.patients(root, "TRAIN"), n)
        for p in ps:
            d = acdc.load_patient(p)
            fr = [to_rgb(f) for f in d["cycle"]]
            fr[0] = to_rgb(d["cycle"][0], d["seg_ed"] == 2)  # myocardium at ED
            imageio.mimsave(out / f"{d['patient']}_{d['group']}.gif", [np.hstack([f, to_rgb(d['cycle'][0], d['seg_ed'] == 2)]) for f in fr], duration=0.08)
    else:
        fl, tr = echonet.load_index(root)
        for f in rnd.sample(list(fl.FileName), n):
            d = echonet.load_video(root, f, tr)
            fr = [to_rgb(x) for x in d["cycle"]]
            fr[0] = to_rgb(d["cycle"][0], d["mask_first"]); fr[-1] = to_rgb(d["cycle"][-1], d["mask_last"])
            imageio.mimsave(out / f"{f}.gif", fr, duration=0.08)
    print(f"wrote {n} gifs to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
