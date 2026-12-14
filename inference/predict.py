"""Score one heart from a video.
Usage: PYTHONPATH=. python -m inference.predict VIDEO --model llc_camus.pt [--ed 0 --es 12] [--outline ed_mask.png] [--out result.png]
VIDEO: .avi / .mp4 / .npy (T,H,W). ED and ES frames: given, or found from the U-Net cavity-area curve. ED outline: a binary image of the video's size, or predicted by the U-Net.
Research use only; not for clinical decisions."""
import argparse
import json

import cv2
import numpy as np

from inference.core import Bundle
from inference.preprocess import find_ed_es, read_video, square112, window


def draw(win, res, path):
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    z = res["wedge_z_relative"]; M = np.full(res["ed_mask"].shape, np.nan)
    for w, v in zip(res["wedges"], z):
        M[w > 0.5] = v
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
    for a, img, t in ((ax[0], win[0], "ED frame and outline"), (ax[1], win[0], "Circuit wedge score (relative)")):
        a.imshow(img, cmap="gray"); a.axis("off"); a.set_title(t, fontsize=9)
    ax[0].contour(res["ed_mask"], levels=[0.5], colors="#f0c14b", linewidths=1.2)
    im = ax[1].imshow(M, cmap="coolwarm", norm=TwoSlopeNorm(0, -max(1e-3, np.nanmax(np.abs(z))), max(1e-3, np.nanmax(np.abs(z)))), alpha=0.75)
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="higher = less motion than normal")
    fig.suptitle(f"Area change (optical flow) {res['area_change_flow']:.2f}  |  {res['deficit_percentile_in_normals']:.0f}% of normal training hearts contract less  |  deviation {res['deviation']:.1f}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video"); p.add_argument("--model", required=True, help="path to llc_camus.pt / llc_acdc.pt"); p.add_argument("--ed", type=int); p.add_argument("--es", type=int)
    p.add_argument("--outline", help="binary ED outline image (same size as the video frames)"); p.add_argument("--out", help="write a figure (.png)"); p.add_argument("--device", default="cpu")
    a = p.parse_args(); bd = Bundle(a.model, a.device); f112 = square112(read_video(a.video))
    ed, es = (a.ed, a.es) if a.ed is not None and a.es is not None else find_ed_es(f112, bd.unet_area_curve)
    win = window(f112, ed, es); mask = None
    if a.outline:
        m = cv2.imread(a.outline, cv2.IMREAD_GRAYSCALE); mask = square112(m[None].astype(np.float32))[0] > 127
    res = bd.score(win, mask)
    out = {k: (v.round(3).tolist() if isinstance(v, np.ndarray) and v.ndim == 1 else round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ("ed_mask", "wedges")}
    out.update(ed_frame=ed, es_frame=es, model=bd.meta["name"]); print(json.dumps(out, indent=1))
    if a.out:
        draw(win, res, a.out)


if __name__ == "__main__":
    main()
