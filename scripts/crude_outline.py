"""Label-free crude LV-cavity outline: the dark blood pool inside a generic region prior (no labels from any dataset).
crude_cavity(frame): frame (H,W) float. Steps: blur, Otsu threshold inside a generic elliptical ROI (where the LV sits in an apical view),
dark connected region closest to the ROI centre, morphological clean-up, hole filling. Usage (diagnostic): python -m scripts.crude_outline [N]
prints Dice of the crude outline vs the human ED/ES outlines of N training videos (EVALUATION ONLY, no labels are used by the method)."""
import sys
from pathlib import Path

import cv2
import numpy as np

CENTER, RADII = (56, 62), (30, 42)  # generic prior: x, y centre and radii (pixels) of the region where the LV cavity usually lies in an apical view


def roi_mask(h=112, w=112):
    yy, xx = np.mgrid[:h, :w]; return (((xx - CENTER[0]) / RADII[0]) ** 2 + ((yy - CENTER[1]) / RADII[1]) ** 2) < 1


def crude_cavity(frame):
    h, w = frame.shape; f = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 2.0); roi = roi_mask(h, w)
    v = f[roi]; lo, hi = np.percentile(v, 1), np.percentile(v, 99); u8 = np.clip((f - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(u8[roi].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((u8 < thr) & roi).astype(np.uint8); dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dark)
    if n <= 1:
        return roi & False
    d = [np.hypot(cent[k][0] - CENTER[0], cent[k][1] - CENTER[1]) if stats[k, cv2.CC_STAT_AREA] > 150 else 1e9 for k in range(1, n)]
    k = 1 + int(np.argmin(d)); m = (lab == k).astype(np.uint8)
    ff = m.copy(); cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2); return (m | (ff == 0)).astype(bool)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.train_baseline import load
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500)
    dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
    ed = [dice(crude_cavity(tr["cycle"][i][0].astype(np.float32)), tr["ed"][i]) for i in range(n)]
    es = [dice(crude_cavity(tr["cycle"][i][-1].astype(np.float32)), tr["es"][i]) for i in range(n)]
    print(f"crude label-free outline vs human (evaluation only), {n} training videos: Dice ED {np.mean(ed):.3f} (median {np.median(ed):.3f}, >0.7 in {np.mean(np.array(ed) > 0.7):.0%})   ES {np.mean(es):.3f} (median {np.median(es):.3f})")
