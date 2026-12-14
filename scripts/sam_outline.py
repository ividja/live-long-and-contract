"""Segment Anything (ViT-B; trained on natural images, no echo labels) prompted by the crude label-free outline; diagnostic on cached val cycles.
Run in the isolated environment with: python -I scripts/sam_outline.py CHECKPOINT [N_VIDEOS]
Prompts (fixed in advance, not tuned): positive point = pixel of the crude mask farthest from its boundary; box = bounding box of the crude-mask pixels at
least 25% of that maximum distance from the boundary; mask = SAM's highest predicted-IoU output. Human outlines are used for the Dice evaluation only."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage
from segment_anything import SamPredictor, sam_model_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.crude_outline import crude_cavity  # noqa: E402


def to_rgb(frame):
    lo, hi = np.percentile(frame, 1), np.percentile(frame, 99); g = np.clip((frame - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8); return np.stack([g] * 3, -1)


def sam_mask(pred, frame, prior=None):
    crude = crude_cavity(frame) if prior is None else prior  # prior: an outline to take the prompts from (default: the crude one)
    if crude.sum() < 150:
        return crude, crude
    dt = ndimage.distance_transform_edt(crude); cy, cx = np.unravel_index(np.argmax(dt), dt.shape); core = dt >= 0.25 * dt.max(); ys, xs = np.nonzero(core)
    pred.set_image(to_rgb(frame)); box = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
    masks, scores, _ = pred.predict(point_coords=np.array([[cx, cy]]), point_labels=np.array([1]), box=box, multimask_output=True)
    return crude, masks[int(np.argmax(scores))]


if __name__ == "__main__":
    ck = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    z = np.load("data/cache/echonet_VAL_1300_s0.npz", allow_pickle=True); cyc, ed, es = z["cycle"], z["ed"], z["es"]
    sam = sam_model_registry["vit_b"](checkpoint=ck).cuda(); pred = SamPredictor(sam); dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
    gated = np.load(sys.argv[3]) if len(sys.argv) > 3 else None  # optional: prompts from motion-gated outlines (data/cache/gated_val.npz)
    R = []
    for k, i in enumerate(range(0, 2 * n, 2)):
        row = []
        for t, gt, key in ((0, ed[i], 'ed'), (-1, es[i], 'es')):
            prior = gated[key][k] if gated is not None else None
            c, m = sam_mask(pred, cyc[i][t].astype(np.float32), prior); row += [dice(c, gt), dice(m, gt)]
        R.append(row)
    R = np.array(R); print(f"{n} validation videos (human outlines for evaluation only): Dice ED prompt-source {R[:,0].mean():.3f} -> SAM {R[:,1].mean():.3f}   ES prompt-source {R[:,2].mean():.3f} -> SAM {R[:,3].mean():.3f}")
    print("SAM Dice > 0.8 at ED in %.0f%% of videos, at ES in %.0f%%" % (100 * (R[:, 1] > 0.8).mean(), 100 * (R[:, 3] > 0.8).mean()))
