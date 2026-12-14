"""Predicted ED/ES outlines for the cached training cycles, from a segmentation network (no human outlines used downstream). Usage:
  python -m scripts.predict_train_masks SEGRUN N      writes data/cache/pred_masks_SEGRUN_N.npz (ed, es: (N,H,W) bool)
ED = cavity predicted on the first frame of each cached cycle, ES = on the last frame (largest connected component). If a prediction is
implausibly small (< 200 px) the union over the 3 nearest frames is used; if still small, a generic ellipse is used (counted and reported)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402


@torch.no_grad()
def main(run, n):
    n = int(n); tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", n)
    b, d = (int(v) for v in Path(f"runs/{run}/seg_cfg.txt").read_text().split()); net = SegUNet(base=b, depth=d).cuda(); net.load_state_dict(torch.load(f"runs/{run}/model.pt")); net.eval()
    yy, xx = np.mgrid[:112, :112]; ellipse = (((xx - 56) / 18.0) ** 2 + ((yy - 62) / 30.0) ** 2) < 1; ed, es, fb = [], [], 0
    for i in range(len(tr["cycle"])):
        x = std_frames(torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda()[:, None]); m = (torch.sigmoid(net(x)) > 0.5)[:, 0].cpu().numpy(); out = []
        for sl in (slice(0, 3), slice(-3, None)):
            mm = largest_component(m[sl.start if sl.start is not None else 0] if sl.start == 0 else m[-1])
            if mm.sum() < 200:
                mm = largest_component(m[sl].any(0))
            if mm.sum() < 200:
                mm = ellipse; fb += 1
            out.append(mm)
        ed.append(out[0]); es.append(out[1])
    np.savez(f"data/cache/pred_masks_{run}_{n}.npz", ed=np.stack(ed), es=np.stack(es)); print(run, n, "videos", len(ed), "generic-ellipse fallbacks", fb)
    dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
    print("evaluation only (human outlines): mean Dice ED %.3f  ES %.3f" % (np.mean([dice(a, b) for a, b in zip(ed, tr["ed"])]), np.mean([dice(a, b) for a, b in zip(es, tr["es"])])))


if __name__ == "__main__":
    main(*sys.argv[1:3])
