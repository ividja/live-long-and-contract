"""Weakly supervised LV cavity segmentation. Usage: python scripts/train_seg.py NAME MODE [STEPS] [BASE] [DEPTH]
MODE sup: REFERENCE ONLY, b1 plus the human ES outline.
MODE b1: trained on ED frames with their human ED outline only (no ES outline, no EF/disease labels).
MODE b2: b1 plus later frames (t = 6, 12, 18, 24) whose masks are the ED outline carried forward by the refined tracker (pseudo-labels,
data/cache/pseudo_masks_train.npz from scripts/make_pseudo.py). Inputs are standardised per frame."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402


def std_frames(x):
    return (x - x.mean((-2, -1), keepdim=True)) / (x.std((-2, -1), keepdim=True) + 1e-6)


def augment(x, m):
    """Joint random flip / scale (0.85-1.15) / rotation (+-10 deg) / translation, plus brightness-contrast jitter."""
    B = x.shape[0]; a = (torch.rand(B, device=x.device) - 0.5) * 2 * np.deg2rad(10); sc = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.3
    flip = (torch.rand(B, device=x.device) < 0.5).float() * 2 - 1; tx = (torch.rand(B, 2, device=x.device) - 0.5) * 0.2
    th = torch.zeros(B, 2, 3, device=x.device); th[:, 0, 0] = torch.cos(a) / sc * flip; th[:, 0, 1] = -torch.sin(a) / sc; th[:, 1, 0] = torch.sin(a) / sc * flip; th[:, 1, 1] = torch.cos(a) / sc; th[:, :, 2] = tx
    g = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, g, padding_mode="border", align_corners=False); m = (F.grid_sample(m, g, padding_mode="zeros", align_corners=False) > 0.5).float()
    return x * (1 + 0.3 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)) + 0.3 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5), m


def dice_loss(logit, m, eps=1.0):
    p = torch.sigmoid(logit); return 1 - ((2 * (p * m).sum((1, 2, 3)) + eps) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + eps)).mean()


def main(name, mode, steps=4000, base=16, depth=3, nsub=0):
    steps, base, depth, nsub = int(steps), int(base), int(depth), int(nsub); torch.manual_seed(0); dev = "cuda"
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 7000)
    # only the frames that are needed go to the GPU (ED and last frame; all frames only for the pseudo-label mode b2)
    cyc = torch.from_numpy(tr["cycle"] if mode == "b2" else tr["cycle"][:, [0, -1]]).to(dev); ed = torch.from_numpy(tr["ed"]).to(dev)
    keep = torch.from_numpy(np.random.default_rng(0).permutation(len(cyc))[:nsub]).to(dev) if nsub > 0 else torch.arange(len(cyc), device=dev)  # nsub > 0: only that many ED outlines are used
    frames, masks = [cyc[keep, 0]], [ed[keep].half()]  # ED frames + human ED outline
    if mode == "sup":  # REFERENCE ONLY (not label-free): also the human ES outline (last frame)
        frames.append(cyc[:, -1]); masks.append(torch.from_numpy(tr["es"]).to(dev).half())
    if mode == "b2":
        ps = np.load("data/cache/pseudo_masks_train.npz"); n = len(ps["masks"]); ts = ps["frames"]
        for j, t in enumerate(ts):
            frames.append(cyc[:n, int(t)]); masks.append(torch.from_numpy(ps["masks"][:, j]).to(dev).half())
    nets = [(f, m) for f, m in zip(frames, masks)]
    net = SegUNet(base=base, depth=depth).to(dev); opt = torch.optim.Adam(net.parameters(), lr=3e-4); t0 = time.time()
    for step in range(1, steps + 1):
        k = torch.randint(0, len(nets), (32,), device="cpu").tolist(); xs, ms = [], []
        for src in k:
            f, m = nets[src]; i = int(torch.randint(0, len(f), (1,)).item()); xs.append(f[i]); ms.append(m[i])
        x = std_frames(torch.stack(xs).float()[:, None]); m = torch.stack(ms).float()[:, None]
        x, m = augment(x, m); logit = net(x)
        loss = F.binary_cross_entropy_with_logits(logit, m) + dice_loss(logit, m)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"{step} loss {loss.item():.3f} [{time.time()-t0:.0f}s]", flush=True)
    Path(f"runs/{name}").mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), f"runs/{name}/model.pt"); open(f"runs/{name}/seg_cfg.txt", "w").write(f"{base} {depth}")


if __name__ == "__main__":
    main(*sys.argv[1:7])
