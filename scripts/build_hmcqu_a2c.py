"""HMC-QU A2C cache (second view of the same release; 160 recordings, 80 with MI). Usage: python -m scripts.build_hmcqu_a2c
Frames: the marked cycle (ref..end), stretched to 224 x 224 then 112 x 112 as for A4C, z-scored. There are NO A2C wall masks, so the ED cavity outline is predicted by the A4C outliner (3 U-Nets, different seeds, trained on every frame of the 109 masked A4C recordings; same architecture as scripts.build_hmcqu) applied to the A2C ED frame (zero-shot across views, same hospital / machine appearance).
Labels: SEG4, SEG10, SEG15 (inferior wall basal -> apical), SEG13, SEG7, SEG1 (anterior wall apical -> basal). Output data/cache/hmcqu_a2c.npz (frames object array, ed (n,112,112), labels (n,6), names) and reports/hmcqu/a2c_outlines.png (overlay check)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.hmcqu import a2c_table, a4c_table, load_mask, read_video, read_video_ffmpeg, wall_to_cavity  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

R = "data/hmcqu_raw/extracted/HMC-QU Dataset-Kaggle v1.0"; z = lambda a: (a - a.mean()) / (a.std() + 1e-6); sq = lambda x: cv2.resize(cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_AREA)
X, Y = [], []
for t in a4c_table(R):
    if not t["has_mask"]:
        continue
    v = read_video(f"{R}/HMC-QU/A4C/{t['name']}.avi")[t["ref"]:t["end"] + 1]; m = load_mask(R, t["name"])[:len(v)]; f = z(np.stack([sq(x) for x in v]).astype(np.float32)); X.append(f[:len(m)]); Y.append(np.stack([cv2.resize(wall_to_cavity(x).astype(np.uint8), (112, 112), interpolation=cv2.INTER_NEAREST) for x in m]).astype(np.float32))
X, Y = np.concatenate(X), np.concatenate(Y); print("A4C training frames", len(X), flush=True)


def train(seed, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed); net = SegUNet(in_ch=1, base=16, depth=3).cuda(); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for ep in range(epochs):
        p = np.random.permutation(len(X))
        for b in range(0, len(p) - 15, 16):
            j = p[b:b + 16]; x = torch.from_numpy(X[j])[:, None].cuda(); y = torch.from_numpy(Y[j])[:, None].cuda(); sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(sh), (2, 3)); y = torch.roll(y, tuple(sh), (2, 3)); x = x * (0.9 + 0.2 * torch.rand(len(j), 1, 1, 1, device="cuda"))
            o = net(x); pr = torch.sigmoid(o); loss = Fn.binary_cross_entropy_with_logits(o, y) + 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


nets = [train(s) for s in range(3)]; tab = a2c_table(R); frames, ed, labels, names = [], [], [], []
for t in tab:
    v = read_video_ffmpeg(t["path"])[t["ref"]:t["end"] + 1]; f = z(np.stack([sq(x) for x in v]).astype(np.float32))
    with torch.no_grad():
        p = np.mean([torch.sigmoid(n(torch.from_numpy(f[:1])[:, None].cuda()))[0, 0].cpu().numpy() for n in nets], 0)
    m = ndi.binary_fill_holes(p > 0.5); lab, k = ndi.label(m); m = (lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, k + 1))))) if k > 1 else m; frames.append(f.astype(np.float16)); ed.append(m); labels.append(t["labels"]); names.append(t["name"])
fr = np.empty(len(frames), object)
for i, f_ in enumerate(frames):
    fr[i] = f_
np.savez("data/cache/hmcqu_a2c.npz", frames=fr, ed=np.stack(ed), labels=np.stack(labels), names=np.array(names)); print("saved", len(frames), "cavity area (px) mean", np.mean([m.sum() for m in ed]).round(0), "min", min(m.sum() for m in ed))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402,E401
fig, axs = plt.subplots(2, 8, figsize=(16, 4.4)); idx = np.random.default_rng(0).choice(len(frames), 16, replace=False)
for a, i in zip(axs.ravel(), idx):
    a.imshow(frames[i][0].astype(np.float32), cmap="gray"); a.contour(ed[i], [0.5], colors="#ff3b30", linewidths=1); a.set_title(names[i][:14], fontsize=7); a.axis("off")
fig.savefig("reports/hmcqu/a2c_outlines.png", dpi=110, bbox_inches="tight")
