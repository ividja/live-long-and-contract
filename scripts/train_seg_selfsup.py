"""Self-supervised cavity segmentation with NO outlines from any dataset. Usage: python -m scripts.train_seg_selfsup NAME [FRAMES_PER_VIDEO] [STEPS]
Round 1: train a U-Net (base 32, depth 4) on crude label-free outlines (scripts/crude_outline.py) of random frames of the training videos
(any frame; no ED/ES frame labels used for the labels). Round 2: relabel the same frames with the network's own predictions wherever they agree
with the crude outline (IoU >= 0.5) and retrain from scratch. Saves runs/NAME_r1 and runs/NAME_r2. Human outlines are used only in the
separate diagnostic (scripts/eval_seg.py), never here."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.crude_outline import crude_cavity  # noqa: E402
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from scripts.train_seg import augment, dice_loss, std_frames  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402


def fit(frames, masks, name, steps, dev):
    net = SegUNet(base=32, depth=4).to(dev); opt = torch.optim.Adam(net.parameters(), lr=3e-4); t0 = time.time(); N = len(frames)
    for step in range(1, steps + 1):
        i = torch.randint(0, N, (32,), device=dev); x = std_frames(frames[i].float()[:, None]); m = masks[i].float()[:, None]
        x, m = augment(x, m); logit = net(x); loss = F.binary_cross_entropy_with_logits(logit, m) + dice_loss(logit, m)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            print(f"{name} {step} loss {loss.item():.3f} [{time.time()-t0:.0f}s]", flush=True)
    Path(f"runs/{name}").mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), f"runs/{name}/model.pt"); open(f"runs/{name}/seg_cfg.txt", "w").write("32 4")
    return net


def main(name, per_video=8, steps=8000):
    per_video, steps = int(per_video), int(steps); dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500)
    F_, M_ = [], []
    for v in range(len(tr["cycle"])):
        for t in rng.choice(25, per_video, replace=False):
            fr = tr["cycle"][v][t].astype(np.float32); m = crude_cavity(fr)
            if 300 < m.sum() < 5000:  # discard degenerate crude outlines
                F_.append(fr.astype(np.float16)); M_.append(m)
    frames = torch.from_numpy(np.stack(F_)).to(dev); masks = torch.from_numpy(np.stack(M_)).to(dev); print("round 1 training frames", len(frames), flush=True)
    net = fit(frames, masks, f"{name}_r1", steps, dev); net.eval(); new, keep = [], 0
    with torch.no_grad():
        for j in range(0, len(frames), 256):
            p = (torch.sigmoid(net(std_frames(frames[j:j + 256].float()[:, None]))) > 0.5)[:, 0]; c = masks[j:j + 256]
            iou = (p & c).flatten(1).sum(1).float() / ((p | c).flatten(1).sum(1).float() + 1e-6); ok = iou >= 0.5; keep += int(ok.sum()); new.append(torch.where(ok[:, None, None], p, torch.zeros_like(p)))
    new = torch.cat(new); sel = new.flatten(1).sum(1) > 300; print(f"round 2: kept {int(sel.sum())} of {len(frames)} frames where the network and the crude outline agree (IoU>=0.5)", flush=True)
    fit(frames[sel], new[sel], f"{name}_r2", steps, dev)


if __name__ == "__main__":
    main(*sys.argv[1:4])
