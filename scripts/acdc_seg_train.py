"""Train the ACDC outliner for one cross-fitting fold. Usage: python -m scripts.acdc_seg_train FOLD [STEPS]   (FOLD 0-4 trains on the other four folds of the TRAIN patients; FOLD 99 trains on all 100)
2-channel U-Net (cavity, myocardium), base 32, depth 4, BCE + soft Dice per channel, joint random flip / scale / rotation / translation and brightness-contrast jitter (as in scripts/train_seg.py). Saves runs/acdcseg_f{FOLD}/model.pt and prints
the Dice on the held-out fold's slices that contain the structure (evaluation only)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_seg import augment, std_frames  # noqa: E402
from src.models.unet import SegUNet2  # noqa: E402


def dice_per_channel(logit, m, eps=1.0):
    p = torch.sigmoid(logit); return 1 - ((2 * (p * m).sum((2, 3)) + eps) / (p.sum((2, 3)) + m.sum((2, 3)) + eps)).mean()


def main(fold, steps=3000):
    fold, steps = int(fold), int(steps); torch.manual_seed(fold); np.random.seed(fold); z = dict(np.load("data/cache/acdc_seg_train.npz")); tr = z["fold"] != fold; X = torch.from_numpy(z["imgs"][tr]); M = torch.from_numpy(z["m"][tr]).half(); n = len(X)
    net = SegUNet2().cuda(); opt = torch.optim.Adam(net.parameters(), lr=3e-4); t0 = time.time()
    for step in range(1, steps + 1):
        i = torch.randint(0, n, (16,)); x, m = augment(std_frames(X[i].float().cuda()[:, None]), M[i].float().cuda()); lg = net(x); loss = F.binary_cross_entropy_with_logits(lg, m) + dice_per_channel(lg, m); opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(step, "loss %.3f" % loss.item(), f"[{time.time()-t0:.0f}s]", flush=True)
    Path(f"runs/acdcseg_f{fold}").mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), f"runs/acdcseg_f{fold}/model.pt"); net.eval()
    if fold < 5:
        te = np.nonzero(z["fold"] == fold)[0]; d = [[], []]
        with torch.no_grad():
            for j in range(0, len(te), 32):
                ii = te[j:j + 32]; x = std_frames(torch.from_numpy(z["imgs"][ii]).float().cuda()[:, None]); pr = (torch.sigmoid(net(x)) > 0.5).cpu().numpy(); gt = z["m"][ii]
                for k in range(len(ii)):
                    for c in (0, 1):
                        if gt[k, c].sum() > 0:
                            d[c].append(2 * (pr[k, c] & gt[k, c]).sum() / (pr[k, c].sum() + gt[k, c].sum()))
        print(f"fold {fold} held-out Dice (slices with the structure): cavity {np.mean(d[0]):.3f}  myocardium {np.mean(d[1]):.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
