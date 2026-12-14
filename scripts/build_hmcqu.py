"""Build the HMC-QU A4C cache. Usage: python -m scripts.build_hmcqu
Per recording: the marked cardiac cycle (frames ref..end of cycle), stretched to 224 x 224 then resized to 112 x 112, z-scored per recording; the 6 segment labels; the ED (reference-frame) LV CAVITY outline: derived from the human LV wall mask where one exists (109 recordings),
otherwise predicted by an automatic outliner (a small U-Net trained on the cavity of every frame of the 109 masked recordings, 5-fold cross-fit by recording: each held-out fold is predicted by a model that never saw it, the 53 unmasked recordings by the average of the 5 models).
Output data/cache/hmcqu_a4c.npz: frames (object array of (T_i,112,112) float16), ed (n,112,112) bool, ed_gt (n,112,112) bool (False where no mask), ed_pred (n,112,112) cross-fit prediction for the masked ones, labels (n,6) bool (True = MI), names, has_gt, ref, end.
Prints the cross-fit Dice of the outliner on the ED frames of the masked recordings."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.hmcqu import a4c_table, load_mask, read_video, wall_to_cavity  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

R = "data/hmcqu_raw/extracted/HMC-QU Dataset-Kaggle v1.0"; tab = a4c_table(R); n = len(tab); rng = np.random.default_rng(0); torch.manual_seed(0)
z = lambda a: (a - a.mean()) / (a.std() + 1e-6); frames, caves, ed_gt = [], [], np.zeros((n, 112, 112), bool)
for i, t in enumerate(tab):
    v = read_video(f"{R}/HMC-QU/A4C/{t['name']}.avi")[t["ref"]:t["end"] + 1]; f = np.stack([cv2.resize(cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_AREA) for x in v]).astype(np.float32); frames.append(z(f).astype(np.float16))
    m = load_mask(R, t["name"]) if t["has_mask"] else None
    if m is not None:
        m = m[:len(f)]; cav = np.stack([cv2.resize(wall_to_cavity(x).astype(np.uint8), (112, 112), interpolation=cv2.INTER_NEAREST).astype(bool) for x in m]); caves.append(cav); ed_gt[i] = cav[0]
    else:
        caves.append(None)
has = np.array([c is not None for c in caves]); idx_m = np.nonzero(has)[0]; idx_u = np.nonzero(~has)[0]; print("masked", len(idx_m), "unmasked", len(idx_u), flush=True)
fold = np.zeros(n, int); perm = rng.permutation(idx_m); fold[perm] = np.arange(len(perm)) % 5


def train_fold(tr_idx, epochs=30):
    X = np.concatenate([frames[i][:len(caves[i])].astype(np.float32) for i in tr_idx]); Y = np.concatenate([caves[i][:len(frames[i])] for i in tr_idx]).astype(np.float32); net = SegUNet(in_ch=1, base=16, depth=3).cuda(); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for ep in range(epochs):
        p = np.random.permutation(len(X))
        for b in range(0, len(p) - 15, 16):
            j = p[b:b + 16]; x = torch.from_numpy(X[j])[:, None].cuda(); y = torch.from_numpy(Y[j])[:, None].cuda()
            sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(sh), (2, 3)); y = torch.roll(y, tuple(sh), (2, 3)); x = x * (0.9 + 0.2 * torch.rand(len(j), 1, 1, 1, device="cuda"))
            o = net(x); pr = torch.sigmoid(o); loss = Fn.binary_cross_entropy_with_logits(o, y) + 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1)
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, f):
    p = torch.sigmoid(net(torch.from_numpy(f.astype(np.float32))[:, None].cuda()))[:, 0].cpu().numpy(); return p


def clean(p):
    m = ndi.binary_fill_holes(p > 0.5); lab, k = ndi.label(m)
    return (lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, k + 1))))) if k > 1 else m


models = []; ed_pred = np.zeros((n, 112, 112), bool); dice = []
for k in range(5):
    net = train_fold(idx_m[fold[idx_m] != k]); models.append(net)
    for i in idx_m[fold[idx_m] == k]:
        ed_pred[i] = clean(predict(net, frames[i][:1])[0]); g = ed_gt[i]; dice.append(2 * (ed_pred[i] & g).sum() / (ed_pred[i].sum() + g.sum() + 1e-6))
    print("fold", k, "dice so far", round(float(np.mean(dice)), 3), flush=True)
for i in idx_u:
    ed_pred[i] = clean(np.mean([predict(m_, frames[i][:1])[0] for m_ in models], 0))
ed = np.where(has[:, None, None], ed_gt, ed_pred); print("cross-fit ED Dice on the masked recordings: mean", round(float(np.mean(dice)), 3), "min", round(float(np.min(dice)), 3), "n < 0.8:", int((np.array(dice) < 0.8).sum()))
fr = np.empty(n, object)
for i in range(n):
    fr[i] = frames[i]
Path("data/cache").mkdir(exist_ok=True); np.savez("data/cache/hmcqu_a4c.npz", frames=fr, ed=ed, ed_gt=ed_gt, ed_pred=ed_pred, labels=np.stack([t["labels"] for t in tab]), names=np.array([t["name"] for t in tab]), has_gt=has, ref=np.array([t["ref"] for t in tab]), end=np.array([t["end"] for t in tab])); print("saved")
