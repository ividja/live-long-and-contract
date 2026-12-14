"""Label-free LV-cavity outline from a per-video space-time implicit neural representation (prototype). Usage: python -m scripts.inr_outline [N_VIDEOS]
phi(x, y, t): SIREN -> signed distance (cavity: phi < 0); time enters only through harmonics of the heart period (estimated from the video: FFT of the
central-ROI mean intensity), so the representation is periodic in the cardiac cycle. Initialised from the crude outline (scripts/crude_outline.py).
Image-only losses: two-region (Chan-Vese) energy with dark-inside ordering, geodesic edge term, eikonal term. No outline from any dataset is used;
human outlines appear only in the evaluation printed at the end (Dice at the labelled ED/ES frames, crude outline shown for comparison)."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.crude_outline import CENTER, RADII, crude_cavity, roi_mask  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.datasets import echonet  # noqa: E402

ROOT = "data/EchoNet/raw/EchoNet-Dynamic"; DEV = "cuda"


class Siren(nn.Module):
    def __init__(self, n_in, width=64, depth=3, w0=30.0):
        super().__init__()
        self.w0 = w0; self.layers = nn.ModuleList([nn.Linear(n_in if i == 0 else width, width) for i in range(depth)]); self.out = nn.Linear(width, 1)
        with torch.no_grad():
            self.layers[0].weight.uniform_(-1 / n_in, 1 / n_in)
            for l in list(self.layers)[1:]:
                l.weight.uniform_(-np.sqrt(6 / width) / w0, np.sqrt(6 / width) / w0)

    def forward(self, z):
        for l in self.layers:
            z = torch.sin(self.w0 * l(z))
        return self.out(z)[..., 0]


def heart_period(vid):
    roi = roi_mask(); s = np.array([cv2.GaussianBlur(f.astype(np.float32), (0, 0), 2.0)[roi].mean() for f in vid]); s = s - np.polyval(np.polyfit(np.arange(len(s)), s, 2), np.arange(len(s)))
    fr = np.fft.rfftfreq(len(s)); sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))); ok = (fr > 1 / 80) & (fr < 1 / 20)
    return 1.0 / fr[ok][np.argmax(sp[ok])] if ok.any() else 40.0


def encode(xy, t, P, K=2):
    ph = 2 * np.pi * t / P; f = [torch.cos(k * ph) for k in range(1, K + 1)] + [torch.sin(k * ph) for k in range(1, K + 1)]
    return torch.cat([xy, torch.stack(f, -1)], -1)


def sdf(mask):
    return (ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)) / 56.0  # negative inside, normalised units


def fit_video(vid, steps=500, seed=0):
    torch.manual_seed(seed); T, H, W = vid.shape; P = heart_period(vid)
    f = torch.from_numpy(np.stack([cv2.GaussianBlur((x - x.mean()) / (x.std() + 1e-6), (0, 0), 1.5) for x in vid.astype(np.float32)])).to(DEV)  # (T,H,W) standardised, blurred
    gy, gx = torch.gradient(f, dim=(1, 2)); g = 1.0 / (1.0 + (gx ** 2 + gy ** 2) * 4.0)  # edge-stopping weight (small on strong edges)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=DEV), torch.linspace(-1, 1, W, device=DEV), indexing="ij"); xy = torch.stack([xs, ys], -1).reshape(-1, 2)
    roi = torch.from_numpy(roi_mask()).to(DEV).reshape(-1); net = Siren(2 + 4).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    m0 = crude_cavity(vid[len(vid) // 2].astype(np.float32)); phi0 = torch.from_numpy(sdf(m0).astype(np.float32)).to(DEV).reshape(-1)  # crude init (time-invariant)
    eps = 2.0 / 56
    for it in range(steps):
        t = torch.randint(0, T, (4,), device=DEV).float()
        if it < 150:  # initialise from the crude outline
            z = encode(xy[None].expand(4, -1, -1), t[:, None].expand(-1, H * W), P); loss = ((net(z) - phi0[None]) ** 2).mean()
        else:
            xyg = xy[None].expand(4, -1, -1).clone().requires_grad_(True); z = encode(xyg, t[:, None].expand(-1, H * W), P); phi = net(z); h = torch.sigmoid(-phi / eps)  # soft inside indicator
            I = f[t.long()].reshape(4, -1); r = roi[None].float(); mi = (h * I * r).sum(1) / ((h * r).sum(1) + 1e-6); mo = ((1 - h) * I * r).sum(1) / (((1 - h) * r).sum(1) + 1e-6)
            region = (((h * (I - mi[:, None]) ** 2 + (1 - h) * (I - mo[:, None]) ** 2) * r).sum(1) / r.sum()).mean(); order = torch.relu(mi - mo + 0.2).mean()  # dark inside
            idx = torch.randint(0, H * W, (4096,), device=DEV); grad = torch.autograd.grad(phi[:, idx].sum(), xyg, create_graph=True)[0][:, idx]; gn = grad.norm(dim=-1)
            edge = (g[t.long()].reshape(4, -1)[:, idx] * (h[:, idx] * (1 - h[:, idx]) * 4 / eps) * gn).mean() * 0.02; eik = ((gn - 1) ** 2).mean()
            area = (h * r).sum(1) / r.sum(); collapse = torch.relu(0.12 - area).mean()  # generic anti-collapse: the inside must cover at least 12% of the region prior
            loss = region + 0.4 * edge + 0.1 * eik + order + 5.0 * collapse
        opt.zero_grad(); loss.backward(); opt.step()
    def mask_at(t):
        with torch.no_grad():
            z = encode(xy[None], torch.tensor([[float(t)]], device=DEV).expand(1, H * W), P); return (net(z)[0] < 0).reshape(H, W).cpu().numpy()
    return mask_at, P


def main(n=20):
    n = int(n); va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); fl, tr = echonet.load_index(ROOT); rows = []; t0 = time.time()
    dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
    for i in range(0, 2 * n, 2):
        name = str(va["names"][i]); fr = sorted(tr[tr.FileName == name + ".avi"].Frame.unique()); f0, fes = int(fr[0]), int(fr[1])
        vid = echonet.read_video(f"{ROOT}/Videos/{name}.avi"); at, P = fit_video(vid)
        rows.append([dice(crude_cavity(vid[f0].astype(np.float32)), va["ed"][i]), dice(at(f0), va["ed"][i]), dice(crude_cavity(vid[fes].astype(np.float32)), va["es"][i]), dice(at(fes), va["es"][i]), P])
        print(i, "period %.1f" % P, "ED crude %.2f inr %.2f | ES crude %.2f inr %.2f" % tuple(rows[-1][:4]), "[%.0fs]" % (time.time() - t0), flush=True)
    r = np.array(rows); print(f"\n{n} videos (evaluation against human outlines only): Dice ED crude {r[:,0].mean():.3f} -> INR {r[:,1].mean():.3f}   ES crude {r[:,2].mean():.3f} -> INR {r[:,3].mean():.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
