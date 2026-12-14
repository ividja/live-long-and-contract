"""Idea 2: transport / Hodge read-outs of the v2 tracker (no new training). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.hodge_extract SOURCE val|test
Per window (field masked to ED cavity + tissue band): path action sum_t mean|d_t|^2 of the step fields; sliced-W2^2 between the ED cavity and the tracked ES cavity (uniform measures); efficiency = SW2^2 / (T * action) (<=1 up to constants; low = detours/dyssynchrony); Helmholtz-Hodge split of the ED-anchored field at the ES frame by FFT: compressive energy fraction, solenoidal energy fraction, harmonic remainder is in the solenoidal part; divergence energy; peak step-field speed ratio (max_t mean|d_t| / mean_t mean|d_t|); time of peak speed.
Output reports/phase3/hodge/{SOURCE}_{TARGET|adultVAL}.npz (F, names, ef, group)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

NAMES = ["action", "sw2", "eff", "comp_frac", "sol_frac", "div_energy", "speed_peak", "t_peak"]
G = torch.Generator().manual_seed(0); DIRS = torch.randn(32, 2, generator=G); DIRS = (DIRS / DIRS.norm(dim=1, keepdim=True)).cuda()


def quant(pts, q=256):
    pr = pts @ DIRS.T; s, _ = torch.sort(pr, 0); idx = torch.linspace(0, len(s) - 1, q, device=s.device).long(); return s[idx]


def feats(trk, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); band = torch.from_numpy(band_masks(m[None], 7)[0].astype(np.float32)).cuda(); reg = ((band > .5) | (e[0, 0] > .5)).float()
    with torch.no_grad():
        d = predict_fields(trk, x); D = chain_fields(d); T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; area = A.flatten(1).sum(1); t = int(torch.argmin(area))
        sp = (torch.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2) * reg).flatten(1).sum(1) / reg.sum(); action = float((sp ** 2).sum()); peak = float(sp.max() / (sp.mean() + 1e-6)); tp = float(torch.argmax(sp)) / len(sp)
        p0 = torch.nonzero(e[0, 0] > .5).float().flip(1); p1 = torch.nonzero(A[t] > .5).float().flip(1)
        if len(p1) < 20:
            return [np.nan] * len(NAMES)
        sw2 = float(((quant(p0) - quant(p1)) ** 2).mean()); eff = sw2 / (T * action + 1e-6)
        f = D[t] * reg; fh = torch.fft.fft2(f); H, W = f.shape[-2:]; ky = torch.fft.fftfreq(H, device=f.device)[:, None].expand(H, W); kx = torch.fft.fftfreq(W, device=f.device)[None].expand(H, W); k2 = kx ** 2 + ky ** 2; k2[0, 0] = 1
        proj = (kx * fh[0] + ky * fh[1]) / k2; comp = torch.stack([kx * proj, ky * proj]); tot = (fh.abs() ** 2).sum(); cf = float((comp.abs() ** 2).sum() / tot); div = float((((kx * fh[0] + ky * fh[1]).abs() ** 2) / k2).sum() / tot)
        return [action, sw2, eff, cf, 1 - cf, div, peak, tp]


if __name__ == "__main__":
    src = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"; trk = tracker_v2(src); Path("reports/phase3/hodge").mkdir(parents=True, exist_ok=True)
    for tgt in (["adultVAL"] if split == "val" else ([src] if len(sys.argv) < 4 else sys.argv[3:])):
        if tgt == "adultVAL":
            d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
        else:
            cy, em, ef, grp = get(tgt, "test")
        F = np.array([feats(trk, cy[i], em[i]) if em[i].sum() >= 50 else [np.nan] * len(NAMES) for i in range(len(em))]); np.savez(f"reports/phase3/hodge/{src}_{tgt}.npz", F=F, names=NAMES, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, tgt, flush=True)
