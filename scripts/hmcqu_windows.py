"""Store the ED->ES windows, refined fields and wedge footprints of the HMC-QU recordings (same procedure as scripts.hmcqu_extract, REFINE=100) so that label-free heads can be retrained on HMC-QU normals (scripts.hmcqu_heads_domain).
Output data/cache/hmcqu_windows.npz: win (n,25,112,112) float32, D (n,25,2,112,112) float16 refined ED-anchored fields, wedge (n,6,112,112) float16 segment masks, ed (n,112,112), ok."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.warp import warp  # noqa: E402

f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; d = np.load("data/cache/hmcqu_a4c.npz", allow_pickle=True); trk = tracker_of("adult"); P = part("a4c"); W, Ds, WG, ED = [], [], [], []
for i in np.nonzero(ok)[0]:
    m = d["ed"][i]; fr = d["frames"][i].astype(np.float32); full = zscore(resample_time(fr, 25)).astype(np.float32); x = torch.from_numpy(full).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); area = np.array([float(warp(e, D[t:t + 1]).sum() / e.sum()) for t in range(25)])
    es = int(np.argmin(area[3:22]) + 3); assert es == int(f["es"][i]); win = zscore(resample_time(full[:es + 1], 25)).astype(np.float32); x = torch.from_numpy(win).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
    W.append(win); Ds.append(D.cpu().numpy().astype(np.float16)); WG.append(P(m, m.astype(np.float32))[0].astype(np.float16)); ED.append(m)
np.savez("data/cache/hmcqu_windows.npz", win=np.stack(W), D=np.stack(Ds), wedge=np.stack(WG), ed=np.stack(ED)); print("saved", len(W))
