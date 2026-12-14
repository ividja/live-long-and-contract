"""PLAX motion with the PLAX-trained normals-only tracker (runs/tk32_lvh): forward ED->ES chain; D maps ES coordinates -> ED coordinates (backward warp), so the ED point p moves to y solving y + D(y) = p (fixed-point iteration). Features: tracked fractional shortening of the LVIDd endpoints, and for the septal / posterior wall (0-1.5 cm beyond the endocardial endpoint, +-0.4 cm across, mapped to ES): mean |div D|, wall-normal thickening 1/lambda - 1 (lambda = |(I + grad D) n|), mean displacement. Output reports/phase3/lvh/track2.csv.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.lvh_track2"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lvh_track import CROP, F, OUT, read_frames  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402

cfg = yaml.safe_load(open("runs/tk32_lvh/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load("runs/tk32_lvh/model.pt")); trk.eval()
S = pd.concat([pd.read_csv(OUT / "subset.csv", index_col=0), pd.read_csv(OUT / "subset_extra.csv", index_col=0)]); S = S[~S.index.duplicated()]; M = pd.read_csv(OUT / "MeasurementsList.csv"); L = M[M.Calc == "LVIDd"].groupby("HashedFileName").first(); Ls = M[M.Calc == "LVIDs"].groupby("HashedFileName").first(); rows = []
samp = lambda A, p: ndi.map_coordinates(A, [p[:, 1], p[:, 0]], order=1, mode="nearest")
for n, r in S.iterrows():
    f = OUT / "videos" / f"{n}.avi"
    if not f.exists() or n not in L.index or n not in Ls.index:
        continue
    q = L.loc[n]; es = int(Ls.loc[n].Frame); ed = int(q.Frame)
    if es - ed < 6:
        continue
    v = read_frames(f, ed, es)
    if v is None or len(v) < 6:
        continue
    pp = np.array([q.X1, q.Y1], float); ps = np.array([q.X2, q.Y2], float); c = (pp + ps) / 2; x0 = int(np.clip(c[0] - CROP / 2, 0, 1024 - CROP)); y0 = int(np.clip(c[1] - CROP / 2, 0, 768 - CROP)); crop = v[:, y0:y0 + CROP, x0:x0 + CROP]
    w = zscore(resample_time(np.stack([cv2.resize(fr, (112, 112), interpolation=cv2.INTER_AREA) for fr in crop]).astype(np.float32), 25)).astype(np.float32)
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, torch.from_numpy(w).cuda()))[-1].cpu().numpy()
    sc = np.linalg.norm(ps - pp) / q.CalcValue * F; u = (ps - pp) / np.linalg.norm(ps - pp); nv = np.array([-u[1], u[0]]); to = lambda p: np.array([(p[0] - x0) * F, (p[1] - y0) * F])
    def fwd(P):
        Y = P.copy()
        for _ in range(8):
            Y = P - np.stack([samp(D[0], Y), samp(D[1], Y)], 1)
        return Y
    P2 = np.stack([to(ps), to(pp)]); Y = fwd(P2); fs_pred = 1 - np.linalg.norm(Y[0] - Y[1]) / np.linalg.norm(P2[0] - P2[1])
    row = dict(name=n, split=r.split, IVSd=r.IVSd, LVPWd=r.LVPWd, LVIDd=r.LVIDd, LVIDs=r.LVIDs, FS=(r.LVIDd - r.LVIDs) / r.LVIDd, FS_pred=fs_pred)
    gx = np.gradient(D[0], axis=1); gxy = np.gradient(D[0], axis=0); gyx = np.gradient(D[1], axis=1); gy = np.gradient(D[1], axis=0); div = gx + gy
    for name, p0, d in (("sept", ps, u), ("post", pp, -u)):
        pts = np.array([to(p0) + d * a_ * sc + nv * b_ * sc for a_ in np.linspace(0, 1.5, 12) for b_ in np.linspace(-.4, .4, 5)]); Ys = fwd(pts)
        lam = np.hypot(d[0] * (1 + samp(gx, Ys)) + d[1] * samp(gxy, Ys), d[0] * samp(gyx, Ys) + d[1] * (1 + samp(gy, Ys)))
        row.update({f"{name}_absdiv": float(np.abs(samp(div, Ys)).mean()), f"{name}_thick": float((1 / np.clip(lam, .3, 3) - 1).mean()), f"{name}_mag": float(np.hypot(samp(D[0], Ys), samp(D[1], Ys)).mean() / sc)})
    rows.append(row)
    if len(rows) % 300 == 0:
        print(len(rows), flush=True)
pd.DataFrame(rows).to_csv("reports/phase3/lvh/track2.csv", index=False); print("done", len(rows))
