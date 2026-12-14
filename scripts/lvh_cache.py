"""Build PLAX ED->ES windows from the downloaded EchoNet-LVH videos: 512-px crop around the LVIDd line, 112x112, 25 frames, z-scored. ED = labelled LVIDd frame, ES = labelled LVIDs frame (as EchoNet / CAMUS half-beat windows). Approximate cavity masks from the LVID line only (no outline in the dataset): ellipse centred on the line midpoint, semi-axis along the line = LVID/2 (ED) or LVIDs/2 (ES), perpendicular semi-axis 0.85 x LVIDd; used for the incompressibility penalty region and for validation only. ef = Teichholz EF from LVIDd / LVIDs; group = NOR iff IVSd <= 1.1 cm, LVPWd <= 1.1 cm and EF >= 50 (normals-only training rule), else ABN.
Output data/cache/lvh_{train,val,test}.npz"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lvh_track import CROP, F, OUT, read_frames  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402


def ellipse(c, u, a1, a2, shape=(112, 112)):
    yy, xx = np.mgrid[:shape[0], :shape[1]]; nv = np.array([-u[1], u[0]]); dx, dy = xx - c[0], yy - c[1]; return ((dx * u[0] + dy * u[1]) / a1) ** 2 + ((dx * nv[0] + dy * nv[1]) / a2) ** 2 <= 1


if __name__ == "__main__":
    S = pd.concat([pd.read_csv(OUT / "subset.csv", index_col=0), pd.read_csv(OUT / "subset_extra.csv", index_col=0)]); S = S[~S.index.duplicated()]; M = pd.read_csv(OUT / "MeasurementsList.csv"); L = M[M.Calc == "LVIDd"].groupby("HashedFileName").first(); Ls = M[M.Calc == "LVIDs"].groupby("HashedFileName").first(); R = {k: [] for k in ("train", "val", "test")}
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
        w = zscore(resample_time(np.stack([cv2.resize(fr, (112, 112), interpolation=cv2.INTER_AREA) for fr in crop]).astype(np.float32), 25)).astype(np.float16)
        u = (ps - pp) / np.linalg.norm(ps - pp); sc = np.linalg.norm(ps - pp) / q.CalcValue * F; c112 = np.array([(c[0] - x0) * F, (c[1] - y0) * F]); a1d = r.LVIDd * sc / 2; a1s = r.LVIDs * sc / 2; a2 = .85 * r.LVIDd * sc
        D_, S_ = r.LVIDd, r.LVIDs; ef = (7 * D_ ** 3 / (2.4 + D_) - 7 * S_ ** 3 / (2.4 + S_)) / (7 * D_ ** 3 / (2.4 + D_)) * 100; grp = "NOR" if (r.IVSd <= 1.1 and r.LVPWd <= 1.1 and ef >= 50) else "ABN"
        R[r.split].append(dict(cycle=w, ed=ellipse(c112, u, a1d, a2), es=ellipse(c112, u, a1s, a2), ef=ef, group=grp, name=n, IVSd=r.IVSd, LVPWd=r.LVPWd, LVIDd=r.LVIDd, LVIDs=r.LVIDs))
    for sp, rows in R.items():
        if rows:
            np.savez_compressed(f"data/cache/lvh_{sp}.npz", cycle=np.stack([x["cycle"] for x in rows]), ed=np.stack([x["ed"] for x in rows]), es=np.stack([x["es"] for x in rows]), ef=np.array([x["ef"] for x in rows]), group=np.array([x["group"] for x in rows]), names=np.array([x["name"] for x in rows]), IVSd=np.array([x["IVSd"] for x in rows]), LVPWd=np.array([x["LVPWd"] for x in rows]), LVIDd=np.array([x["LVIDd"] for x in rows]), LVIDs=np.array([x["LVIDs"] for x in rows])); print(sp, len(rows), "NOR", sum(x["group"] == "NOR" for x in rows))
