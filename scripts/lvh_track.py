"""PLAX motion on EchoNet-LVH with the v2 tracker trained on A4C (b32d4_edonly_s4000, no retraining). Window = frames from the labelled ED (LVIDd frame) to ES (LVIDs frame), 512x512 crop centred on the LVIDd line, resized to 112, 25 frames resampled and z-scored. The tracker runs on the TIME-REVERSED window (ES -> ED) so that the chained field at ED coordinates gives each ED point's forward displacement.
Given annotation: ED LVIDd line only. Features: tracked fractional shortening FS_pred = 1 - |p_sept' - p_post'| / |p_sept - p_post| (endpoints moved by the field); septal / posterior wall (0-1.5 cm beyond the endpoint, +-0.4 cm across): mean |div|, thickening strain (d u_s / d s along the line), mean displacement magnitude. Output reports/phase3/lvh/track.csv.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.lvh_track"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402

OUT = Path("data/echonet_lvh_raw"); CROP = 512; F = 112 / CROP


def read_frames(path, a, b):
    cap = cv2.VideoCapture(str(path)); cap.set(1, int(a)); fr = []
    for _ in range(int(b) - int(a) + 1):
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f[:, :, 0])
    cap.release(); return np.stack(fr) if fr else None


if __name__ == "__main__":
    S = pd.read_csv(OUT / "subset.csv", index_col=0); M = pd.read_csv(OUT / "MeasurementsList.csv"); L = M[M.Calc == "LVIDd"].groupby("HashedFileName").first(); Ls = M[M.Calc == "LVIDs"].groupby("HashedFileName").first(); trk = tracker_v2("adult"); rows = []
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
        w = np.stack([cv2.resize(fr, (112, 112), interpolation=cv2.INTER_AREA) for fr in crop]).astype(np.float32); w = zscore(resample_time(w, 25)).astype(np.float32); w = w[::-1].copy()  # ES -> ED
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, torch.from_numpy(w).cuda()))[-1].cpu().numpy()  # (2,112,112): forward displacement of ED point p (x,y)
        sc = np.linalg.norm(ps - pp) / q.CalcValue; u = (ps - pp) / np.linalg.norm(ps - pp); nv = np.array([-u[1], u[0]])
        to112 = lambda p: np.array([(p[0] - x0) * F, (p[1] - y0) * F])
        def disp(p):
            p = to112(p); return np.array([ndi.map_coordinates(D[0], [[p[1]], [p[0]]], order=1)[0], ndi.map_coordinates(D[1], [[p[1]], [p[0]]], order=1)[0]])
        ds, dp = disp(ps), disp(pp); L0 = np.linalg.norm(to112(ps) - to112(pp)); L1 = np.linalg.norm(to112(ps) + ds - to112(pp) - dp); fs_pred = 1 - L1 / L0
        row = dict(name=n, split=r.split, IVSd=r.IVSd, LVPWd=r.LVPWd, LVIDd=r.LVIDd, LVIDs=r.LVIDs, FS=(r.LVIDd - r.LVIDs) / r.LVIDd, FS_pred=fs_pred, nfr=len(v))
        dx = np.gradient(D[0], axis=1); dy = np.gradient(D[1], axis=0); div = dx + dy; gx = np.gradient(D[0], axis=1); gy_x = np.gradient(D[0], axis=0); gx_y = np.gradient(D[1], axis=1); gy = np.gradient(D[1], axis=0)
        for name, p0, d in (("sept", ps, u), ("post", pp, -u)):
            ss = np.linspace(0, 1.5, 12) * sc * F; tt = np.linspace(-.4, .4, 5) * sc * F; pts = []
            for a_ in ss:
                for b_ in tt:
                    pts.append(to112(p0) + d * a_ + nv * b_)
            pts = np.array(pts); cv_ = lambda A: ndi.map_coordinates(A, [pts[:, 1], pts[:, 0]], order=1, mode="nearest")
            e_ss = d[0] * (d[0] * cv_(gx) + d[1] * cv_(gx_y)) + d[1] * (d[0] * cv_(gy_x) + d[1] * cv_(gy))  # strain along the wall normal (thickening)
            row.update({f"{name}_absdiv": float(np.abs(cv_(div)).mean()), f"{name}_thick": float(e_ss.mean()), f"{name}_mag": float(np.hypot(cv_(D[0]), cv_(D[1])).mean() / (sc * F))})
        rows.append(row)
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    Path("reports/phase3/lvh").mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv("reports/phase3/lvh/track.csv", index=False); print("done", len(rows))
