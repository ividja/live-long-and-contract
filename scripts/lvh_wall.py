"""EchoNet-LVH PLAX: image-based wall thickness from radial intensity profiles, validated against measured IVSd / LVPWd (cm). The given 'annotation' is ONLY the ED internal-dimension line (LVIDd): its endpoints are the septal and posterior ENDOCARDIAL points; the wall thickness is estimated from the image beyond each endpoint along the line direction (profile of the grey values, 0-2.5 cm). Pixel scale = LVIDd line length / LVIDd (cm). Estimators: P1 = position of the maximum of the smoothed profile, P2 = outer half-height edge of the bright band (as scripts/wall_profile.py), plus EchoCLIP-independent features. Output reports/phase3/lvh/wall_{split}.npz.
Usage: .venv/bin/python -m scripts.lvh_wall"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

OUT = Path("data/echonet_lvh_raw")


def read_frame(path, k):
    cap = cv2.VideoCapture(str(path)); cap.set(1, int(k)); ok, f = cap.read(); cap.release(); return f[:, :, 0].astype(np.float32) if ok else None


def profile(img, p0, u, scale, cm=2.5, n=100):
    t = np.linspace(0, cm * scale, n); xs = p0[0] + u[0] * t; ys = p0[1] + u[1] * t; return np.linspace(0, cm, n), ndi.map_coordinates(ndi.gaussian_filter(img, 2.0), [ys, xs], order=1, mode="nearest")


def est(tc, p):
    p = ndi.gaussian_filter1d(p, 3); i0 = 6; k = i0 + int(np.argmax(p[i0:])); base = p[:k + 1].min(); half = base + (p[k] - base) / 2; hi = k
    while hi < len(p) - 1 and p[hi] > half:
        hi += 1
    return tc[k], tc[hi]


if __name__ == "__main__":
    S = pd.read_csv(OUT / "subset.csv", index_col=0); M = pd.read_csv(OUT / "MeasurementsList.csv"); L = M[M.Calc == "LVIDd"].groupby("HashedFileName").first(); rows = []
    for n, r in S.iterrows():
        f = OUT / "videos" / f"{n}.avi"
        if not f.exists() or n not in L.index:
            continue
        q = L.loc[n]; img = read_frame(f, q.Frame)
        if img is None:
            continue
        pp = np.array([q.X1, q.Y1], float); ps = np.array([q.X2, q.Y2], float); u = (ps - pp) / np.linalg.norm(ps - pp); scale = np.linalg.norm(ps - pp) / q.CalcValue
        tc, a = profile(img, ps, u, scale); b = profile(img, pp, -u, scale)[1]; es, ee = est(tc, a); ps_, pe_ = est(tc, b); rows.append([n, r.split, r.IVSd, r.LVPWd, r.LVIDd, r.LVIDs, es, ee, ps_, pe_, scale])
    D = pd.DataFrame(rows, columns=["name", "split", "IVSd", "LVPWd", "LVIDd", "LVIDs", "sept_P1", "sept_P2", "post_P1", "post_P2", "scale"]); Path("reports/phase3/lvh").mkdir(parents=True, exist_ok=True); D.to_csv("reports/phase3/lvh/wall.csv", index=False); print(len(D), D.split.value_counts().to_dict())
    for sp in ("train", "val", "test"):
        d = D[D.split == sp]
        if len(d) > 20:
            print(sp, len(d), {k: round(float(np.corrcoef(d[a], d[b])[0, 1]), 3) for k, (a, b) in {"IVSd~sept_P1": ("IVSd", "sept_P1"), "IVSd~sept_P2": ("IVSd", "sept_P2"), "LVPWd~post_P1": ("LVPWd", "post_P1"), "LVPWd~post_P2": ("LVPWd", "post_P2")}.items()})
