"""Cache septal and posterior radial profiles (mean of 5 parallel lines, offsets -0.4..0.4 cm; 0-3 cm beyond the endocardial endpoints of the LVIDd line, 120 samples) for all downloaded EchoNet-LVH subset videos. Output reports/phase3/lvh/profiles.npz."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lvh_wall import OUT, read_frame  # noqa: E402

CM = 3.0; N = 120


def prof(img, p0, u, scale):
    v = np.array([-u[1], u[0]]); t = np.linspace(0, CM * scale, N); P = []
    for off in np.linspace(-.4, .4, 5) * scale:
        xs = p0[0] + u[0] * t + v[0] * off; ys = p0[1] + u[1] * t + v[1] * off; P.append(ndi.map_coordinates(ndi.gaussian_filter(img, 1.5), [ys, xs], order=1, mode="nearest"))
    return np.mean(P, 0)


if __name__ == "__main__":
    S = pd.concat([pd.read_csv(OUT / "subset.csv", index_col=0), pd.read_csv(OUT / "subset_extra.csv", index_col=0)]); S = S[~S.index.duplicated()]; M = pd.read_csv(OUT / "MeasurementsList.csv"); L = M[M.Calc == "LVIDd"].groupby("HashedFileName").first(); names, SP, PP, meta = [], [], [], []
    for n, r in S.iterrows():
        f = OUT / "videos" / f"{n}.avi"
        if not f.exists() or n not in L.index:
            continue
        q = L.loc[n]; img = read_frame(f, q.Frame)
        if img is None:
            continue
        pp = np.array([q.X1, q.Y1], float); ps = np.array([q.X2, q.Y2], float); u = (ps - pp) / np.linalg.norm(ps - pp); scale = np.linalg.norm(ps - pp) / q.CalcValue
        SP.append(prof(img, ps, u, scale)); PP.append(prof(img, pp, -u, scale)); names.append(n); meta.append([r.split, r.IVSd, r.LVPWd, r.LVIDd, r.LVIDs, scale, img.mean()])
    Path("reports/phase3/lvh").mkdir(parents=True, exist_ok=True); m = pd.DataFrame(meta, columns=["split", "IVSd", "LVPWd", "LVIDd", "LVIDs", "scale", "meanint"]); m["name"] = names; m.to_csv("reports/phase3/lvh/profiles_meta.csv", index=False); np.savez("reports/phase3/lvh/profiles.npz", sept=np.stack(SP), post=np.stack(PP)); print(len(names))
