"""Image-based wall thickness from radial intensity profiles at the given ED outline (no myocardium annotation at inference). For every outline point, cast the outward normal ray (0..24 px, 0.5 px steps) through the light-smoothed ED image; estimators E1 = position of the intensity maximum (bright epicardium / pericardium interface), E2 = position where the profile falls to half way between the peak and the following minimum, E3 = position of the first strongest negative gradient after the maximum. Ground truth (validation only): ray length inside the myocardium annotation. Reports correlation of the per-window median thickness with the ground truth."""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
STEP = .5; TS = np.arange(0, 24 + STEP, STEP)


def rays(cav, sigma=2.0):
    """boundary points and outward unit normals (from the gradient of the smoothed cavity mask)."""
    edge = cav & ~ndi.binary_erosion(cav); ys, xs = np.nonzero(edge); g = ndi.gaussian_filter(cav.astype(np.float32), sigma); gy, gx = np.gradient(g); n = np.stack([-gx[ys, xs], -gy[ys, xs]], 1); nn = np.linalg.norm(n, axis=1); ok = nn > 1e-4
    return ys[ok][::2], xs[ok][::2], n[ok][::2] / nn[ok][::2, None]


def profiles(img, ys, xs, nrm, sigma=1.0):
    im = ndi.gaussian_filter(img, sigma); px = xs[:, None] + nrm[:, 0:1] * TS[None]; py = ys[:, None] + nrm[:, 1:2] * TS[None]; return ndi.map_coordinates(im, [py, px], order=1, mode="nearest"), px, py


def estimators(P):
    out = []
    for p in P:
        p = ndi.gaussian_filter1d(p, 2); i0 = 4; k = i0 + int(np.argmax(p[i0:])); e1 = TS[k]; after = p[k:]; mn = after.min() if len(after) > 3 else p[-1]; half = (p[k] + mn) / 2; idx = np.nonzero(after <= half)[0]; e2 = TS[k + idx[0]] if len(idx) else TS[-1]; g = np.gradient(p); e3 = TS[k + int(np.argmin(g[k:]))] if k < len(g) - 2 else TS[-1]; out.append((e1, e2, e3))
    return np.array(out)


def gt_len(myo, px, py):
    m = ndi.map_coordinates(myo.astype(np.float32), [py, px], order=0, mode="constant") > .5; L = np.zeros(len(m))
    for i, r in enumerate(m):
        j = np.nonzero(r)[0]
        if len(j):
            first = j[0]; run = first
            while run + 1 < len(r) and r[run + 1]:
                run += 1
            L[i] = (run - first + 1) * STEP
    return L


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "train"; z = np.load(f"data/cache/camus_myo_ed_{split}.npz"); rows = []; pr_all = []
    for i in range(len(z["img"])):
        ys, xs, nr = rays(z["cav"][i]); P, px, py = profiles(z["img"][i], ys, xs, nr); E = estimators(P); G = gt_len(z["myo"][i], px, py); ok = G > 0; rows.append([np.median(G[ok]) if ok.any() else np.nan] + [np.median(E[:, j]) for j in range(3)]); pr_all.append(np.column_stack([G, E])[ok])
    R = np.array(rows); ok = ~np.isnan(R).any(1); print(split, "windows", ok.sum(), "median GT thickness (px)", np.median(R[ok, 0]).round(2))
    for j, n in enumerate(["E1 intensity max", "E2 half-fall", "E3 steepest drop"]):
        print(f" {n:18s} window-level corr with GT thickness {np.corrcoef(R[ok,0],R[ok,1+j])[0,1]:+.3f}  Spearman {ndi.rank_filter if False else __import__('scipy.stats',fromlist=['x']).spearmanr(R[ok,0],R[ok,1+j])[0]:+.3f}  median est {np.median(R[ok,1+j]):.1f}")
    A = np.concatenate(pr_all); print("per-ray corr", [round(float(np.corrcoef(A[:, 0], A[:, 1 + j])[0, 1]), 3) for j in range(3)], "n rays", len(A))
