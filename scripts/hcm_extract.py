"""Wall + field read-outs for hypertrophic (high-EF) pathology on ACDC short-axis cine MRI: static wall thickness from the GIVEN ED myocardium annotation, tracked wall thickening / circumferential strain, and the Hodge pressure (Lagrange multiplier of incompressibility) of the tracked field. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 .venv/bin/python -m scripts.hcm_extract train|test
Tracker = tk32_acdc (trained on NOR training hearts only). Domain = ED cavity + ED myocardium warped to the ES frame by the chained field. Pressure: solve  lap(phi) = div(D)  on the domain (graph Laplacian, Neumann boundary); dp = mean(phi | cavity) - mean(phi | myocardium) in units of r^2 (r = ES-equivalent cavity radius), stress index S = (dp / r^2) * r / h  (Laplace law, h = ES wall thickness).
Output reports/phase3/hcm/acdc_{split}.npz (F, names, ef, group(disease), patient)."""
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

NAMES = ["h_ed", "h_over_r_ed", "mass_vol_ed", "fac", "circ_strain", "thickening", "myo_area_ratio", "div_myo", "dp", "stress_S", "dp_over_fac"]


def perim(m):
    return float((m & ~ndi.binary_erosion(m)).sum())


def poisson_dp(dx, dy, cav, myo):
    dom = cav | myo; idx = -np.ones(dom.shape, int); idx[dom] = np.arange(dom.sum()); n = int(dom.sum()); ys, xs = np.nonzero(dom); rows, cols = [], []
    for ddy, ddx in ((0, 1), (1, 0)):
        y2, x2 = ys + ddy, xs + ddx; ok = (y2 < dom.shape[0]) & (x2 < dom.shape[1]); ok[ok] = dom[y2[ok], x2[ok]]; rows += [idx[ys[ok], xs[ok]]]; cols += [idx[y2[ok], x2[ok]]]
    r = np.concatenate(rows); c = np.concatenate(cols); W = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); W = W + W.T; L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    div = np.gradient(dx, axis=1) + np.gradient(dy, axis=0); b = -div[dom]; b = b - b.mean(); phi, _ = sla.cg(L + 1e-6 * sp.eye(n), b, maxiter=500); phi_full = np.zeros(dom.shape); phi_full[dom] = phi
    return float(phi_full[cav].mean() - phi_full[myo].mean()) if cav.sum() and myo.sum() else np.nan, float(np.abs(div[myo]).mean()) if myo.sum() else np.nan


def feats(trk, cyc, m, mm):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); em = torch.from_numpy(mm.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; t = int(torch.argmin(A.flatten(1).sum(1))); cav = (A[t] > .5).cpu().numpy(); myo = (warp(em, D[t:t + 1])[0, 0] > .5).cpu().numpy(); d = D[t].cpu().numpy()
    ac, am = float(m.sum()), float(mm.sum()); pe = perim(m); h0 = am / max(pe, 1); r0 = np.sqrt(ac / np.pi)
    if cav.sum() < 20 or myo.sum() < 20 or pe < 5:
        return [np.nan] * len(NAMES)
    p1 = perim(cav); h1 = myo.sum() / max(p1, 1); r1 = np.sqrt(cav.sum() / np.pi); fac = cav.sum() / ac; dp, dv = poisson_dp(d[0], d[1], cav, myo); dpn = dp / r1 ** 2
    return [h0, h0 / r0, am / ac, fac, p1 / pe - 1, h1 / h0 - 1, myo.sum() / am - 1, dv, dpn, dpn * r1 / max(h1, 1e-3), dpn / max(1 - fac, 1e-3)]


if __name__ == "__main__":
    split = sys.argv[1]; trk = tracker_v2("acdc"); Path("reports/phase3/hcm").mkdir(parents=True, exist_ok=True)
    if split == "train":
        d = load({"dataset": "acdc"}, "TRAIN", 0); cy, em, edm, ef, grp, pat = d["cycle"], d["ed"], d["edm"], np.asarray(d["ef"], float), np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])
    else:
        z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); cy, em, edm, ef, grp, pat = z["cycle"], z["ed"], z["edm"], z["ef"].astype(float), z["group"].astype(str), z["patient"].astype(str)
    F = np.array([feats(trk, cy[i], em[i], edm[i]) if em[i].sum() >= 50 else [np.nan] * len(NAMES) for i in range(len(em))]); np.savez(f"reports/phase3/hcm/acdc_{split}.npz", F=F, names=NAMES, ef=ef, group=grp, patient=pat); print("done", split, F.shape, flush=True)
