"""Regional (6 Lagrangian sectors around the ED cavity centroid) wall read-outs on ACDC short-axis: per sector thickness at ED, thickening h_ES/h_ED-1, circumferential strain L_ES/L_ED-1 (endocardial arc), field divergence in the wall. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 .venv/bin/python -m scripts.hcm_regional train|test
Output reports/phase3/hcm/acdc_regional_{split}.npz: R (n, 6, 4) = [h_ed/r, thickening, circ, div], ef, group, patient."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

NS = 6


def edge(m):
    return m & ~ndi.binary_erosion(m)


def feats(trk, cyc, m, mm):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); H, W = m.shape; cy, cx = [v.mean() for v in np.nonzero(m)]; yy, xx = np.mgrid[:H, :W]; ang = (np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * NS; sec = np.clip(ang.astype(int), 0, NS - 1)
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; t = int(torch.argmin(A.flatten(1).sum(1))); cav = (A[t] > .5).cpu().numpy(); d = D[t:t + 1]
        dd = D[t].cpu().numpy(); div = np.gradient(dd[0], axis=1) + np.gradient(dd[1], axis=0); r0 = np.sqrt(m.sum() / np.pi); eb0 = edge(m); eb1 = edge(cav); out = np.full((NS, 4), np.nan)
        for s in range(NS):
            ms = mm & (sec == s)
            if ms.sum() < 10:
                continue
            ws = (warp(torch.from_numpy(ms.astype(np.float32))[None, None].cuda(), d)[0, 0] > .5).cpu().numpy(); L0 = (eb0 & ndi.binary_dilation(ms, iterations=2)).sum(); L1 = (eb1 & ndi.binary_dilation(ws, iterations=2)).sum()
            if L0 < 2 or L1 < 2 or ws.sum() < 5:
                continue
            h0 = ms.sum() / L0; h1 = ws.sum() / L1; out[s] = [h0 / r0, h1 / h0 - 1, L1 / L0 - 1, np.abs(div[ws]).mean()]
    return out


if __name__ == "__main__":
    split = sys.argv[1]; trk = tracker_v2("acdc")
    if split == "train":
        d = load({"dataset": "acdc"}, "TRAIN", 0); cy, em, edm, ef, grp, pat = d["cycle"], d["ed"], d["edm"], np.asarray(d["ef"], float), np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])
    else:
        z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); cy, em, edm, ef, grp, pat = z["cycle"], z["ed"], z["edm"], z["ef"].astype(float), z["group"].astype(str), z["patient"].astype(str)
    R = np.stack([feats(trk, cy[i], em[i], edm[i]) if em[i].sum() >= 50 else np.full((NS, 4), np.nan) for i in range(len(em))]); np.savez(f"reports/phase3/hcm/acdc_regional_{split}.npz", R=R, ef=ef, group=grp, patient=pat); print("done", split, R.shape, flush=True)
