"""Synthetic regional lesions from displacement fields (idea 3). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.synth_lesions SHARD NSHARDS [N=600]
For the first N of the 800 NORMAL adult TRAIN windows used for the contour template (same permutation as scripts.contour_extract adult_train): the label-free pipeline gives the refined ED-anchored field D; a lesion is a segment j (one of the six arc-length sixths of the ED endocardial contour) and a severity alpha in [0.4, 1]: the motion inside a smooth region around that contour arc is attenuated, D' = (1 - alpha w) D (w: Gaussian falloff, sigma 9 px, around the arc),
and a synthetic video is rendered x'_t = (1 - w) x_t + w warp(x_0, D'_t) (real frames outside the lesion zone). The pipeline (tracker + 100-step refinement) is then run on the synthetic video and the contour displacement profile at ES is extracted (src/metrics/contour_disp.py). 3 lesions per window (distinct segments).
Output data/cache/synth_lesions_shard{SHARD}.npz: win (window index into the 800), seg (j), alpha, radial (n,120), normal_in (n,120), flux (n,)."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import refined, tracker_of  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.metrics.contour_disp import canonical_contour, profile  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.warp import warp  # noqa: E402

shard, nsh = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 600; trk = tracker_of("adult"); cyc, em, ef, _ = get("adult", "train"); assert (ef >= 50).all(); sub = np.random.default_rng(0).permutation(len(em))[:800]; rng = np.random.default_rng(100 + shard)
out = dict(win=[], seg=[], alpha=[], radial=[], normal_in=[], flux=[])
for wi in range(shard, N, nsh):
    i = sub[wi]; m = em[i]
    if m.sum() < 50:
        continue
    x, D, band = refined(trk, cyc[i], m); ct = canonical_contour(m)
    if ct is None:
        continue
    segs = rng.permutation(6)[:3]
    for j in segs:
        sel = (ct["s"] >= j / 6) & (ct["s"] <= (j + 1) / 6 + 1e-9); img = np.zeros((112, 112), bool); p = np.round(ct["pts"][sel]).astype(int); img[np.clip(p[:, 1], 0, 111), np.clip(p[:, 0], 0, 111)] = True
        w = np.exp(-0.5 * (ndi.distance_transform_edt(~img) / 9.0) ** 2).astype(np.float32); wt = torch.from_numpy(w).cuda()[None, None]; alpha = float(rng.uniform(0.4, 1.0)); Dm = D * (1 - alpha * wt); x0 = x[0:1, None].expand(len(x), -1, -1, -1)
        with torch.no_grad():
            xs = (1 - wt[:, 0]) * x + wt[:, 0] * warp(x0, Dm)[:, 0]; xs[0] = x[0]; D0 = chain_fields(predict_fields(trk, xs))
        D2 = refine(xs, D0, steps=100, lam=0.5, inc_mask=torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach(); pr = profile(m, D2[-1].cpu().numpy().astype(np.float32))
        if pr is None:
            continue
        out["win"].append(wi); out["seg"].append(int(j)); out["alpha"].append(alpha); out["radial"].append(pr["radial"]); out["normal_in"].append(pr["normal_in"]); out["flux"].append(pr["flux_fac"])
    if wi % 30 < nsh:
        print("shard", shard, "window", wi, "of", N, "n lesions", len(out["win"]), flush=True)
np.savez(f"data/cache/synth_lesions_shard{shard}.npz", **{k: np.array(v) for k, v in out.items()}); print("saved shard", shard, len(out["win"]))
