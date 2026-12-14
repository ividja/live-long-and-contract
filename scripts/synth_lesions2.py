"""More realistic synthetic regional lesions (idea 1 of the second round; amends scripts.synth_lesions). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.synth_lesions2 SHARD NSHARDS [N=600]
Per normal adult window (the first N of the 800 template windows) 5 samples. 20%: global-only (whole-heart motion attenuated by gamma in [0.15, 0.5]; no regional lesion; severity targets 0). 80%: a regional lesion: centre sixth j of the ED contour, extent 1 or 2 adjacent sixths (50/50), main severity alpha_j in [0.3, 1] per affected sixth (+- 0.2 jitter),
TETHERING (p = 0.7): the neighbouring sixths get 0.4 alpha; spatial HETEROGENEITY: a smooth random modulation in [0.6, 1.4] of the lesion strength; type: attenuation (80%), DYSKINESIS (10%: the zone moves outward, factor -(0.1..0.4)), LATE contraction (10%: the zone follows the field delayed by 1-3 frames, slightly attenuated); with p = 0.5 an additional GLOBAL attenuation gamma in [0, 0.35] on top of the lesion.
Rendering as before (real frames outside the lesion zone, warped ED frame inside, multiplicative speckle-like noise inside; global-only samples are rendered over the whole heart region). Pipeline: tracker + 100-step refinement on the synthetic video, contour displacement profile at ES.
Output data/cache/synth2_shard{SHARD}.npz: win, sev (n,6) severity target per arc sixth (mean lesion strength along the contour), kind (0 global only, 1 attenuation, 2 dyskinesis, 3 late), gamma, radial (n,120), normal_in (n,120), flux."""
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

shard, nsh = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 600; trk = tracker_of("adult"); cyc, em, ef, _ = get("adult", "train"); assert (ef >= 50).all(); sub = np.random.default_rng(0).permutation(len(em))[:800]; rng = np.random.default_rng(500 + shard)
O = {k: [] for k in ("win", "sev", "kind", "gamma", "radial", "normal_in", "flux")}
zone = lambda ct, sel: np.exp(-0.5 * (ndi.distance_transform_edt(~sel) / 9.0) ** 2).astype(np.float32)


def arc_img(ct, j):
    sel = (ct["s"] >= j / 6) & (ct["s"] <= (j + 1) / 6 + 1e-9); img = np.zeros((112, 112), bool); p = np.round(ct["pts"][sel]).astype(int); img[np.clip(p[:, 1], 0, 111), np.clip(p[:, 0], 0, 111)] = True; return img


for wi in range(shard, N, nsh):
    i = sub[wi]; m = em[i]
    if m.sum() < 50:
        continue
    x, D, band = refined(trk, cyc[i], m); ct = canonical_contour(m)
    if ct is None:
        continue
    T = len(x); x0 = x[0:1, None].expand(T, -1, -1, -1); bm = torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda(); heart = torch.from_numpy(ndi.gaussian_filter(ndi.binary_dilation(m, iterations=18).astype(np.float32), 4)).cuda()[None, None]
    Wj = [zone(ct, arc_img(ct, j)) for j in range(6)]; PY, PX = [], []
    for k_ in range(6):
        sel_ = (ct['s'] >= k_ / 6) & (ct['s'] <= (k_ + 1) / 6 + 1e-9); PY.append(np.clip(np.round(ct['pts'][sel_][:, 1]).astype(int), 0, 111)); PX.append(np.clip(np.round(ct['pts'][sel_][:, 0]).astype(int), 0, 111))
    for _ in range(5):
        gamma = 0.0; sev_alpha = np.zeros(6); kind = 1
        if rng.random() < 0.2:
            kind = 0; gamma = float(rng.uniform(0.15, 0.5)); A = np.zeros((112, 112), np.float32); wz = heart; Dm = D * (1 - gamma)
        else:
            c = int(rng.integers(0, 6)); ext = [c] if rng.random() < 0.5 else [c, min(c + 1, 5)]; ext = sorted(set(ext)); main = rng.uniform(0.3, 1.0)
            for j in ext:
                sev_alpha[j] = float(np.clip(main + rng.uniform(-0.2, 0.2), 0.2, 1.0))
            if rng.random() < 0.7:
                for j in (ext[0] - 1, ext[-1] + 1):
                    if 0 <= j < 6 and j not in ext:
                        sev_alpha[j] = 0.4 * main
            mod = np.clip(1 + 0.3 * ndi.gaussian_filter(rng.standard_normal((112, 112)), 10) / 0.05, 0.6, 1.4).astype(np.float32); A = np.clip(sum(float(sev_alpha[j]) * Wj[j] for j in range(6)) * mod, 0, 1).astype(np.float32); At = torch.from_numpy(A).cuda()[None, None]; wz = torch.clamp(sum(torch.from_numpy(Wj[j]).cuda()[None, None] for j in range(6) if sev_alpha[j] > 0), 0, 1)
            u = rng.random(); kind = 1 if u < 0.8 else (2 if u < 0.9 else 3)
            if kind == 1:
                Dm = D * (1 - At)
            elif kind == 2:
                Dm = D * (1 - (1 + float(rng.uniform(0.1, 0.4))) * At)
            else:
                tau = int(rng.integers(1, 4)); idx = torch.clamp(torch.arange(T, device="cuda") - tau, min=0); Dm = (1 - At) * D + At * 0.7 * D[idx]
            if rng.random() < 0.5:
                gamma = float(rng.uniform(0.0, 0.35)); Dm = Dm * (1 - gamma); wz = torch.maximum(wz, heart)
        with torch.no_grad():
            xs = (1 - wz[:, 0]) * x + wz[:, 0] * warp(x0, Dm)[:, 0] * (1 + 0.1 * torch.from_numpy(ndi.gaussian_filter(rng.standard_normal((T, 112, 112)), (0, 1, 1)) / 0.28).float().cuda()); xs[0] = x[0]; D0 = chain_fields(predict_fields(trk, xs))
        D2 = refine(xs, D0, steps=100, lam=0.5, inc_mask=bm, lam_inc=20.0, lam_fold=100.0).detach(); pr = profile(m, D2[-1].cpu().numpy().astype(np.float32))
        if pr is None:
            continue
        sev = np.array([float(A[PY[k], PX[k]].mean()) if kind != 0 else 0.0 for k in range(6)])
        O["win"].append(wi); O["sev"].append(sev); O["kind"].append(kind); O["gamma"].append(gamma); O["radial"].append(pr["radial"]); O["normal_in"].append(pr["normal_in"]); O["flux"].append(pr["flux_fac"])
    if wi % 30 < nsh:
        print("shard", shard, "window", wi, "of", N, "samples", len(O["win"]), flush=True)
np.savez(f"data/cache/synth2_shard{shard}.npz", **{k: np.array(v) for k, v in O.items()}); print("saved shard", shard, len(O["win"]))
