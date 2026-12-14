"""Zero-shot label-free pipeline on HMC-QU A2C (adult A4C-trained tracker, heads, circuits, normal template; nothing trained on A2C). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_a2c_extract
Same procedure as scripts.hmcqu_extract (ES = frame of minimal tracked cavity area, ED->ES window resampled to 25 frames, 100-step refinement) on data/cache/hmcqu_a2c.npz, plus the contour displacement profiles at ES (src/metrics/contour_disp.py). Output data/cache/hmcqu_a2c_feats.npz: ok, F, brk, qs, cent, warp_fac, radial, normal_in, flux_fac, es, labels, names."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.contour_disp import profile  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from src.models.warp import warp  # noqa: E402

d = np.load("data/cache/hmcqu_a2c.npz", allow_pickle=True); n = len(d["names"]); trk = tracker_of("adult"); P = part("a4c"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lf_adult_heads_s{s}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); circs = []
for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
    m = make_model("shared", 6, f=4).cuda(); m.load_state_dict(sdict); circs.append((m.eval(), std, qmu, qsd, w, sign))
O = {k: [] for k in ("ok", "F", "brk", "qs", "cent", "warp_fac", "radial", "normal_in", "flux_fac", "es")}
for i in range(n):
    m = d["ed"][i]; fr = d["frames"][i].astype(np.float32); fail = m.sum() < 50
    if not fail:
        full = zscore(resample_time(fr, 25)).astype(np.float32); x = torch.from_numpy(full).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x)); area = np.array([float(warp(e, D[t:t + 1]).sum() / e.sum()) for t in range(25)])
        es = int(np.argmin(area[3:22]) + 3); win = zscore(resample_time(full[:es + 1], 25)).astype(np.float32); x = torch.from_numpy(win).cuda(); band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach(); pr = profile(m, D[-1].cpu().numpy().astype(np.float32)); fail = pr is None
    if fail:
        O["ok"].append(False); O["F"].append(np.full((6, 25, 4), np.nan)); O["brk"].append(np.full((3, 6, 24), np.nan)); O["qs"].append(np.full((3, 6, 4), np.nan)); O["cent"].append(np.full((6, 2), np.nan)); O["warp_fac"].append(np.nan); O["radial"].append(np.full(120, np.nan)); O["normal_in"].append(np.full(120, np.nan)); O["flux_fac"].append(np.nan); O["es"].append(-1); continue
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]
    with torch.no_grad():
        F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win, wedge, D.cpu().numpy()) for h in heads)]); qs = np.stack([c[0](torch.from_numpy(c[1](F[None])).float().cuda())[1][0].cpu().numpy() for c in circs]); wf = 1 - float(warp(e, D[-1:]).sum() / e.sum())
    yy, xx = np.mgrid[:112, :112]; cent = np.array([[(xx * s_).sum() / (s_.sum() + 1e-6), (yy * s_).sum() / (s_.sum() + 1e-6)] for s_ in sg])
    O["ok"].append(True); O["F"].append(F); O["brk"].append(brk); O["qs"].append(qs); O["cent"].append(cent); O["warp_fac"].append(wf); O["radial"].append(pr["radial"]); O["normal_in"].append(pr["normal_in"]); O["flux_fac"].append(pr["flux_fac"]); O["es"].append(es)
    if i % 20 == 0:
        print(i, n, flush=True)
np.savez("data/cache/hmcqu_a2c_feats.npz", **{k: np.array(v) for k, v in O.items()}, labels=d["labels"], names=d["names"]); print("saved", int(np.sum(O["ok"])), "ok of", n)
