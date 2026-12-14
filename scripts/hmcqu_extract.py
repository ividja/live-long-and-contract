"""Zero-shot label-free pipeline on HMC-QU A4C (adult EchoNet source: tracker lf_adult_trk, 3 heads, 3 circuits; all trained on NORMAL adult hearts only; nothing is trained or tuned on HMC-QU labels). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_extract [REFINE=100]
Per recording: the cycle (ED -> ED, resampled to 25 frames) -> chained tracker fields -> ES = frame of minimal tracked cavity area -> window ED..ES resampled to 25 frames (as the ED->ES windows of the other datasets) -> per-video refinement (REFINE steps per blur level, 100 = the baseline pipeline of record)
-> per-segment features F (6,25,4), per-segment head break (3,6,24), per-segment circuit latents, segment centroids at ED, tracked cavity area ratio. Output data/cache/hmcqu_feats_r{REFINE}.npz"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from src.models.warp import warp  # noqa: E402

R = int(sys.argv[1]) if len(sys.argv) > 1 else 100; d = np.load("data/cache/hmcqu_a4c.npz", allow_pickle=True); n = len(d["names"]); trk = tracker_of("adult"); P = part("a4c"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lf_adult_heads_s{s}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); circs = []
for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
    m = make_model("shared", 6, f=4).cuda(); m.load_state_dict(sdict); circs.append((m.eval(), std, qmu, qsd, w, sign))
out = dict(F=[], brk=[], qs=[], cent=[], ratio=[], es=[], ok=[])
for i in range(n):
    m = d["ed"][i]; fr = d["frames"][i].astype(np.float32)
    if m.sum() < 50:
        out["ok"].append(False); [out[k].append(None) for k in ("F", "brk", "qs", "cent", "ratio", "es")]; continue
    full = zscore(resample_time(fr, 25)).astype(np.float32); x = torch.from_numpy(full).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); area = np.array([float(warp(e, D[t:t + 1]).sum() / e.sum()) for t in range(25)])
    es = int(np.argmin(area[3:22]) + 3); win = zscore(resample_time(full[:es + 1], 25)).astype(np.float32); x = torch.from_numpy(win).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    if R > 0:
        D = refine(x, D, steps=R, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]
    F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win, wedge, D.cpu().numpy()) for h in heads)])
    with torch.no_grad():
        qs = [c[0](torch.from_numpy(c[1](F[None])).float().cuda())[1][0].cpu().numpy() for c in circs]
    yy, xx = np.mgrid[:112, :112]; cent = np.array([[(xx * s_).sum() / (s_.sum() + 1e-6), (yy * s_).sum() / (s_.sum() + 1e-6)] for s_ in sg])
    out["ok"].append(True); out["F"].append(F); out["brk"].append(brk); out["qs"].append(np.stack(qs)); out["cent"].append(cent); out["ratio"].append(float(warp(e, D[-1:]).sum() / e.sum())); out["es"].append(es)
    if i % 20 == 0:
        print(i, n, flush=True)
ok = np.array(out["ok"]); z0 = lambda k, shp: np.stack([a if a is not None else np.full(shp, np.nan, np.float32) for a in out[k]])
np.savez(f"data/cache/hmcqu_feats_r{R}.npz", ok=ok, F=z0("F", (6, 25, 4)), brk=z0("brk", (3, 6, 24)), qs=z0("qs", (3, 6, 4)), cent=z0("cent", (6, 2)), ratio=np.array([np.nan if r is None else r for r in out["ratio"]]), es=np.array([-1 if r is None else r for r in out["es"]]), names=d["names"], labels=d["labels"], has_gt=d["has_gt"]); print("saved", ok.sum())
