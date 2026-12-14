"""Contour displacement profiles (src/metrics/contour_disp.py) from the label-free adult pipeline (tracker lf_adult_trk + 100-step refinement; REFINE env for other step counts). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.contour_extract adult_train|adult_val|hmcqu
adult_train: the 800 NORMAL adult TRAIN windows of the matrix recipe (templates); adult_val: all VAL windows (development split for the global score); hmcqu: the 160 HMC-QU windows (data/cache/hmcqu_windows.npz, REFINE=100 fields already stored).
Output data/cache/contour_{name}.npz: s (n,120), radial (n,120), normal_in (n,120), flux_fac (n,), warp_fac (n,) fractional area change from the warped ED mask (the existing global score), ef, ok. Profiles are taken at the last frame (ES) of the window."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics.contour_disp import profile  # noqa: E402

name = sys.argv[1]; S, RAD, NIN, FLX, WFAC, EF, OK = [], [], [], [], [], [], []
if name == "hmcqu":
    W = np.load("data/cache/hmcqu_windows.npz"); f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; ed, Dn = W["ed"], W["D"]; items = [(ed[i], Dn[i, -1].astype(np.float32), np.nan) for i in range(len(ed))]
else:
    from scripts.matrix_labelfree import refined, tracker_of
    from scripts.matrix_ours import ROOT, get
    from scripts.train_baseline import load
    from src.models.warp import warp
    trk = tracker_of("adult"); R = int(os.environ.get("REFINE", "100"))
    if name == "adult_train":
        cyc, em, ef, _ = get("adult", "train"); assert (ef >= 50).all(); sub = np.random.default_rng(0).permutation(len(em))[:800]; src = [(cyc[i], em[i], float(ef[i])) for i in sub]
    else:
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); src = [(d["cycle"][i], d["ed"][i], float(d["ef"][i])) for i in range(len(d["ef"]))]
    items = []
    for n_, (c, m, e) in enumerate(src):
        if m.sum() < 50:
            items.append((m, None, e)); continue
        x, D, band = refined(trk, c, m); ee = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            wf = 1 - float(warp(ee, D[-1:]).sum() / ee.sum())
        items.append((m, D[-1].cpu().numpy().astype(np.float32), e, wf))
        if n_ % 200 == 0:
            print(name, n_, len(src), flush=True)
for it in items:
    m, D, e = it[:3]; wf = it[3] if len(it) > 3 else np.nan; p = None if D is None else (profile(m, D) if m.sum() >= 50 else None)
    if p is None:
        S.append(np.full(120, np.nan)); RAD.append(np.full(120, np.nan)); NIN.append(np.full(120, np.nan)); FLX.append(np.nan); WFAC.append(np.nan); OK.append(False)
    else:
        S.append(p["s"]); RAD.append(p["radial"]); NIN.append(p["normal_in"]); FLX.append(p["flux_fac"]); WFAC.append(wf); OK.append(True)
    EF.append(e)
np.savez(f"data/cache/contour_{name}.npz", s=np.stack(S), radial=np.stack(RAD), normal_in=np.stack(NIN), flux_fac=np.array(FLX), warp_fac=np.array(WFAC), ef=np.array(EF), ok=np.array(OK)); print("saved", name, int(np.sum(OK)))
