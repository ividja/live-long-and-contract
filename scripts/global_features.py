"""Global contraction features from the fields of a label-free tracker (development on adult VAL). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.global_features TRACKER_RUN SPLIT[val|test:TARGET] [REFINE=0]
Per window: FAC(t) = fractional area change of the warped ED cavity at every frame (25 values), GLS-like longitudinal shortening = relative arc-length change of the displaced endocardial contour at ES (src/metrics/contour_disp.py: B-spline contour, forward displacement by fixed-point inversion), radial shortening, boundary-flux FAC.
Output data/cache/gf_{TRACKER}_{SPLIT}_r{REFINE}.npz (fac_t (n,25), gls, radial, flux, ef, group, ok)."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.contour_disp import canonical_contour, forward_disp  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

run, split = sys.argv[1], sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 0; cfg = yaml.safe_load(open(f"runs/{run}/config.yaml")); trk = RegUNet(in_ch=4 if cfg.get("ctx", False) else 2, base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{run}/model.pt")); trk.eval()
if split == "val":
    d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef, grp = d["cycle"], d["ed"], d["ef"].astype(float), np.arange(len(d["ef"])).astype(str)
else:
    cy, em, ef, grp = get(split.split(":")[1], "test"); grp = np.asarray(grp).astype(str)
n = len(em); O = dict(fac_t=np.full((n, 25), np.nan), gls=np.full(n, np.nan), radial=np.full(n, np.nan), flux=np.full(n, np.nan), ok=np.zeros(n, bool))
for i in range(n):
    m = em[i]
    if m.sum() < 50:
        continue
    x = torch.from_numpy(cy[i].astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    if R > 0:
        D = refine(x, D, steps=R, lam=0.5, inc_mask=torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
    with torch.no_grad():
        O["fac_t"][i] = [1 - float(warp(e, D[t:t + 1]).sum() / e.sum()) for t in range(len(D))]
    ct = canonical_contour(m)
    if ct is None:
        continue
    u = forward_disp(D[-1].cpu().numpy().astype(np.float32), ct["pts"]); L0 = np.linalg.norm(np.diff(ct["pts"], axis=0), axis=1).sum(); L1 = np.linalg.norm(np.diff(ct["pts"] + u, axis=0), axis=1).sum(); inw = ct["cen"][None] - ct["pts"]; r = np.linalg.norm(inw, axis=1) + 1e-6
    O["gls"][i] = (L1 - L0) / L0; O["radial"][i] = float(((u * inw / r[:, None]).sum(1) / r).mean()); O["flux"][i] = float(-((u * ct["nrm"]).sum(1) * ct["ds"]).sum() / ct["area"]); O["ok"][i] = True
np.savez(f"data/cache/gf_{run}_{split.replace(':', '_')}_r{R}.npz", ef=ef, group=grp, **O); print("saved", run, split, int(O["ok"].sum()))
