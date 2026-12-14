"""Robustness of the tracker score to (a) the GIVEN ED outline (dilation / erosion by 1-3 px, random shift of 2 / 4 px) and (b) the video (Gaussian noise of 0.25 / 0.5 of the window's grey-level sd, temporal sub-sampling by 2 / 3), on the four own-source test cells (adult, ped_a4c, camus, acdc). Score = - fractional area change of the ED cavity at ES (tracked), AUROC EF<40 vs >=50 (ACDC per patient). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.paper_sensitivity -> paper/tables/sensitivity_outline.json"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

PERT = ["none", "dilate 1", "dilate 2", "dilate 3", "erode 1", "erode 2", "erode 3", "shift 2", "shift 4", "noise 0.25", "noise 0.5", "every 2nd frame", "every 3rd frame"]; import os, yaml
SEED = int(os.environ.get('SEED', '0')); rng = np.random.default_rng(SEED)


def morph(m, k):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(k) + 1, 2 * abs(k) + 1)); return (cv2.dilate if k > 0 else cv2.erode)(m.astype(np.uint8), ker).astype(bool)


def fac_of(D, m):
    e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); return 1 - float(warp(e, D[-1:]).sum() / e.sum().clamp(min=1))


out = {}
for ds in ("adult", "ped_a4c", "camus", "acdc"):
    _b = {'adult': 'b32d4_edonly_s4000', 'ped_a4c': 'tk32_ped_a4c', 'camus': 'tk32_camus', 'acdc': 'tk32_acdc'}[ds]; _n = _b if SEED == 0 else f'{_b}_seed{SEED}'; _c = yaml.safe_load(open(f'runs/{_n}/config.yaml')); from src.models.unet import RegUNet; trk = RegUNet(base=_c['base'], depth=_c['depth']).cuda(); trk.load_state_dict(torch.load(f'runs/{_n}/model.pt')); trk.eval(); cy, em, ef, grp = get(ds, "test"); F = {p: np.full(len(cy), np.nan) for p in PERT}
    for i in range(len(cy)):
        m = em[i]
        if m.sum() < 50:
            continue
        x = torch.from_numpy(np.asarray(cy[i], np.float32)).cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x)); F["none"][i] = fac_of(D, m)
            for k in (1, 2, 3):
                F[f"dilate {k}"][i] = fac_of(D, morph(m, k)); F[f"erode {k}"][i] = fac_of(D, morph(m, -k)) if morph(m, -k).sum() > 20 else np.nan
            for sh in (2, 4):
                d = rng.integers(-sh, sh + 1, 2); F[f"shift {sh}"][i] = fac_of(D, np.roll(m, tuple(d), (0, 1)))
            for sg in (0.25, 0.5):
                xn = x + sg * torch.randn_like(x) * x.std(); Dn = chain_fields(predict_fields(trk, xn)); F[f"noise {sg}"][i] = fac_of(Dn, m)
            for st in (2, 3):
                idx = np.unique(np.r_[np.arange(0, len(x), st), len(x) - 1]); Ds = chain_fields(predict_fields(trk, x[idx])); F["every %s frame" % {2: "2nd", 3: "3rd"}[st]][i] = fac_of(Ds, m)
    res = {}
    for p in PERT:
        s = -F[p]; ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=np.asarray(grp)[ok]))
        if ds == "acdc":
            df = df.groupby("g").mean()
        k = (df.ef < 40) | (df.ef >= 50); res[p] = round(float(roc_auc_score(df.ef[k] < 40, df.s[k])), 3)
    out[ds] = res; print(ds, res, flush=True)
json.dump(out, open(f"paper/tables/sensitivity_outline_s{SEED}.json", "w"), indent=1)
