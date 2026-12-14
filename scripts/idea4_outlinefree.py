"""Idea 4: outline-free label-free global score. Adult VAL, labelled ED->ES windows (frame selection from the dataset labels for now), NO outline anywhere: tracker = Baseline A (echo_A_s0, trained with smoothness only, no
ring/outline penalty), per-video refinement WITHOUT incompressibility (no ring), shrinkage = mean divergence of the ED->ES displacement inside the generic elliptical ROI prior (scripts/crude_outline.py, no labels).
Scores (larger = more abnormal): -mean(div D_ES) over the ROI; also over a darker-pixel-weighted ROI (blood pool weight from the ED frame). AUROC EF<40 vs >=50 dev / check / full. Output reports/improve2/idea4_outlinefree.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.crude_outline import roi_mask  # noqa: E402
from scripts.train_baseline import load, predict_fields  # noqa: E402
from src.losses.registration import jacobian_det  # noqa: E402
from src.models.refine import chain_fields, gaussian_blur, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402

va = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "VAL", 1300); n = len(va["ef"]); ef = va["ef"]; roi = torch.from_numpy(roi_mask().astype(np.float32)).cuda()[:-1, :-1]; rows = {}  # Jacobian grid is (H-1, W-1)
m = RegUNet(base=16, depth=3).cuda(); m.load_state_dict(torch.load("runs/echo_A_s0/model.pt")); m.eval(); out = {k: np.zeros(n) for k in ("roi_area", "roi_area_dark", "roi_area_norefine")}
for i in range(n):
    x = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()
    with torch.no_grad():
        D0 = chain_fields(predict_fields(m, x))
    D1 = refine(x, D0, steps=100, lam=0.5, inc_mask=None, lam_inc=0.0, lam_fold=100.0)  # no outline / ring anywhere
    for key, D in (("roi_area", D1), ("roi_area_norefine", D0)):
        J = jacobian_det(D[-1:])[0]; out[key][i] = float((J * roi).sum() / roi.sum())  # mean area ratio of the generic ROI (J < 1 = shrinking)
    dark = torch.exp(-((gaussian_blur(x[0:1, None], 3.0)[0, 0] - x[0].mean()) / x[0].std().clamp_min(1e-3)).clamp_min(-3).clamp_max(3) * 2)[:-1, :-1] * roi; J = jacobian_det(D1[-1:])[0]; out["roi_area_dark"][i] = float((J * dark).sum() / dark.sum().clamp_min(1e-6))
    if i % 200 == 0:
        print(i, n, flush=True)
k = (ef < 40) | (ef >= 50); idx = np.arange(n); au = lambda s, sel: roc_auc_score(ef[sel & k] < 40, s[sel & k]); res = []
for nm, s in out.items():
    res.append(dict(score=nm, dev=round(au(s, idx % 2 == 0), 3), check=round(au(s, idx % 2 == 1), 3), full=round(au(s, idx >= 0), 3)))
df = pd.DataFrame(res); df.to_csv("reports/improve2/idea4_outlinefree.csv", index=False); print(df.to_string(index=False)); np.savez("data/cache/idea4_scores.npz", **out, ef=ef)
