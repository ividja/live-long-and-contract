"""Does a label-free blood-pool region term in the refinement fix the ES under-contraction? Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.region_ablation LAM [STEPS=20]
Adult VAL (development split): tracker lf_adult_trk chain -> refinement (STEPS per blur level, pipeline settings) with region weight LAM (0 = the baseline refinement); global score = minus the fractional area change of the warped ED cavity at the last (ES) frame; AUROC EF<40 vs >=50, mean tracked FAC (human-mask values are ~0.36-0.43 on CAMUS / ped A4C).
Output reports/phase3/region_ablation_dev.csv"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import tracker_of  # noqa: E402
from scripts.matrix_ours import ROOT  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.refine_region import refine_region, region_probs  # noqa: E402
from src.models.warp import warp  # noqa: E402

LAM = float(sys.argv[1]); STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20; LT2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0; trk = tracker_of("adult"); d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); fac, ef = [], []; t0 = time.time()
for i in range(len(d["ef"])):
    m = d["ed"][i]
    if m.sum() < 50:
        continue
    x = torch.from_numpy(d["cycle"][i].astype(np.float32)).cuda(); band = band_masks(m[None], 7)[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    kw = {}
    if LAM > 0:
        prob, roi = region_probs(x, m, band); kw = dict(lam_region=LAM, region_roi=roi, region_prob=prob, m0=e)
    D = refine_region(x, D, steps=STEPS, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0, lam_t2=LT2, **kw).detach()
    with torch.no_grad():
        fac.append(1 - float(warp(e, D[-1:]).sum() / e.sum()))
    ef.append(float(d["ef"][i]))
fac, ef = np.array(fac), np.array(ef); k = (ef < 40) | (ef >= 50); row = dict(lam=LAM, lam_t2=LT2, steps=STEPS, auroc=round(float(roc_auc_score(ef[k] < 40, -fac[k])), 3), mean_fac=round(float(fac.mean()), 3), corr_ef=round(float(np.corrcoef(fac, ef)[0, 1]), 3), sec_per_window=round((time.time() - t0) / len(fac), 2), n=int(k.sum())); print(row, flush=True)
pd.DataFrame([row]).to_csv("reports/phase3/region_ablation_dev.csv", mode="a", header=not Path("reports/phase3/region_ablation_dev.csv").exists(), index=False)
