"""Downstream value of a tracker: global contraction score on adult VAL (development split). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.tracker_eval RUN_NAME [REFINE_STEPS=0]
RUN_NAME = runs/RUN_NAME/{config.yaml,model.pt} (scripts/train_tracker.py). Chained fields (+ optional per-video refinement with REFINE_STEPS steps per blur level), score = minus the fractional area change of the warped ED cavity at the last (ES) frame; AUROC EF<40 vs >=50, mean tracked FAC, correlation with EF. Output reports/phase3/tracker_eval_dev.csv"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 0; cfg = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()
d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); fac, ef = [], []; t0 = time.time()
for i in range(len(d["ef"])):
    m = d["ed"][i]
    if m.sum() < 50:
        continue
    x = torch.from_numpy(d["cycle"][i].astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    if R > 0:
        D = refine(x, D, steps=R, lam=0.5, inc_mask=torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
    with torch.no_grad():
        fac.append(1 - float(warp(e, D[-1:]).sum() / e.sum()))
    ef.append(float(d["ef"][i]))
fac, ef = np.array(fac), np.array(ef); k = (ef < 40) | (ef >= 50); row = dict(tracker=name, refine_steps=R, auroc=round(float(roc_auc_score(ef[k] < 40, -fac[k])), 3), mean_fac=round(float(fac.mean()), 3), corr_ef=round(float(np.corrcoef(fac, ef)[0, 1]), 3), sec_per_window=round((time.time() - t0) / len(fac), 2)); print(row, flush=True)
pd.DataFrame([row]).to_csv("reports/phase3/tracker_eval_dev.csv", mode="a", header=not Path("reports/phase3/tracker_eval_dev.csv").exists(), index=False)
