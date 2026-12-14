"""Global contraction score (minus the tracked fractional area change of the ED cavity at ES; no heads, no circuits) for one source tracker on every target's TEST split. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.matrix_ratio_eval TRACKER_RUN SOURCE REFINE_STEPS
TRACKER_RUN: runs/NAME (config.yaml + model.pt; old label-free trackers are lf_SOURCE_trk). Chained fields (+ per-video refinement of REFINE_STEPS steps per blur level), target's human ED outline, labelled ED->ES windows, as the matrix. ACDC: scores averaged per diagnostic group (as the matrix). AUROC EF<40 vs >=50.
Output reports/phase3/ratio_matrix/{TRACKER_RUN}_r{R}.csv (source, target, auroc, n)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

run, src, R = sys.argv[1], sys.argv[2], int(sys.argv[3]); cfg = yaml.safe_load(open(f"runs/{run}/config.yaml")); trk = RegUNet(in_ch=4 if cfg.get("ctx", False) else 2, base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{run}/model.pt")); trk.eval(); rows = []
Path("reports/phase3/ratio_matrix").mkdir(parents=True, exist_ok=True)
for tgt in ("adult", "ped_a4c", "camus", "ped_psax", "acdc"):
    cy, em, ef, grp = get(tgt, "test"); fac = np.full(len(em), np.nan)
    for i in range(len(em)):
        m = em[i]
        if m.sum() < 50:
            continue
        x = torch.from_numpy(cy[i].astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        if R > 0:
            D = refine(x, D, steps=R, lam=0.5, inc_mask=torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
        with torch.no_grad():
            fac[i] = 1 - float(warp(e, D[-1:]).sum() / e.sum())
    np.savez(f"reports/phase3/ratio_matrix/fac_{run}_r{R}_{tgt}.npz", fac=fac, ef=ef, group=np.asarray(grp).astype(str))
    s = -fac; ok = ~np.isnan(s); df = pd.DataFrame(dict(s=s[ok], ef=ef[ok], g=np.asarray(grp)[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); rows.append(dict(source=src, target=tgt, auroc=round(float(roc_auc_score(df.ef[k] < 40, df.s[k])), 3), n=int(k.sum()))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"reports/phase3/ratio_matrix/{run}_r{R}.csv", index=False)
