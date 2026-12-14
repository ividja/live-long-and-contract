"""Diagnostic for the question 'is a cycle synchronisation the reason echo-trained trackers fail on MRI cine?'. ACDC TEST human-mask ED->ES windows (the same windows for every tracker), 48 patients with EF<40 / >=50.
For each tracker: AUROC (EF<40 vs >=50, patient mean over slices) of the tracked cavity ratio read at several PHASES t of the window (t = 6, 12, 18, 24 of 0-24; 24 = ES). If a timing mismatch were the cause, the label-trained trackers would recover at some other phase or the
unsupervised ones would fail too; this shows which trackers work at every phase on the same, identically aligned windows. Output reports/improve2/diag_sync_acdc.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from scripts.final_ours_source import tracker  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

assert os.environ.get("TPN_ALLOW_TEST") == "1"
z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); pat = np.array([str(p) for p in z["patient"]]); ef = z["ef"].astype(float); PH = [6, 12, 18, 24]; res = {}


def curve(D, m):
    e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); return [float(warp(e, D[t:t + 1]).sum() / e.sum()) for t in PH]


for name, kind in (("EF-only tracker trained on adult echo (direct)", "trkW_all"), ("ES-outline tracker trained on adult echo (direct)", "trkS_sup"), ("unsupervised tracker trained on adult echo + refinement", "trk6_s0"), ("unsupervised tracker trained on pediatric PSAX + refinement", "psaxR_B_s0"), ("EF-only tracker trained on ACDC (direct)", "tgt_acdc_weak")):
    m = tracker(kind) if kind not in ("trk6_s0", "psaxR_B_s0") else RegUNet(base=16, depth=3).cuda().eval(); 
    if kind in ("trk6_s0", "psaxR_B_s0"):
        m.load_state_dict(torch.load(f"runs/{kind}/model.pt"))
    R = []
    for i in range(len(ef)):
        x = torch.from_numpy(z["cycle"][i].astype(np.float32)).cuda(); mk = z["ed"][i]
        if kind in ("trk6_s0", "psaxR_B_s0"):
            with torch.no_grad():
                D = chain_fields(predict_fields(m, x))
            D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band_masks(mk[None], 7)[0])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
        else:
            with torch.no_grad():
                D = direct_fields(m, x)
        R.append(curve(D, mk))
    d = pd.DataFrame(R, columns=[f"t{t}" for t in PH]); d["patient"] = pat; d["ef"] = ef; P = d.groupby("patient").mean(); k = (P.ef < 40) | (P.ef >= 50); res[name] = {f"phase {t}/24": round(roc_auc_score(P.ef[k] < 40, P[f"t{t}"][k]), 3) for t in PH}; print(name, res[name], flush=True)
pd.DataFrame(res).T.to_csv("reports/improve2/diag_sync_acdc.csv"); print(pd.DataFrame(res).T.to_string())
