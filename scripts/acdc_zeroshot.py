"""ACDC TRAIN patients (development only; TEST untouched): zero-shot echo-trained trackers on mid-ventricular short-axis slices, human ED outline. Usage: python -m scripts.acdc_zeroshot
Per slice: Dice of the warped ED cavity vs the human ES cavity, tracked ES/ED cavity-area ratio (raw chain and refined). Per patient: mean over slices -> AUROC for EF<40 vs EF>=50
(EF from the 3D masks, evaluation only) and per-group AUROC vs NOR. Oracle row: ES/ED area ratio of the human masks. Output reports/acdc/zeroshot_dev.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.metrics.tracking import dice  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

split = sys.argv[1] if len(sys.argv) > 1 else "train"
assert split == "train", "ACDC test split is evaluated only by the frozen one-shot scripts"
z = np.load("data/cache/acdc_train_sax.npz"); n = len(z["ef"]); rows = pd.DataFrame(dict(patient=z["patient"], group=z["group"], ef=z["ef"]))
rows["oracle_ratio"] = z["es"].sum((1, 2)) / np.maximum(z["ed"].sum((1, 2)), 1); rows["dice_noop"] = [dice(z["ed"][i], z["es"][i]) for i in range(n)]
for name in ("trk6_s0", "psaxR_B_s0"):
    m = RegUNet(base=16, depth=3).cuda(); m.load_state_dict(torch.load(f"runs/{name}/model.pt")); m.eval(); bands = band_masks(z["ed"], 7)
    for kind in ("raw", "ref"):
        dd, rr = [], []
        for i in range(n):
            x = torch.from_numpy(z["cycle"][i].astype(np.float32)).cuda()
            with torch.no_grad():
                D = chain_fields(predict_fields(m, x))
            if kind == "ref":
                D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
            e = torch.from_numpy(z["ed"][i].astype(np.float32))[None, None].cuda(); w = warp(e, D[-1:])[0, 0].cpu().numpy() > 0.5
            dd.append(dice(w, z["es"][i])); rr.append(w.sum() / max(z["ed"][i].sum(), 1))
        rows[f"dice_{name}_{kind}"] = dd; rows[f"ratio_{name}_{kind}"] = rr; print(name, kind, "Dice", round(float(np.mean(dd)), 3), flush=True)
Path("reports/acdc").mkdir(parents=True, exist_ok=True); rows.to_csv("reports/acdc/zeroshot_dev_slices.csv", index=False)
P = rows.groupby("patient").agg({**{c: "mean" for c in rows.columns if c not in ("patient", "group")}, "group": "first"}); print("noop Dice", round(rows.dice_noop.mean(), 3))
ef = P.ef.values; keep = (ef < 40) | (ef >= 50); out = []
for c in [c for c in P.columns if c.startswith("ratio") or c == "oracle_ratio"]:
    out.append(dict(score=c, auroc_ef40=round(roc_auc_score(ef[keep] < 40, P[c][keep]), 3), **{f"{g}_vs_NOR": round(roc_auc_score(P.group[P.group.isin(["NOR", g])] == g, P[c][P.group.isin(["NOR", g])]), 3) for g in ("MINF", "DCM", "HCM", "RV")}))
df = pd.DataFrame(out); df.to_csv("reports/acdc/zeroshot_dev.csv", index=False); print(df.to_string(index=False)); print("patients EF<40", int((ef < 40).sum()), "EF>=50", int((ef >= 50).sum()))
