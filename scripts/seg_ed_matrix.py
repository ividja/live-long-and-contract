"""Cell-wise evaluation of the ED-trained segmenter score (scripts.seg_ed, version 2: base 48, 40 epochs, synthetic contraction augmentation) on every target's TEST split. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.seg_ed_matrix own|loo|all
own: the segmenter trained on the SOURCE dataset's ED outlines (25 cells); loo: for each target the segmenter trained on the ED outlines of the OTHER four datasets (pure leave-one-dataset-out); all: one segmenter trained on the ED outlines of all five datasets (train splits; test windows never seen).
Score = minus the fractional area change 1 - min_t A_t / A_0 of the predicted cavity over the labelled window (ES = the frame of minimal predicted area; no tracker, no outline needed at inference); also the same with the last frame as ES. Also saved: the Dice between the predicted ED cavity and the GIVEN human ED outline (a label-free reliability measure).
ACDC: slice scores averaged per diagnostic group (as the matrix). AUROC EF<40 vs >=50. Output reports/phase3/segED/{mode}_v2.csv and per-window arrays reports/phase3/segED/v2_{model}_{target}.npz"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "own"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; Path("reports/phase3/segED").mkdir(parents=True, exist_ok=True)
TAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}


def load_model(tag):
    ck = torch.load(f"runs/segED_{tag}/model.pt"); net = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); net.load_state_dict(ck["state"]); return net.eval()


@torch.no_grad()
def areas(net, cy, em):
    n = len(cy); A = np.full((n, cy.shape[1]), np.nan); dice = np.full(n, np.nan)
    for i in range(0, n, 16):
        x = torch.from_numpy(np.asarray(cy[i:i + 16], np.float32)); B, T = x.shape[:2]; pm = (torch.sigmoid(net(x.reshape(-1, 1, *x.shape[-2:]).cuda()))[:, 0] > 0.5).reshape(B, T, *x.shape[-2:]); A[i:i + B] = pm.sum((2, 3)).cpu().numpy(); h = torch.from_numpy(np.asarray(em[i:i + B]).astype(bool)).cuda(); pe = pm[:, 0]; dice[i:i + B] = (2 * (pe & h).sum((1, 2)) / (pe.sum((1, 2)) + h.sum((1, 2)) + 1e-6)).cpu().numpy()
    return A, dice


if __name__ == "__main__":  # importing load_model / areas must not run the evaluation
    rows = []
    for src in (DS if mode == "own" else ["loo" if mode == "loo" else "all"]):
        for tgt in DS:
            tag = TAG[src] if mode == "own" else (f"loo_{tgt}_v2" if mode == "loo" else "all_v2"); cy, em, ef, grp = get(tgt, "test"); A, dice = areas(load_model(tag), cy, em); a0 = A[:, 0]; fac_min = np.where(a0 > 20, 1 - A.min(1) / np.maximum(a0, 1), np.nan); fac_last = np.where(a0 > 20, 1 - A[:, -1] / np.maximum(a0, 1), np.nan)
            np.savez(f"reports/phase3/segED/v2_{tag}_{tgt}.npz", fac_min=fac_min, fac_last=fac_last, dice_ed=dice, ef=ef, group=np.asarray(grp).astype(str)); out = dict(source=src, target=tgt, ED_dice=round(float(np.nanmean(dice)), 3))
            for nm, fac in (("auroc_min", fac_min), ("auroc_last", fac_last)):
                ok = ~np.isnan(fac); df = pd.DataFrame(dict(s=-fac[ok], ef=np.asarray(ef)[ok], g=np.asarray(grp)[ok]))
                if tgt == "acdc":
                    df = df.groupby("g").mean()
                k = (df.ef < 40) | (df.ef >= 50); out[nm] = round(float(roc_auc_score(df.ef[k] < 40, df.s[k])), 3)
            rows.append(out); print(out, flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"reports/phase3/segED/{mode}_v2.csv", index=False); print(d.pivot(index="source", columns="target", values="auroc_min").round(3)); print("mean (min-area readout)", round(d.auroc_min.mean(), 3), "| last-frame readout", round(d.auroc_last.mean(), 3))
