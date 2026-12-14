"""Chain (network only) vs per-video refined tracking on VAL videos. Usage: python -m scripts.eval_refine RUN N_VIDEOS [steps] [lam]
RUN: a tracker run dir under runs/ (state dict in model.pt). Reports Dice/HD95/shrink captured/corr with EF for both."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, pen_masks, predict_fields  # noqa: E402
from src.metrics.tracking import area_drift, dice, hd95, pct_negative_jacobian  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def metrics(Ds, data, i, bands):
    ed = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].cuda(); es = data["es"][i]
    wT = warp(ed, Ds[-1:]); warped = (wT[0, 0] > 0.5).cpu().numpy()
    b0 = torch.from_numpy(bands[i])[None, None].cuda()
    areas = [float(warp(b0, D[None]).sum()) for D in Ds]
    return dict(dice=dice(warped, es), hd95=hd95(warped, es), tracked=float(wT.sum() / ed.sum()), true=float(es.sum() / data["ed"][i].sum()), drift=area_drift(areas), negj=pct_negative_jacobian(Ds[1:]))


def summarize(R, ef):
    m = {k: float(np.nanmean([r[k] for r in R])) for k in R[0]}
    tr, tu = np.array([r["tracked"] for r in R]), np.array([r["true"] for r in R])
    m["captured"] = float((1 - tr).mean() / (1 - tu).mean()); m["corr_true"] = float(np.corrcoef(1 - tr, 1 - tu)[0, 1]); m["corr_EF"] = float(np.corrcoef(1 - tr, ef)[0, 1])
    return m


def main(run, n, steps=100, lam=0.5, lam_inc=0.0, start=0, wall_only=0, lam_fold=0.0):
    cfg = yaml.safe_load(open(f"runs/{run}/config.yaml"))
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); model.load_state_dict(torch.load(f"runs/{run}/model.pt")); model.eval()
    va = load({"data_seed": 0, "data_root": cfg["data_root"]}, "VAL", 300); n = int(n); start = int(start)
    va = {k: v[start:start + n] for k, v in va.items()}
    bands = band_masks(va["ed"], 7); pm = torch.from_numpy(band_masks(va["ed"], 7) if int(wall_only) == 2 else pen_masks(va["ed"], va["es"], 7, wall_only=bool(int(wall_only))))  # wall_only=2: ED-only ring (no ES information, valid at inference)
    Rc, Rr = [], []; t0 = time.time()
    for i in range(n):
        cyc = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()
        with torch.no_grad():
            D0 = chain_fields(predict_fields(model, cyc))
        Rc.append(metrics(D0, va, i, bands))
        D1 = refine(cyc, D0, steps=int(steps), lam=float(lam), inc_mask=pm[i][None, None].cuda(), lam_inc=float(lam_inc), lam_fold=float(lam_fold))
        with torch.no_grad():
            Rr.append(metrics(D1, va, i, bands))
    ef = va["ef"]
    for name, R in (("chain (network only)", Rc), ("refined", Rr)):
        m = summarize(R, ef)
        print(f"{name:22} dice {m['dice']:.3f} hd95 {m['hd95']:.2f} drift {m['drift']:.3f} negJ {m['negj']:.3f}% | ES/ED cavity tracked {m['tracked']:.3f} (true {m['true']:.3f}) captured {m['captured']:.2f} corr(true) {m['corr_true']:.2f} corr(EF) {m['corr_EF']:.2f}")
    print(f"{(time.time()-t0)/n:.1f} s/video, steps/level {steps}, lam {lam}, lam_inc {lam_inc}, lam_fold {lam_fold}, wall_only {wall_only}, videos {start}-{start+n}")


if __name__ == "__main__":
    main(*sys.argv[1:])
