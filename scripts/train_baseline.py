"""Baselines A (smoothness only) and B (+ incompressibility) on EchoNet-Dynamic. Usage: python scripts/train_baseline.py CONFIG.yaml"""
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.echonet_cache import build_cache  # noqa: E402
from src.losses.registration import incompressibility, ncc, smoothness  # noqa: E402
from src.metrics.tracking import area_drift, dice, hd95, pct_negative_jacobian  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


def dilate(m, k):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return cv2.dilate(m.astype(np.uint8), ker).astype(bool)


def _load_raw(cfg, split, n):
    ds = cfg.get("dataset", "echonet")
    if ds == "camus":  # CAMUS A4C ED->ES half beats: TRAIN 400 / VAL 50 (official split); TEST only through scripts/camus_test.py
        assert split in ("TRAIN", "VAL"); z = np.load(f"data/cache/camus_{split.lower()}_4ch.npz", allow_pickle=True); return {k: z[k] for k in z.files}
    if ds == "lvh":  # EchoNet-LVH PLAX ED->ES windows built by scripts/lvh_cache.py (TRAIN = train split, VAL = val split; TEST never loaded here)
        assert split in ("TRAIN", "VAL"); z = np.load(f"data/cache/lvh_{split.lower()}.npz", allow_pickle=True); return {k: z[k] for k in z.files}
    if ds == "acdc":  # ACDC mid-ventricular short-axis slices (human masks): TRAIN = 80 patients, VAL = 20 held-out patients (every 5th patient of each group); the 50 TEST patients are never loaded here
        assert split in ("TRAIN", "VAL"); z = np.load("data/cache/acdc_train_sax.npz", allow_pickle=True); pats = np.array([str(p) for p in z["patient"]]); grp = {p: g for p, g in zip(pats, z["group"])}; val = set()
        for g in ("NOR", "MINF", "DCM", "HCM", "RV"):
            val |= set(sorted({p for p in pats if grp[p] == g})[::5])
        sel = np.array([(p in val) == (split == "VAL") for p in pats]); d = {k: z[k][sel] for k in ("cycle", "ed", "es", "edm", "esm", "ef", "group", "zrel")}; d["names"] = pats[sel]; d["patient"] = pats[sel]; return d
    if ds != "echonet":  # ped_a4c / ped_psax
        from src.datasets.ped_cache import build_cache as ped_cache
        p = ped_cache(ds.split("_")[1].upper(), split, n, cfg["data_seed"], f"data/cache/{ds}_{split}_{n}_s{cfg['data_seed']}.npz")
        z = np.load(p)
        return {k: z[k] for k in z.files}
    p = build_cache(cfg["data_root"], split, n, cfg["data_seed"], f"data/cache/echonet_{split}_{n}_s{cfg['data_seed']}.npz")
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    pm = os.environ.get("TPN_PRED_MASKS")  # prefix of predicted-mask files: replaces the human ED/ES outlines of the TRAIN split
    if pm and split == "TRAIN":
        P = np.load(f"{pm}_{n}.npz"); d["ed"], d["es"] = P["ed"], P["es"]
    return d


def load(cfg, split, n):
    """Dataset loader. With TPN_NORMALS_ONLY=1 the TRAIN split keeps only NORMAL hearts (EF >= 50%; ACDC: the NOR group): used for every label-free component, which must never see diseased data.
    EF is used here only to define who is normal. VAL / TEST are never filtered."""
    d = _load_raw(cfg, split, n)
    if split == "TRAIN" and os.environ.get("TPN_NORMALS_ONLY") == "1":
        N = len(d["ef"]); keep = np.asarray(d["ef"]) >= 50
        if "group" in d:
            keep = keep & (np.array([str(g) for g in d["group"]]) == "NOR")
        d = {k: (np.asarray(v)[keep] if hasattr(v, "__len__") and not isinstance(v, str) and len(v) == N else v) for k, v in d.items()}
    if split == "TRAIN" and os.environ.get("TPN_ED_FROM_BP") == "1" and cfg.get("dataset", "echonet") in ("echonet", "ped_a4c", "ped_psax", "camus", "acdc"):  # ED outlines of the training videos from BiomedParse (scripts/bp_train_masks.py) instead of the human ones; videos without an outline are dropped
        import hashlib
        Z = np.load("data/cache/bp_train_masks.npz"); lut = {h: m for h, m in zip(Z["hashes"], Z["masks"])}; N = len(d["ef"]); ed = np.zeros_like(np.asarray(d["ed"])); ok = np.zeros(N, bool)
        for i in range(N):
            m = lut.get(hashlib.md5(np.ascontiguousarray(d["cycle"][i][0]).tobytes()).hexdigest())
            if m is not None and m.sum() >= 50:
                ed[i] = m; ok[i] = True
        d["ed"] = ed; d = {k: (np.asarray(v)[ok] if hasattr(v, "__len__") and not isinstance(v, str) and len(v) == N else v) for k, v in d.items()}
    return d


def pen_masks(ed, es, k, wall_only=False):
    """Region for the incompressibility penalty. Default (original Baseline B): dilated union of the ED and ES cavities, which
    CONTAINS the cavity. wall_only=True: the ring around that union (cavity excluded), a better myocardium proxy."""
    if wall_only:
        return np.stack([dilate(a | b, k) & ~(a | b) for a, b in zip(ed, es)]).astype(np.float32)
    return np.stack([dilate(a | b, k) for a, b in zip(ed, es)]).astype(np.float32)


def band_masks(ed, k):
    return np.stack([dilate(a, k) & ~a for a in ed]).astype(np.float32)


def predict_fields(model, cyc):
    """cyc (T,H,W) -> d (T-1,2,H,W); d_t maps frame t+1 positions back to frame t (moving = x_t, fixed = x_{t+1})."""
    x = cyc[:, None]
    if model.enc[0][0].in_channels == 4:  # temporal context: [fixed, moving, frame after fixed, frame before moving] (edge-replicated)
        T = len(x); nxt = x[torch.clamp(torch.arange(1, T) + 1, max=T - 1)]; prv = x[torch.clamp(torch.arange(0, T - 1) - 1, min=0)]; return model(torch.cat([x[1:], x[:-1], nxt, prv], 1))
    return model(torch.cat([x[1:], x[:-1]], 1))  # channels: fixed, moving


@torch.no_grad()
def evaluate(model, data, dev, band_k, fields_fn=None):
    model.eval(); rows = []
    bands = band_masks(data["ed"], band_k)
    for i in range(len(data["cycle"])):
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).to(dev)
        d = predict_fields(model, cyc) if fields_fn is None else fields_fn(cyc)
        D = d[0:1]; Ds = [D]
        for t in range(1, len(d)):
            D = compose(d[t:t + 1], D); Ds.append(D)
        DT = Ds[-1]
        ed = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].to(dev)
        warped = (warp(ed, DT)[0, 0] > 0.5).cpu().numpy(); es = data["es"][i]
        b0 = torch.from_numpy(bands[i])[None, None].to(dev)
        areas = [float(b0.sum())] + [float(warp(b0, Dt).sum()) for Dt in Ds]
        rows.append(dict(dice=dice(warped, es), hd95=hd95(warped, es), dice_identity=dice(data["ed"][i], es),
                         hd95_identity=hd95(data["ed"][i], es), neg_jac_step=pct_negative_jacobian(d),
                         neg_jac_total=pct_negative_jacobian(DT), area_drift=area_drift(areas)))
    model.train()
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    dev = "cuda"
    run = Path("runs") / cfg["name"]; run.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"))
    tr, va = load(cfg, "TRAIN", cfg["n_train"]), load(cfg, "VAL", cfg["n_val"])
    cyc = torch.from_numpy(tr["cycle"]).to(dev)  # float16 on GPU
    pm = torch.from_numpy(pen_masks(tr["ed"], tr["es"], cfg["band_k"])).to(dev)
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n, T = cyc.shape[:2]
    log = open(run / "metrics.csv", "w", newline=""); w = csv.writer(log)
    w.writerow(["step", "loss", "sim", "smooth", "incomp", "val_dice", "val_hd95", "val_neg_jac_step", "val_area_drift"])
    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        v = torch.randint(0, n, (cfg["batch"],), device=dev); t = torch.randint(0, T - 1, (cfg["batch"],), device=dev)
        mov = cyc[v, t].float()[:, None]; fix = cyc[v, t + 1].float()[:, None]
        d = model(torch.cat([fix, mov], 1))
        sim = ncc(warp(mov, d), fix); sm = smoothness(d)
        inc = incompressibility(d, pm[v][:, None]) if cfg["lambda_inc"] > 0 else torch.zeros((), device=dev)
        loss = sim + cfg["lambda_smooth"] * sm + cfg["lambda_inc"] * inc
        opt.zero_grad(); loss.backward(); opt.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            m = evaluate(model, va, dev, cfg["band_k"])
            w.writerow([step, loss.item(), sim.item(), sm.item(), inc.item(), m["dice"], m["hd95"], m["neg_jac_step"], m["area_drift"]]); log.flush()
            print(f"{step} loss {loss.item():.4f} sim {sim.item():.3f} sm {sm.item():.4f} inc {inc.item():.4f} | val dice {m['dice']:.3f} "
                  f"(identity {m['dice_identity']:.3f}) hd95 {m['hd95']:.2f} negJ {m['neg_jac_step']:.2f}% drift {m['area_drift']:.3f} [{time.time()-t0:.0f}s]", flush=True)
    torch.save(model.state_dict(), run / "model.pt")
    yaml.safe_dump(m, open(run / "final_val.yaml", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
