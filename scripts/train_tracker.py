"""Tracker training with label-free fixes for under-contraction. Usage: python scripts/train_tracker.py CONFIG.yaml
Differences from train_baseline: frame pairs (t, t+k) with k sampled from cfg ks (multi-range), optional ED-anchored pairs
(start frame 0), and evaluation of how much of the true cavity shrinkage the composed field recovers."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, pen_masks, predict_fields  # noqa: E402
from src.losses.registration import incompressibility, ncc, smoothness  # noqa: E402
from src.metrics.tracking import area_drift, dice, hd95, pct_negative_jacobian  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


@torch.no_grad()
def evaluate(model, data, band_k):
    model.eval(); bands = band_masks(data["ed"], band_k); R = []
    for i in range(len(data["cycle"])):
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()
        d = predict_fields(model, cyc); D = d[0:1]; Ds = [D]
        for t in range(1, len(d)):
            D = compose(d[t:t + 1], D); Ds.append(D)
        ed = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].cuda(); b0 = torch.from_numpy(bands[i])[None, None].cuda()
        warped = (warp(ed, D)[0, 0] > 0.5).cpu().numpy(); es = data["es"][i]
        areas = [float(b0.sum())] + [float(warp(b0, x).sum()) for x in Ds]
        R.append(dict(dice=dice(warped, es), hd95=hd95(warped, es), drift=area_drift(areas), negj=pct_negative_jacobian(d),
                      tracked=float(warp(ed, D).sum() / ed.sum()), true=float(es.sum() / data["ed"][i].sum())))
    model.train()
    m = {k: float(np.nanmean([r[k] for r in R])) for k in R[0]}
    tr, tu, ef = np.array([r["tracked"] for r in R]), np.array([r["true"] for r in R]), data["ef"]
    m["shrink_captured"] = float((1 - tr).mean() / (1 - tu).mean())  # 1.0 = recovers the true mean cavity shrinkage
    m["corr_tracked_vs_true_shrink"] = float(np.corrcoef(1 - tr, 1 - tu)[0, 1])
    m["corr_tracked_shrink_vs_EF"] = float(np.corrcoef(1 - tr, ef)[0, 1])  # evaluation only
    return m


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path)); torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); dev = "cuda"
    run = Path("runs") / cfg["name"]; run.mkdir(parents=True, exist_ok=True); yaml.safe_dump(cfg, open(run / "config.yaml", "w"))
    tr, va = load(cfg, "TRAIN", cfg["n_train"]), load(cfg, "VAL", cfg["n_val"])
    cyc = torch.from_numpy(tr["cycle"]); pm = torch.from_numpy(band_masks(tr["ed"], cfg["band_k"]) if cfg.get("pen_ed_only", False) else pen_masks(tr["ed"], tr["es"], cfg["band_k"], wall_only=cfg.get("wall_only", False)))  # pen_ed_only: penalty region from the ED outline only (no ES annotation at training time)  # kept on the CPU: only each batch goes to the GPU (the GPU is shared)
    model = RegUNet(in_ch=4 if cfg.get("ctx", False) else 2, base=cfg["base"], depth=cfg["depth"]).to(dev); opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n, T = cyc.shape[:2]; ks = torch.tensor(cfg["ks"], device=dev)
    log = open(run / "metrics.csv", "w", newline=""); w = csv.writer(log)
    w.writerow(["step", "loss", "sim", "smooth", "incomp", "dice", "hd95", "drift", "tracked_ratio", "true_ratio", "shrink_captured", "corr_vs_true", "corr_vs_EF"])
    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        B = cfg["batch"]; v = torch.randint(0, n, (B,))
        k = ks[torch.randint(0, len(ks), (B,), device=dev)].cpu()
        s = (torch.rand(B) * (T - k)).long()  # start so that s + k <= T-1
        if cfg.get("p_anchor", 0) > 0:  # ED-anchored pairs: start at frame 0
            s = torch.where(torch.rand(B) < cfg["p_anchor"], torch.zeros_like(s), s)
        mov = cyc[v, s].float()[:, None].to(dev); fix = cyc[v, s + k].float()[:, None].to(dev)
        if cfg.get("ctx", False):  # temporal context frames (edge-replicated), as in predict_fields
            nxt = cyc[v, torch.clamp(s + k + 1, max=T - 1)].float()[:, None].to(dev); prv = cyc[v, torch.clamp(s - 1, min=0)].float()[:, None].to(dev); d = model(torch.cat([fix, mov, nxt, prv], 1))
        else:
            d = model(torch.cat([fix, mov], 1))
        sim = ncc(warp(mov, d), fix) + (cfg.get('ms_weight', 0.0) * ncc(warp(mov, d), fix, win=cfg.get('ms_win', 15)) if cfg.get('ms_weight', 0.0) > 0 else 0.0); sm = smoothness(d)  # optional second, larger NCC window
        inc = incompressibility(d, pm[v][:, None].to(dev)) if cfg["lambda_inc"] > 0 else torch.zeros((), device=dev)
        loss = sim + cfg["lambda_smooth"] * sm + cfg["lambda_inc"] * inc
        opt.zero_grad(); loss.backward(); opt.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            m = evaluate(model, va, cfg["band_k"])
            w.writerow([step, loss.item(), sim.item(), sm.item(), inc.item(), m["dice"], m["hd95"], m["drift"], m["tracked"], m["true"], m["shrink_captured"], m["corr_tracked_vs_true_shrink"], m["corr_tracked_shrink_vs_EF"]]); log.flush()
            print(f"{step} sim {sim.item():.3f} | dice {m['dice']:.3f} hd95 {m['hd95']:.2f} drift {m['drift']:.3f} | cavity ES/ED tracked {m['tracked']:.3f} true {m['true']:.3f} "
                  f"captured {m['shrink_captured']:.2f} corr(true) {m['corr_tracked_vs_true_shrink']:.2f} corr(EF) {m['corr_tracked_shrink_vs_EF']:.2f} [{time.time()-t0:.0f}s]", flush=True)
    torch.save(model.state_dict(), run / "model.pt"); yaml.safe_dump(m, open(run / "final_val.yaml", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
