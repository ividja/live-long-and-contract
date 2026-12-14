"""Phase 1: registration net + learned conservation head (Noether). Usage: python scripts/train_phase1.py CONFIG.yaml
Loss = NCC + lambda_s*smooth + lambda_c*[ratio(g(real)) + ratio(g(warped), ref=g(real))]; no hand-coded incompressibility."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import evaluate, load, pen_masks, predict_fields  # noqa: E402
from src.losses.conservation import conservation_ratio, decorrelation, sensitivity_losses, variance_floor, variance_target  # noqa: E402
from src.losses.registration import ncc, smoothness  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def tailor_fn(model, head, den, cfg):
    """Variant 1b: per video, start from the predicted fields and take a few gradient steps on a free delta so warped
    frames conserve g (normalised by the between-patient variance `den`) while staying faithful and smooth."""
    def fn(cyc):
        with torch.no_grad():
            d = predict_fields(model, cyc)
            x = cyc[:, None]; mov, fix = x[:-1], x[1:]; g_mov = head(mov)
        delta = torch.zeros_like(d, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=cfg["tailor_lr"])
        with torch.enable_grad():
            for _ in range(cfg["tailor_steps"]):
                dd = d + delta; w = warp(mov, dd)
                cons = (((head(w) - g_mov) ** 2).mean(0) / den).mean()
                loss = ncc(w, fix) + cfg["lambda_smooth"] * smoothness(dd) + cfg["tailor_lambda"] * cons
                opt.zero_grad(); loss.backward(); opt.step()
        return (d + delta).detach()
    return fn


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); dev = "cuda"
    run = Path("runs") / cfg["name"]; run.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"))
    tr, va = load(cfg, "TRAIN", cfg["n_train"]), load(cfg, "VAL", cfg["n_val"])
    cyc = torch.from_numpy(tr["cycle"]).to(dev)
    wall = torch.from_numpy(pen_masks(tr["ed"], tr["es"], cfg["band_k"])).to(dev) if cfg.get("g_masked", False) else None
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).to(dev); head = ConsHead(k=cfg["k"]).to(dev)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=cfg["lr"])
    n, T = cyc.shape[:2]; W = cfg["window"]
    log = open(run / "metrics.csv", "w", newline=""); w = csv.writer(log)
    w.writerow(["step", "loss", "sim", "smooth", "cons_real", "cons_pred", "g_between_std", "sens_hinge", "sens_inv", "val_dice", "val_hd95", "val_area_drift"])
    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        v = torch.randint(0, n, (cfg["batch"],), device=dev); s0 = torch.randint(0, T - W, (cfg["batch"],), device=dev)
        idx = s0[:, None] + torch.arange(W + 1, device=dev)[None]
        xs = cyc[v[:, None], idx].float()  # (B,W+1,H,W)
        B = xs.shape[0]; mov = xs[:, :-1].reshape(-1, 1, *xs.shape[2:]); fix = xs[:, 1:].reshape(-1, 1, *xs.shape[2:])
        d = model(torch.cat([fix, mov], 1)); warped = warp(mov, d)
        sim = ncc(warped, fix); sm = smoothness(d)
        wm = wall[v][:, None] if wall is not None else None  # (B,1,H,W) wall-proxy mask, g sees only the wall region
        xg = xs if wm is None else xs * wm
        wg = warped if wm is None else warped * wm.repeat_interleave(W, 0)
        g_real = head(xg.reshape(-1, 1, *xs.shape[2:])).reshape(B, W + 1, -1)
        g_pred = head(wg).reshape(B, W, -1)
        fd = cfg.get("fixed_den", None)
        c_real = conservation_ratio(g_real, fixed_den=fd); c_pred = conservation_ratio(g_pred, g_ref=g_real[:, :-1], g_den=g_real[:, :-1], fixed_den=fd)
        loss = sim + cfg["lambda_smooth"] * sm + cfg["lambda_c"] * (c_real + c_pred)
        if cfg.get("vicreg", False):
            loss = loss + cfg["lambda_v"] * (variance_target(g_real) if cfg.get("two_sided", False) else variance_floor(g_real))
        if cfg.get("lambda_cov", 0) > 0:
            loss = loss + cfg["lambda_cov"] * decorrelation(g_real)
        hinge = inv = torch.zeros((), device=dev)
        if cfg.get("sens", False):  # deviation from plan (approved): g must react to area change but not to area-preserving swirl
            fr = xg.reshape(-1, 1, *xs.shape[2:]); fr = fr[torch.randint(0, fr.shape[0], (cfg["sens_n"],), device=dev)]
            den = (g_real.mean(1).var(0, unbiased=False) + 1e-3).detach() if fd is None else torch.full((g_real.shape[-1],), float(fd), device=dev)
            hinge, inv = sensitivity_losses(head, fr, warp, den, cfg["sens_margin"])
            loss = loss + cfg["lambda_sens"] * hinge + cfg["lambda_inv"] * inv
        opt.zero_grad(); loss.backward(); opt.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            m = evaluate(model, va, dev, cfg["band_k"])
            bs = g_real.mean(1).std(0).mean().item()
            w.writerow([step, loss.item(), sim.item(), sm.item(), c_real.item(), c_pred.item(), bs, m["dice"], m["hd95"], m["area_drift"]]); log.flush()
            print(f"{step} loss {loss.item():.4f} sim {sim.item():.3f} cons {c_real.item():.3f}/{c_pred.item():.3f} g_btw_std {bs:.3f} sens {hinge.item():.3f}/{inv.item():.3f} | "
                  f"val dice {m['dice']:.3f} hd95 {m['hd95']:.2f} negJ {m['neg_jac_step']:.2f}% drift {m['area_drift']:.3f} [{time.time()-t0:.0f}s]", flush=True)
    torch.save({"model": model.state_dict(), "head": head.state_dict()}, run / "model.pt")
    yaml.safe_dump(m, open(run / "final_val.yaml", "w"))
    # between-patient variance of the cycle-mean quantities on train, used to normalise tailoring
    model.eval(); head.eval()
    with torch.no_grad():
        gm = torch.stack([head(cyc[i:i + 1, ::2].float().reshape(-1, 1, *cyc.shape[2:])).mean(0) for i in range(0, min(n, 1500))])
    den = gm.var(0) + 1e-3
    mt = evaluate(model, va, dev, cfg["band_k"], fields_fn=tailor_fn(model, head, den, cfg))
    yaml.safe_dump(mt, open(run / "final_val_tailored.yaml", "w"))
    print("tailored (1b):", {k: round(v, 3) for k, v in mt.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
