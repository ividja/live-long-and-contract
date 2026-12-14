"""DENSE variant of train_local_noether.py: N fine angular sectors instead of 6 (dev experiment for pixel-level scoring; wedges are formed afterwards). Usage: python scripts/train_dense_noether.py N SEED [STEPS]; output runs/dense{N}_s{SEED}
Original docstring: Local (per-sector) Noether heads on pediatric PSAX.
KIND: shared | independent. Frozen tracker psaxR_B_s0 (chain fields, no refinement, for speed) carries each of 6 ring sectors through the
beat; the head sees frame x tracked footprint and outputs K=4 quantities per sector and frame. Loss = g5 recipe (conservation weight 10,
fixed denominator 1, two-sided scale pin, decorrelation, area-sensitivity hinge and swirl invariance). No EF or disease labels."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import ring_segments  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def main(n_sec, seed, steps=3000):
    kind = "shared"; n_sec, seed, steps = int(n_sec), int(seed), int(steps); torch.manual_seed(seed); np.random.seed(seed); dev = "cuda"
    cfg = yaml.safe_load(open("runs/psaxR_B_s0/config.yaml"))
    tr = load({"dataset": "ped_psax", "data_seed": 0, "data_root": cfg["data_root"]}, "TRAIN", 3100)
    tracker = RegUNet(base=16, depth=3).to(dev); tracker.load_state_dict(torch.load("runs/psaxR_B_s0/model.pt")); tracker.eval()
    bands = band_masks(tr["ed"], 7)
    seg = torch.from_numpy(np.stack([ring_segments(tr["ed"][i], bands[i], n=n_sec)[0] for i in range(len(bands))]).astype(np.float16))  # (N,n_sec,H,W), kept on the CPU (a shared GPU)
    cyc = torch.from_numpy(tr["cycle"])  # CPU; batches move to the GPU
    heads = LocalHeads(kind, n_sec, 4).to(dev); opt = torch.optim.Adam(heads.parameters(), lr=3e-4)
    run = Path("runs") / f"dense{n_sec}_s{seed}"; run.mkdir(parents=True, exist_ok=True)
    log = open(run / "metrics.csv", "w", newline=""); w = csv.writer(log); w.writerow(["step", "loss", "cons", "scale_pin", "decorr", "sens_hinge", "sens_inv", "between_std"])
    N, B, t0 = len(cyc), max(1, 48 // n_sec), time.time()  # same number of sectors per step as the 6-sector runs (8 videos x 6)
    for step in range(1, steps + 1):
        v = torch.randint(0, N, (B,), device=dev); X = []
        with torch.no_grad():
            for b in v.tolist():
                x = cyc[b].to(dev).float(); Ds = chain_fields(predict_fields(tracker, x))
                X.append((x[None] * sector_footprints(seg[b].to(dev).float(), Ds))[None])  # (1,S,T,H,W)
        X = torch.cat(X)  # (B,S,T,H,W)
        q = heads(X)  # (B,S,T,K)
        qs = q.reshape(B * n_sec, q.shape[2], -1)  # sectors of one patient treated as separate sequences
        cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean()  # fixed denominator 1; scale pinned below
        pin = variance_target(qs); dec = decorrelation(qs)
        hinge = inv = torch.zeros((), device=dev)
        fr = X.reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=dev)
        s_idx = torch.randint(0, n_sec, (1,)).item()  # one sector per step for the sensitivity terms (heads differ per sector when independent)
        fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=dev)
        hinge, inv = sensitivity_losses(heads.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=dev), 0.25)
        loss = 10.0 * cons + pin + 1.0 * dec + hinge + inv
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == steps:
            bs = qs.mean(1).std(0).mean().item(); w.writerow([step, loss.item(), cons.item(), pin.item(), dec.item(), hinge.item(), inv.item(), bs]); log.flush()
            print(f"{step} loss {loss.item():.3f} cons {cons.item():.4f} pin {pin.item():.3f} dec {dec.item():.3f} sens {hinge.item():.3f}/{inv.item():.3f} between_std {bs:.2f} [{time.time()-t0:.0f}s]", flush=True)
    torch.save(heads.state_dict(), run / "model.pt")


if __name__ == "__main__":
    main(*sys.argv[1:])
