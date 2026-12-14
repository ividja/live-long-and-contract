"""Local Noether heads on ADULT A4C (T3). Usage: python scripts/train_local_adult.py KIND FOOT SEED [STEPS]
KIND shared|independent; FOOT wall | cavity: the tracked region each head reads is the wall segment (A4C slab x side) or the matching
cavity wedge (same partition applied to the ED cavity). Frozen tracker trk6_s0 (chain fields). Loss = g5 recipe per segment; no labels."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import a4c_segments  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def region_masks(ed, band, foot):
    return a4c_segments(ed, band if foot == "wall" else ed.astype(np.float32))[0]


def main(kind, foot, seed, steps=3000):
    seed, steps = int(seed), int(steps); torch.manual_seed(seed); np.random.seed(seed); dev = "cuda"
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500)
    tracker = RegUNet(base=16, depth=3).to(dev); tracker.load_state_dict(torch.load(f"runs/{os.environ.get('TPN_TRACKER', 'trk6_s0')}/model.pt")); tracker.eval()
    bands = band_masks(tr["ed"], 7)
    seg = torch.from_numpy(np.stack([region_masks(tr["ed"][i], bands[i], foot) for i in range(len(bands))]).astype(np.float16)).to(dev)
    cyc = torch.from_numpy(tr["cycle"]).to(dev); heads = LocalHeads(kind, 6, 4).to(dev); opt = torch.optim.Adam(heads.parameters(), lr=3e-4)
    run = Path("runs") / f"lna_{kind}_{foot}{os.environ.get('TPN_SUFFIX', '')}_s{seed}"; run.mkdir(parents=True, exist_ok=True); N, B = len(cyc), 8
    for step in range(1, steps + 1):
        v = torch.randint(0, N, (B,), device=dev).tolist(); X = []
        with torch.no_grad():
            for b in v:
                x = cyc[b].float(); Ds = chain_fields(predict_fields(tracker, x)); X.append((x[None] * sector_footprints(seg[b].float(), Ds))[None])
        X = torch.cat(X); q = heads(X); qs = q.reshape(B * 6, q.shape[2], -1)
        cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); pin = variance_target(qs); dec = decorrelation(qs)
        s_idx = torch.randint(0, 6, (1,)).item(); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=dev)
        hinge, inv = sensitivity_losses(heads.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=dev), 0.25)
        loss = 10.0 * cons + pin + dec + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"{kind} {foot} s{seed} {step} loss {loss.item():.3f} cons {cons.item():.4f}", flush=True)
    torch.save(heads.state_dict(), run / "model.pt")


if __name__ == "__main__":
    main(*sys.argv[1:5])
