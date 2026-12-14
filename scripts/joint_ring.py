"""Joint training of the Noether heads and the Penrose ring circuit (see reports/improve2/PREREG_JOINT.md). Usage: python -m scripts.joint_ring MODE SEED [STEPS] [LAM]
MODE joint: loss = Noether terms + LAM * MSE(q, circuit(q)) with gradients into the heads; MODE seq: frozen heads runs/ln_shared_s{SEED} + circuit trained on detached q.
Data: pediatric PSAX TRAIN (3,100), frozen tracker psaxR_B_s0 (chain fields). No labels of any kind. Saves runs/jr_{MODE}_s{SEED}/{heads.pt,circuit.pt}."""
import sys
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
from src.models.ring_circuit import RingCircuit  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def main(mode, seed, steps=3000, lam=1.0):
    seed, steps, lam = int(seed), int(steps), float(lam); torch.manual_seed(seed); np.random.seed(seed); dev = "cuda"
    cfg = yaml.safe_load(open("runs/psaxR_B_s0/config.yaml")); tr = load({"dataset": "ped_psax", "data_seed": 0, "data_root": cfg["data_root"]}, "TRAIN", 3100)
    tracker = RegUNet(base=16, depth=3).to(dev); tracker.load_state_dict(torch.load("runs/psaxR_B_s0/model.pt")); tracker.eval(); bands = band_masks(tr["ed"], 7)
    seg = torch.from_numpy(np.stack([ring_segments(tr["ed"][i], bands[i])[0] for i in range(len(bands))]).astype(np.float16)); cyc = torch.from_numpy(tr["cycle"])  # both stay on the CPU (shared GPU): only each batch goes to the GPU
    heads = LocalHeads("shared", 6, 4).to(dev); circuit = RingCircuit().to(dev)
    if mode == "seq":
        heads.load_state_dict(torch.load(f"runs/ln_shared_s{seed}/model.pt")); heads.eval(); params = list(circuit.parameters())
    else:
        params = list(heads.parameters()) + list(circuit.parameters())
    opt = torch.optim.Adam(params, lr=3e-4); N, B = len(cyc), 8
    for step in range(1, steps + 1):
        v = torch.randint(0, N, (B,)); X = []
        with torch.no_grad():
            for b in v.tolist():
                x = cyc[b].float().to(dev); X.append((x[None] * sector_footprints(seg[b].float().to(dev), chain_fields(predict_fields(tracker, x))))[None])
        X = torch.cat(X)
        if mode == "seq":
            with torch.no_grad():
                q = heads(X)
            loss = rec = ((q - circuit(q)) ** 2).mean()
        else:
            q = heads(X); qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = torch.randint(0, 6, (1,)).item()
            fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=dev)
            hinge, inv = sensitivity_losses(heads.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=dev), 0.25)
            rec = ((q - circuit(q)) ** 2).mean(); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv + lam * rec
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(f"{mode} s{seed} {step} loss {loss.item():.3f} rec {rec.item():.4f}", flush=True)
    run = Path("runs") / f"jr_{mode}_s{seed}"; run.mkdir(parents=True, exist_ok=True); torch.save(heads.state_dict(), run / "heads.pt"); torch.save(circuit.state_dict(), run / "circuit.pt")


if __name__ == "__main__":
    main(*sys.argv[1:5])
