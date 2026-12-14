"""Step A of the label-free teacher: motion-gated ED/ES outlines for the cached training cycles (tracker runs/trk7_ss, no human outline used).
Usage: python -m scripts.make_gated_train N     -> data/cache/gated_train_N.npz (ed, es: (N,H,W) bool)"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.motion_gate_outline import gated_outline  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1]); model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trk7_ss/model.pt")); model.eval()
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500); ed, es = [], []
    for i in range(n):
        c, e, s = gated_outline(model, tr["cycle"][i]); ed.append(e); es.append(s)
        if i % 250 == 0:
            print(i, n, flush=True)
    np.savez(f"data/cache/gated_train_{n}.npz", ed=np.stack(ed), es=np.stack(es)); print("saved", n)
