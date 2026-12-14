"""Step C: student segmentation network trained on the label-free teacher outlines (motion gate + SAM) of the cached training cycles: ED frame with the ED outline and
ES frame with the ES outline (videos whose teacher outline is implausibly small or large are skipped). Usage: python -m scripts.train_seg_teacher NAME N [STEPS]"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load  # noqa: E402
from scripts.train_seg_selfsup import fit  # noqa: E402

if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500); t = np.load(f"data/cache/sam_train_{n}.npz"); F_, M_ = [], []
    ted, tes = t["ed"], t["es"]  # load each array ONCE: indexing an NpzFile inside the loop re-reads the whole array every time, and a kept view would pin it in memory
    for i in range(n):
        for fr, m in ((tr["cycle"][i][0], ted[i]), (tr["cycle"][i][-1], tes[i])):
            if 300 < m.sum() < 5000:
                F_.append(fr.astype(np.float16)); M_.append(m.copy())
    print("student training frames", len(F_), flush=True)
    fit(torch.from_numpy(np.stack(F_)).cuda(), torch.from_numpy(np.stack(M_)).cuda(), name, steps, "cuda")
