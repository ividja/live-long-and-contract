"""Pre-specified reliability gate for the ED-trained segmenter: mean Dice between the segmenter's predicted ED cavity and the GIVEN human ED outline on the TARGET's TRAIN windows (first 300; no ES / EF labels, no test data). The segmenter is used in the fused score of a cell iff this Dice >= 0.85 (fixed a priori).
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.seg_gate own|all. Output reports/phase3/segED/gate_{mode}.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "own"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; TAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}; rows = []
for src in (DS if mode == "own" else ["all"]):
    ck = torch.load(f"runs/segED_{TAG[src] if mode == 'own' else 'all_v2'}/model.pt"); net = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
    for tgt in DS:
        cy, em, _, _ = get(tgt, "train"); n = min(300, len(cy)); x = torch.from_numpy(np.asarray(cy[:n, 0], np.float32))[:, None]; D = []
        with torch.no_grad():
            for i in range(0, n, 64):
                pe = (torch.sigmoid(net(x[i:i + 64].cuda()))[:, 0] > 0.5).cpu().numpy(); h = np.asarray(em[:n][i:i + 64]).astype(bool); D.append(2 * (pe & h).sum((1, 2)) / (pe.sum((1, 2)) + h.sum((1, 2)) + 1e-6))
        rows.append(dict(source=src, target=tgt, train_ED_dice=round(float(np.mean(np.concatenate(D))), 3))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"reports/phase3/segED/gate_{mode}.csv", index=False)
