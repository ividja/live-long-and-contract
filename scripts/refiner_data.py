"""Training data for the amortised refiner: per NORMAL adult TRAIN window (no labels used): frames, the chained tracker fields D0, and the 100-step per-video refinement Dref (the expensive teacher). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.refiner_data [N=800]
Output data/cache/refiner_train.npz (x, D0, Dref float16)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import refined, tracker_of  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 800; cyc, em, ef, _ = get("adult", "train"); assert (ef >= 50).all(); idx = np.sort(np.random.default_rng(1).permutation(len(em))[:1000])[:N]; trk = tracker_of("adult"); X, D0, DR = [], [], []
for n, i in enumerate(idx):
    if em[i].sum() < 50:
        continue
    x, D, band = refined(trk, cyc[i], em[i])
    with torch.no_grad():
        d0 = chain_fields(predict_fields(trk, x))
    X.append(cyc[i].astype(np.float16)); D0.append(d0.cpu().numpy().astype(np.float16)); DR.append(D.cpu().numpy().astype(np.float16))
    if n % 100 == 0:
        print(n, N, flush=True)
np.savez("data/cache/refiner_train.npz", x=np.stack(X), D0=np.stack(D0), Dref=np.stack(DR)); print("saved", len(X))
