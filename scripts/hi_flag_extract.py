"""Field-feature sets for the high-EF flag: real windows (TRAIN normals subset, VAL, own-source TEST) and synthetic over-contraction (chained fields x k, k in 1.3/1.6/2.0, on TRAIN normals). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.hi_flag_extract SOURCE
Output reports/phase3/hiflag/{SOURCE}_{train|val|test}.npz with F (n, 10) [k=1] and, for train, FK (n_k, n, 10)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.jac_extract import NAMES, feats  # noqa: E402
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402

KS = [1.3, 1.6, 2.0]
if __name__ == "__main__":
    src = sys.argv[1]; trk = tracker_v2(src); Path("reports/phase3/hiflag").mkdir(parents=True, exist_ok=True)
    cy, em, ef, _ = get(src, "train"); assert (ef >= 50).all(); sub = np.random.default_rng(1).permutation(len(em))[:600]; sub = np.array([i for i in sub if em[i].sum() >= 50])
    F = np.array([feats(trk, cy[i], em[i]) for i in sub]); FK = np.stack([np.array([feats(trk, cy[i], em[i], k) for i in sub]) for k in KS]); np.savez(f"reports/phase3/hiflag/{src}_train.npz", F=F, FK=FK, ef=ef[sub], ks=KS); print("train", src, len(sub), flush=True)
    if src == "adult":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float)
        F = np.array([feats(trk, cy[i], em[i]) if em[i].sum() >= 50 else [np.nan] * 10 for i in range(len(em))]); np.savez(f"reports/phase3/hiflag/{src}_val.npz", F=F, ef=ef); print("val", flush=True)
