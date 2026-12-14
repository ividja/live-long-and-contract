"""Ring-divergence flag on echo (no myocardium annotation): per window fac (tracked ED cavity area ratio at the last frame, chained v2 tracker) and ring statistics (scripts.ring_extract.feats, widths 4/7/10). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.ring_echo SOURCE train|val|test
train = 600 NORMAL training windows (density reference); val = adult VAL (dev); test = own-source TEST cell. Output reports/phase3/ring/{SOURCE}_{split}.npz (F, names, fac, ef, group)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.ring_extract import NAMES, feats  # noqa: E402
from scripts.train_baseline import load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402


def fac_of(trk, cyc, m):
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, torch.from_numpy(cyc.astype(np.float32)).cuda())); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); return float(warp(e, D[-1:]).sum() / e.sum())


if __name__ == "__main__":
    src, split = sys.argv[1], sys.argv[2]; trk = tracker_v2(src); Path("reports/phase3/ring").mkdir(parents=True, exist_ok=True)
    if split == "train":
        cy, em, ef, grp = get(src, "train"); assert (ef >= 50).all(); sub = np.array([i for i in np.random.default_rng(1).permutation(len(em))[:600] if em[i].sum() >= 50]); cy, em, ef, grp = cy[sub], em[sub], ef[sub], grp[sub]
    elif split == "val":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
    else:
        cy, em, ef, grp = get(src, "test")
    ok = [i for i in range(len(em)) if em[i].sum() >= 50]; F = np.full((len(em), len(NAMES)), np.nan); fac = np.full(len(em), np.nan)
    for i in ok:
        F[i] = feats(trk, cy[i], em[i]); fac[i] = fac_of(trk, cy[i], em[i])
    np.savez(f"reports/phase3/ring/{src}_{split}.npz", F=F, names=NAMES, fac=fac, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, split, flush=True)
