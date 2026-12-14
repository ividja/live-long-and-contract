"""Review baseline: BiomedParse v2 (zero-shot, prompt "left ventricle") on EVERY frame of each test window, no tracker; ES = frame of smallest area; score = smallest area / ED area (the same read-out as our segmenter, with a public model). Source-independent.
Step 1 (main venv): TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_bp_allframes export   -> external/allframes_{TGT}.npz
Step 2 (bp venv):   cd external/BiomedParse && PYTHONPATH=. ../bp/bin/python ../../scripts/rev_bp_runner_vol.py ../allframes_{TGT}.npz ../allframes_{TGT}_bpvol.npz  (the frames of a window are the slices of one volume)
Step 3 (main venv): ... -m scripts.rev_bp_allframes score  -> reports/rev_baselines/bpall_{TGT}.npz (ratio, ef, group)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402

EXT = Path("external"); OUT = Path("reports/rev_baselines"); OUT.mkdir(parents=True, exist_ok=True); DS = ("camus", "acdc", "ped_a4c", "ped_psax", "adult")


def u8w(win):
    lo, hi = np.percentile(win, [1, 99]); return (255 * np.clip((win - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


if sys.argv[1] == "export":
    for t in DS:
        if not (EXT / f"allframes_{t}.npz").exists():
            cy, em, ef, grp = get(t, "test"); np.savez(EXT / f"allframes_{t}.npz", frames=np.concatenate([u8w(np.asarray(c, np.float32)) for c in cy]), T=len(cy[0])); print(t, len(cy))
elif sys.argv[1] == "score":
    for t in DS:
        f = EXT / f"allframes_{t}_bpvol.npz"
        if not f.exists():
            print(t, "missing"); continue
        cy, em, ef, grp = get(t, "test"); T = len(cy[0]); A = np.load(f)["areas"].reshape(len(cy), T).astype(float); A[A < 50] = np.nan  # frames without an outline
        ratio = np.where(np.isnan(A[:, 0]), np.nan, np.nanmin(A, 1) / A[:, 0])
        np.savez(OUT / f"bpall_{t}.npz", ratio=ratio, ef=ef, group=np.asarray(grp).astype(str)); print(t, "no ED outline:", float(np.isnan(ratio).mean()))
