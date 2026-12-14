"""Builds a small cached subset of EchoNet-Dynamic cycles (float16) so pilots do not re-decode video."""
from pathlib import Path

import numpy as np

from . import echonet


def build_cache(root, split, n, seed, out, n_frames=25):
    out = Path(out)
    if out.exists():
        return out
    fl, tr = echonet.load_index(root)
    has = set(tr.FileName.unique())
    fl = fl[(fl.Split == split) & fl.FileName.map(lambda f: f + ".avi" in has)]
    rng = np.random.default_rng(seed)
    files = list(fl.FileName.iloc[rng.permutation(len(fl))])
    cyc, m0, m1, ef, names = [], [], [], [], []
    for f in files:
        if len(names) == n:
            break
        d = echonet.load_video(root, f, tr, n_frames)
        if not d["first_is_ed"]:
            continue  # keep ED -> ES ordering only
        cyc.append(d["cycle"].astype(np.float16)); m0.append(d["mask_first"]); m1.append(d["mask_last"])
        ef.append(float(fl.EF[fl.FileName == f].iloc[0])); names.append(f)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cycle=np.stack(cyc), ed=np.stack(m0), es=np.stack(m1), ef=np.array(ef), names=np.array(names))
    return out
