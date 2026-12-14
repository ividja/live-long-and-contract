"""Cached EchoNet-Pediatric cycles, always oriented ED first (reversed in time when the first labelled frame is ES).
The TEST split is refused so no pilot can touch it by accident."""
import os
from pathlib import Path

import numpy as np

from . import echonet_pediatric as ped

ROOT = "data/EchoNetPediatric/echonetpediatric/pediatric_echo_avi/pediatric_echo_avi"


def build_cache(view, split, n, seed, out, root=ROOT, n_frames=25):
    # the TEST split is only opened by an explicit, deliberate environment switch (set once for the pre-registered one-shot run)
    assert split in ("TRAIN", "VAL") or (split == "TEST" and os.environ.get("TPN_ALLOW_TEST") == "1"), "TEST split must not be used before the final report"
    out = Path(out)
    if out.exists():
        return out
    fl, tr = ped.load_index(root, view)
    fl = ped.split_files(fl, split)
    files = fl.iloc[np.random.default_rng(seed).permutation(len(fl))].head(n)
    cyc, m0, m1, ef, names, pat = [], [], [], [], [], []
    for _, r in files.iterrows():
        d = ped.load_video(root, view, r.FileName, tr, n_frames)
        c, a, b = d["cycle"], d["mask_first"], d["mask_last"]
        if not d["first_is_ed"]:
            c, a, b = c[::-1], b, a
        cyc.append(np.ascontiguousarray(c).astype(np.float16)); m0.append(a); m1.append(b)
        ef.append(float(r.EF)); names.append(r.FileName); pat.append(r.patient)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cycle=np.stack(cyc), ed=np.stack(m0), es=np.stack(m1), ef=np.array(ef), names=np.array(names), patient=np.array(pat))
    return out
