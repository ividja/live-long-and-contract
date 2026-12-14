"""Volume-faithful EF proxy from the tracked cavity: method of discs (Simpson) on the ED cavity warped by the chained v2 tracker fields. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.simpson_extract SOURCE val|test
Long axis = principal axis of the ED cavity mask (fixed); per slice along it, width = tracked cavity mass in the slice, disc area pi (w/2)^2; V_t = sum of discs. Saves per window: vfac (min_t V_t / V_0), afac (min_t area ratio), lfac (long-axis length ratio at the V-minimum frame), wfac (mean slice-width ratio).
Output reports/phase3/simpson/{SOURCE}_{TARGET|adultVAL}.npz"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402


def discs(A, u, c, nb):
    """A (T,H,W) soft masks; slices along unit vector u through centre c; returns (T,) volumes, (T,) lengths."""
    T, H, W = A.shape; ys, xs = torch.meshgrid(torch.arange(H, device=A.device), torch.arange(W, device=A.device), indexing="ij"); s = ((xs - c[0]) * u[0] + (ys - c[1]) * u[1]).round().long() + nb; s = s.clamp(0, 2 * nb - 1).flatten()
    mass = torch.zeros(T, 2 * nb, device=A.device).index_add_(1, s, A.flatten(1)); V = (np.pi * (mass / 2) ** 2).sum(1); L = (mass > .5).float().sum(1); return V, L, mass


def feats(trk, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]
        ys, xs = torch.nonzero(e[0, 0] > .5, as_tuple=True); pts = torch.stack([xs.float(), ys.float()], 1); c = pts.mean(0); ev, evec = torch.linalg.eigh(torch.cov((pts - c).T)); u = evec[:, -1]; nb = int(max(e.shape[-2:]))
        V, L, mass = discs(A, u, c, nb); a = A.flatten(1).sum(1); t = int(torch.argmin(V)); w = (mass[t][mass[0] > .5].mean() / mass[0][mass[0] > .5].mean())
        return [float(V[t] / V[0]), float(a.min() / a[0]), float(L[t] / L[0]), float(w)]


if __name__ == "__main__":
    src = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"; trk = tracker_v2(src); Path("reports/phase3/simpson").mkdir(parents=True, exist_ok=True)
    for tgt in (["adultVAL"] if split == "val" else ([src] if len(sys.argv) < 4 else sys.argv[3:])):
        if tgt == "adultVAL":
            d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
        else:
            cy, em, ef, grp = get(tgt, "test")
        F = np.array([feats(trk, cy[i], em[i]) if em[i].sum() >= 50 else [np.nan] * 4 for i in range(len(em))]); np.savez(f"reports/phase3/simpson/{src}_{tgt}.npz", F=F, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, tgt, flush=True)
