"""Two-sided read-outs of the v2 tracker (no new training): Jacobian / penalty statistics of the chained ED-anchored field at the tracked ES frame. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.jac_extract SOURCE val|test
Backward warp out(p)=img(p+D(p)): local det(I+grad D) = ED area per ES area (>1 contraction). Features per window (inside the warped ED cavity at the frame of minimal tracked cavity area): mean/p90/max log J, fraction J<0.3, fraction J<=0 (folds), mean |J-1| in the ED tissue band (incompressibility residual), mean |D|, smoothness |grad D|, area-min frame, tracked fractional area change.
Output reports/phase3/jac/{SOURCE}_{TARGET|adultVAL}.npz"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import FAMILY, ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

NAMES = ["mlogJ", "p90logJ", "maxlogJ", "f_J03", "f_fold", "band_dev", "mag", "smooth", "t_min", "fac"]


def feats(trk, cyc, m, k=1.0):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); band = torch.from_numpy(band_masks(m[None], 7)[0].astype(np.float32)).cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)) * k; T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; area = A.flatten(1).sum(1) / e.sum(); t = int(torch.argmin(area)); d = D[t]
        dx = torch.gradient(d[0], dim=(0, 1)); dy = torch.gradient(d[1], dim=(0, 1))
        J = (1 + dx[1]) * (1 + dy[0]) - dx[0] * dy[1]; cav = A[t] > .5; tis = band > .5
        lj = torch.log(J.clamp(min=1e-3))[cav] if cav.sum() > 10 else torch.zeros(1, device=J.device)
        mag = torch.sqrt(d[0] ** 2 + d[1] ** 2)[tis | cav].mean(); sm = torch.sqrt(dx[0] ** 2 + dx[1] ** 2 + dy[0] ** 2 + dy[1] ** 2)[tis | cav].mean()
        out = [lj.mean(), torch.quantile(lj, .9), lj.max(), (J[cav] < .3).float().mean() if cav.sum() > 10 else torch.zeros((), device=J.device), (J[cav] <= 0).float().mean() if cav.sum() > 10 else torch.zeros((), device=J.device), (J[tis] - 1).abs().mean() if tis.sum() else torch.zeros((), device=J.device), mag, sm, torch.tensor(float(t), device=J.device), area[t]]
    return [float(v) for v in out]


if __name__ == "__main__":
    src = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"; trk = tracker_v2(src); Path("reports/phase3/jac").mkdir(parents=True, exist_ok=True)
    for tgt in (["adultVAL"] if split == "val" else ([src] if len(sys.argv) < 4 else sys.argv[3:])):
        if tgt == "adultVAL":
            d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
        else:
            cy, em, ef, grp = get(tgt, "test")
        n = len(em); Fm = np.full((n, len(NAMES)), np.nan, np.float32)
        for i in range(n):
            if em[i].sum() >= 50:
                Fm[i] = feats(trk, cy[i], em[i])
        np.savez(f"reports/phase3/jac/{src}_{tgt}.npz", F=Fm, names=NAMES, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, tgt, n, flush=True)
