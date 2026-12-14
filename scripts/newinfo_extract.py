"""New-information read-outs for the high-EF problem (no training): absolute cavity size and shape at ED, area-curve shape (ejection / filling rates, plateau, timing), image statistics of the wall band. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.newinfo_extract SOURCE val|test [targets]
Output reports/phase3/newinfo/{SOURCE}_{TARGET|adultVAL}.npz (F, names, ef, group)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

NAMES = ["ed_area", "ed_ecc", "es_area_abs", "es_len", "peak_eject", "peak_fill", "plateau", "t_min", "recovery", "asym", "band_mean", "band_std", "band_cav_contrast", "band_dmean"]


def feats(trk, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); band = torch.from_numpy(band_masks(m[None], 7)[0].astype(np.float32)).cuda() > .5
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; a = A.flatten(1).sum(1); a0 = float(a[0]); r = (a / a[0]).cpu().numpy(); t = int(np.argmin(r))
        ys, xs = torch.nonzero(e[0, 0] > .5, as_tuple=True); pts = torch.stack([xs.float(), ys.float()], 1); ev = torch.linalg.eigvalsh(torch.cov((pts - pts.mean(0)).T)); ecc = float(torch.sqrt(ev[0].clamp(min=1e-6) / ev[1]))
        dr = np.diff(r); pe = float(-dr.min()); pf = float(dr.max()); plat = float((r < r.min() + .05).mean()); rec = float(r[-1] - r.min()); asym = float((t + .5) / T)
        ed = x[0] if x.dim() == 3 else x[0, 0]; ed = ed.reshape(-1, *ed.shape[-2:])[0]; bm = ed[band]; cm = ed[e[0, 0] > .5]; es = x[t].reshape(-1, *x.shape[-2:])[0]; bd = float(es[band].mean() - bm.mean())
        return [a0, ecc, float(a[t]), float(np.sqrt(a[t].item())), pe, pf, plat, asym, rec, asym, float(bm.mean()), float(bm.std()), float(bm.mean() - cm.mean()), bd]


if __name__ == "__main__":
    src = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"; trk = tracker_v2(src); Path("reports/phase3/newinfo").mkdir(parents=True, exist_ok=True)
    for tgt in (["adultVAL"] if split == "val" else ([src] if len(sys.argv) < 4 else sys.argv[3:])):
        if tgt == "adultVAL":
            d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); grp = np.arange(len(ef)).astype(str)
        else:
            cy, em, ef, grp = get(tgt, "test")
        F = np.array([feats(trk, cy[i], em[i]) if em[i].sum() >= 50 else [np.nan] * len(NAMES) for i in range(len(em))]); np.savez(f"reports/phase3/newinfo/{src}_{tgt}.npz", F=F, names=NAMES, ef=ef, group=np.asarray(grp).astype(str)); print("done", src, tgt, flush=True)
