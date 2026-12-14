"""Echo-compatible wall read-outs without a myocardium annotation: statistics of the tracked field inside a dilated ring around the given ED outline (ring widths 4/7/10 px), warped to the ES frame. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 .venv/bin/python -m scripts.ring_extract train|test
Features per ring width k: mean |div D|, mean |det(I+grad D)-1|, mean |D|, mean |grad D|, signed mean log J (ES frame); also ring intensity: mean/std of the ED frame in the ring and mean change ES-ED. Output reports/phase3/hcm/acdc_ring_{split}.npz (F, names, ef, group, patient)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

KS = (4, 7, 10); NAMES = [f"{n}_k{k}" for k in KS for n in ("absdiv", "absJ1", "mag", "grad", "logJ", "int_mean", "int_std", "int_d")]


def feats(trk, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); out = []
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); T = len(D); A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; t = int(torch.argmin(A.flatten(1).sum(1))); d = D[t]; dx = torch.gradient(d[0], dim=(0, 1)); dy = torch.gradient(d[1], dim=(0, 1)); div = dx[1] + dy[0]; J = (1 + dx[1]) * (1 + dy[0]) - dx[0] * dy[1]; g = torch.sqrt(dx[0] ** 2 + dx[1] ** 2 + dy[0] ** 2 + dy[1] ** 2); mag = torch.sqrt(d[0] ** 2 + d[1] ** 2)
        for k in KS:
            ring = torch.from_numpy(band_masks(m[None], k)[0]).cuda(); rw = (warp(ring[None, None], D[t:t + 1])[0, 0] > .5)
            if rw.sum() < 10:
                out += [np.nan] * 8; continue
            ed = x[0]; es = x[t]; rb = ring > .5
            out += [float(div[rw].abs().mean()), float((J[rw] - 1).abs().mean()), float(mag[rw].mean()), float(g[rw].mean()), float(torch.log(J.clamp(min=1e-3))[rw].mean()), float(ed[rb].mean()), float(ed[rb].std()), float(es[rw].mean() - ed[rb].mean())]
    return out


if __name__ == "__main__":
    split = sys.argv[1]; trk = tracker_v2("acdc"); Path("reports/phase3/hcm").mkdir(parents=True, exist_ok=True)
    if split == "train":
        d = load({"dataset": "acdc"}, "TRAIN", 0); cy, em, ef, grp, pat = d["cycle"], d["ed"], np.asarray(d["ef"], float), np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])
    else:
        z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); cy, em, ef, grp, pat = z["cycle"], z["ed"], z["ef"].astype(float), z["group"].astype(str), z["patient"].astype(str)
    F = np.array([feats(trk, cy[i], em[i]) if em[i].sum() >= 50 else [np.nan] * len(NAMES) for i in range(len(em))]); np.savez(f"reports/phase3/hcm/acdc_ring_{split}.npz", F=F, names=NAMES, ef=ef, group=grp, patient=pat); print("done", split, F.shape, flush=True)
