"""Scale spectrum of the wall motion (inflation / deflation idea): 24 angular sectors of the dilated ring (k=7) around the ED cavity centroid; per sector, strain features at the tracked ES frame from the chained v2 field (src.metrics.segfeatures.segment_features: logJ, strain along the sector radial direction, strain across); the circular signal over the 24 sectors is decomposed by FFT; energy in the bands k=0 (global), 1-2 (halves / quadrants), 3-5 (segments), 6-12 (sub-segments). Features per signal: log-energy of each band relative to the total non-mean energy (shape of the spectrum) and the log total non-mean energy. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0|1 .venv/bin/python -m scripts.scale_spectrum acdc train|test | adult train|val|test
Output reports/phase3/scale/{ds}_{split}.npz (F, names, ef, group, patient)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.metrics.segfeatures import ring_segments, segment_features  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

NS = 24; BANDS = {"k0": [0], "k1_2": [1, 2], "k3_5": [3, 4, 5], "k6_12": list(range(6, 13))}; SIG = ["logJ", "rad", "circ"]
NAMES = [f"{s}_{b}" for s in SIG for b in BANDS] + [f"{s}_tot" for s in SIG]


def feats(trk, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); band = band_masks(m[None], 7)[0]; seg, U, V = ring_segments(m, band, NS)
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x)); T = len(D); A = warp(e.expand(T, -1, -1, -1), D).flatten(1).sum(1); t = int(torch.argmin(A)); sf = segment_features(D[: t + 1], seg, U, V)[:, -1]  # (NS, 3) at ES
    out = []
    for c in range(3):
        sig = sf[:, c] - 0 * sf[:, c].mean(); F = np.abs(np.fft.rfft(sig)) ** 2; tot = F[1:].sum() + 1e-12; out += [np.log((F[b].sum() + 1e-12) / tot) if bnd[0] > 0 else np.log(F[0] + 1e-12) for bnd in [BANDS[k] for k in BANDS] for b in [bnd]]
    out += [float(np.log(np.abs(np.fft.rfft(sf[:, c]))[1:] .__pow__(2).sum() + 1e-12)) for c in range(3)]
    return out


if __name__ == "__main__":
    ds, split = sys.argv[1], sys.argv[2]; trk = tracker_v2(ds); Path("reports/phase3/scale").mkdir(parents=True, exist_ok=True)
    if ds == "acdc" and split == "train":
        d = load({"dataset": "acdc"}, "TRAIN", 0); cy, em, ef, grp, pat = d["cycle"], d["ed"], np.asarray(d["ef"], float), np.array([str(g) for g in d["group"]]), np.array([str(p) for p in d["patient"]])
    elif ds == "acdc":
        z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); cy, em, ef, grp, pat = z["cycle"], z["ed"], z["ef"].astype(float), z["group"].astype(str), z["patient"].astype(str)
    elif split == "train":
        cy, em, ef, pat = get(ds, "train"); sub = np.array([i for i in np.random.default_rng(1).permutation(len(em))[:600] if em[i].sum() >= 50]); cy, em, ef, pat = cy[sub], em[sub], ef[sub], pat[sub]; grp = np.array(["NOR"] * len(ef))
    elif split == "val":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float); pat = np.arange(len(ef)).astype(str); grp = pat
    else:
        cy, em, ef, pat = get(ds, "test"); grp = pat
    F = np.array([feats(trk, cy[i], em[i]) if em[i].sum() >= 50 else [np.nan] * len(NAMES) for i in range(len(em))]); np.savez(f"reports/phase3/scale/{ds}_{split}.npz", F=F, names=NAMES, ef=ef, group=grp, patient=pat); print("done", ds, split, F.shape, flush=True)
