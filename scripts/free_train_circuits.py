"""Retrain the label-free circuits and the head reference statistics of a source on the features of a chosen field generator (see scripts.free_pipeline). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.free_train_circuits SRC MODE
MODE r0 = chained tracker fields only (no per-video refinement). 800 NORMAL TRAIN windows of the source, source tracker, existing label-free heads. Output runs/lf_{SRC}_circ_{MODE}.pt (same format as runs/lf_{SRC}_circ.pt)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import train_circuits  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part, tracker_of  # noqa: E402
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

SRC, MODE = sys.argv[1], sys.argv[2]; assert MODE in ("r0", "energy"); trk = tracker_of(SRC); P = part(FAMILY[SRC]); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lf_{SRC}_heads_s{s}/model.pt")); heads.append(h.eval())
if MODE == "energy":
    from src.models.amortised_refiner import AmortisedRefiner
    REF = AmortisedRefiner().cuda().eval(); REF.load_state_dict(torch.load(f"runs/refiner_{SRC}_energy.pt"))
cyc, em, ef, keys = get(SRC, "train"); assert (ef >= 50).all(); sub = np.random.default_rng(0).permutation(len(em))[:800]; Fs, Bs, Cs, Ks = [], [], [], []
for i in sub:
    m = em[i]
    if m.sum() < 50:
        continue
    x = torch.from_numpy(cyc[i].astype(np.float32)).cuda(); from scripts.train_baseline import band_masks  # noqa: E402
    band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
        if MODE == "energy":
            D = REF(x, D)
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    Fs.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); Bs.append(np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, cyc[i].astype(np.float32), wedge, D.cpu().numpy()) for h in heads)])); Cs.append(float(warp(e, D[-1:]).sum() / e.sum())); Ks.append(keys[i])
Fs, Bs, Cs = np.stack(Fs), np.stack(Bs), np.array(Cs); circuits = train_circuits(Fs, Cs, np.array(Ks)); ref = np.random.default_rng(0).permutation(len(Bs))[:500]; mu, sd = Bs[ref].mean(0), Bs[ref].std(0) + 1e-6
torch.save(dict(circuits=[(m.state_dict(), std, qmu, qsd, w, sign) for m, std, qmu, qsd, w, sign in circuits], mu=mu, sd=sd), f"runs/lf_{SRC}_circ_{MODE}.pt"); print("saved", SRC, len(Fs))
