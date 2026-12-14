"""Penrose circuits trained on REFINED v2-tracker features (dev on adult VAL). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.v2_circ_refine SOURCE STEPS
Same as scripts.v2_hc_train for the circuits, but the per-window features come from the v2 tracker's chained fields + STEPS-step per-video refinement (so the circuits see the field quality they are scored on). Heads = the v2 chain-only heads of that source (their reference statistics are not changed).
Output runs/v2r{STEPS}_{SOURCE}_circ.pt and, for adult, the adult-VAL circuit score reports/phase3/v2hc/adultVAL_circ_r{STEPS}.npz"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import circ_score, train_circuits  # noqa: E402
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.v2_hc_train import part, tracker_v2  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from src.models.warp import warp  # noqa: E402

src, R = sys.argv[1], int(sys.argv[2]); trk = tracker_v2(src); P = part("a4c")


def feats(cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); band = band_masks(m[None], 7)[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    D = refine(x, D, steps=R, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach(); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]
    return np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32), float(warp(e, D[-1:]).sum() / e.sum())


cyc, ed, ef, key = get(src, "train"); sub = np.random.default_rng(0).permutation(len(ed))[:800]; Fs, Cs, Ks = [], [], []
for i in sub:
    if ed[i].sum() >= 50:
        F, r = feats(cyc[i], ed[i]); Fs.append(F); Cs.append(r); Ks.append(key[i])
circuits = train_circuits(np.stack(Fs), np.array(Cs), np.array(Ks)); torch.save(dict(circuits=[(m.state_dict(), std, qmu, qsd, w, sign) for m, std, qmu, qsd, w, sign in circuits]), f"runs/v2r{R}_{src}_circ.pt"); print("trained circuits", src, len(Fs), flush=True)
if src == "adult":
    d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); Fv = np.zeros((len(d["ef"]), 6, 25, 4), np.float32); ok = np.zeros(len(d["ef"]), bool)
    for i in range(len(d["ef"])):
        if d["ed"][i].sum() >= 50:
            Fv[i], _ = feats(d["cycle"][i], d["ed"][i]); ok[i] = True
    C = circ_score(circuits, Fv); C[~ok] = np.nan; np.savez(f"reports/phase3/v2hc/adultVAL_circ_r{R}.npz", circ=C); k = ok & ((d["ef"] < 40) | (d["ef"] >= 50))
    from sklearn.metrics import roc_auc_score
    print("adult VAL circuits (refined features, r%d): AUROC %.3f" % (R, roc_auc_score(d["ef"][k] < 40, C[k])))
