"""Temporal readouts of the wedge break curve on HMC-QU (saved heads; no training, no labels used to choose anything: every readout is a fixed formula, z-scored per wedge against the 200 adult reference windows).
Per wedge: break b_t = ||q_t - q_0|| (24 frames); readouts: mean (current patient score), peak (current regional score), late mean (2nd half), end value (ES), slope (least squares), late minus early, and the RMS of the per-frame positive deficits.
Deficit = -z. Regional AUROC = pooled over recordings after removing each recording's mean; patient AUROC = any infarct vs none, score = mean wedge deficit. 5 seeds: mean (sd). EXPLORATORY; HMC-QU is the only evaluation set here.
Usage: PYTHONPATH=. .venv/bin/python -m scripts.hmcqu_temporal_readouts"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

Q = np.load("reports/hmcqu/headmap_qtraj_all.npz"); q, qr = Q["qtraj"], Q["qref"]; M = np.load("reports/hmcqu/headmap_maps_all.npz"); A, L = M["A"], M["L"].astype(int)
brk = lambda x: np.linalg.norm(x[..., 1:, :] - x[..., :1, :], axis=-1)  # (..., wedges, 24)
Bq, Br = brk(q), brk(qr); T = Bq.shape[-1]; t = np.arange(T) - (T - 1) / 2


def read(B):
    return {"mean": B.mean(-1), "peak": B.max(-1), "late mean": B[..., T // 2:].mean(-1), "end (ES)": B[..., -1], "slope": (B * t).sum(-1) / (t ** 2).sum(), "late - early": B[..., T // 2:].mean(-1) - B[..., :T // 2].mean(-1), "top-3 frames": np.sort(B, -1)[..., -3:].mean(-1), "time of peak": B.argmax(-1).astype(float)}


def fz(Bq_s, Br_s):  # per seed: dict readout -> deficit (recordings, wedges)
    rq, rr = read(Bq_s), read(Br_s); out = {k: -(rq[k] - rr[k].mean(0)) / (rr[k].std(0) + 1e-6) for k in rq}
    zf = -(Bq_s - Br_s.mean(0)) / (Br_s.std(0) + 1e-6); out["RMS positive deficit"] = np.sqrt((np.clip(zf, 0, None) ** 2).mean(-1)); zr = -(Br_s - Br_s.mean(0)) / (Br_s.std(0) + 1e-6); ref = np.sqrt((np.clip(zr, 0, None) ** 2).mean(-1)); out["RMS positive deficit"] = (out["RMS positive deficit"] - ref.mean(0)) / (ref.std(0) + 1e-6)
    return out


def metrics(S):  # S (recordings, wedges) in wedge order; labels in annotation order via A
    Sl = np.take_along_axis(S, A, 1); R = Sl - Sl.mean(1, keepdims=True); reg = roc_auc_score(L.ravel(), R.ravel()); pat = roc_auc_score(L.sum(1) > 0, S.mean(1)); return reg, pat


res = {}
for s in range(q.shape[0]):
    for k, v in fz(Bq[s], Br[s]).items():
        res.setdefault(k, []).append(metrics(v))
print(f"{'readout':24s} regional AUROC   patient AUROC")
out = {}
for k, v in res.items():
    v = np.array(v); out[k] = {"regional": [float(v[:, 0].mean()), float(v[:, 0].std(ddof=1))], "patient": [float(v[:, 1].mean()), float(v[:, 1].std(ddof=1))]}; print(f"{k:24s} {v[:, 0].mean():.3f} ({v[:, 0].std(ddof=1):.3f})   {v[:, 1].mean():.3f} ({v[:, 1].std(ddof=1):.3f})")
json.dump(out, open("reports/hmcqu/temporal_readouts.json", "w"), indent=1)
