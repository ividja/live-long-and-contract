"""HMC-QU: Noether heads (CNNs) AND circuits both trained on NON-MI HMC-QU recordings (cross-validated by recording, 5 folds as scripts.hmcqu_domain). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_heads_domain [HEAD_STEPS=2000]
Per fold: 3 heads trained with the label-free recipe (scripts.matrix_labelfree.train_heads: conservation / sensitivity losses, no labels) on the ED->ES windows of the ~54 non-MI training recordings (adult tracker's chained fields), reference statistics of the break from those recordings,
circuits retrained on their features; the fold's recordings are scored by components that never saw them. Output reports/hmcqu/domain_heads_results.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import train_circuits  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import tracker_of, train_heads  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); F, cent, ratio = f["F"][ok], f["cent"][ok], f["ratio"][ok]
W = np.load("data/cache/hmcqu_windows.npz"); win, Dn, wedge, ed = W["win"], W["D"], W["wedge"], W["ed"]; fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]; normal = ~L.any(1); trk = tracker_of("adult"); DEV = "cuda"; rng = np.random.default_rng(0)


def assignment():
    A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])  # septum left, base down
    return A


A1 = assignment(); aligned = lambda s: np.take_along_axis(s, A1, 1); auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)


def breaks(heads, idx):
    return np.stack([np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win[i], wedge[i].astype(np.float32), Dn[i].astype(np.float32)) for h in heads)]) for i in idx])  # (len,3,6,24)


def circ_scores(circuits, idx):
    out = []
    for m, std, qmu, qsd, w, sign in circuits:
        with torch.no_grad():
            q = m(torch.from_numpy(std(F[idx])).float().to(DEV))[1].cpu().numpy()
        out.append(-float(sign) * (((q - qmu) / qsd) @ w))
    return np.mean(out, 0)


Hs = np.zeros((n, 6)); Cs = np.zeros((n, 6))
for k in range(5):
    te = np.nonzero(fold == k)[0]; tr = np.nonzero((fold != k) & normal)[0]; heads = [train_heads(trk, win[tr], ed[tr], "a4c", s, steps=STEPS) for s in range(3)]; Btr = breaks(heads, tr); mu, sd = Btr.mean(0), Btr.std(0) + 1e-6
    Hs[te] = -((breaks(heads, te) - mu[None]) / sd[None]).mean((1, 3)); Cs[te] = circ_scores(train_circuits(F[tr], ratio[tr], np.arange(len(tr))), te); print("fold", k, "train normals", len(tr), flush=True)
S = {"HMC-QU-normals: heads (retrained CNNs)": Hs, "HMC-QU-normals: circuits": Cs, "HMC-QU-normals: fused (heads + circuits retrained)": zs(Hs) + zs(Cs)}; res = {}
for name, s in S.items():
    Sal = aligned(s); bs, bp = [], []
    for _ in range(300):
        i = rng.integers(0, n, n); bs.append(auc(L[i].ravel(), Sal[i].ravel())); bp.append(auc(L[i].any(1), Sal[i].mean(1)))
    res[name] = dict(pooled=round(auc(L.ravel(), Sal.ravel()), 3), pooled_ci=[round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)], patient=round(auc(L.any(1), Sal.mean(1)), 3), patient_ci=[round(float(np.nanpercentile(bp, 2.5)), 3), round(float(np.nanpercentile(bp, 97.5)), 3)], per_label=[round(auc(L[:, j], Sal[:, j]), 3) for j in range(6)])
    print(f"{name:52s} pooled {res[name]['pooled']} {res[name]['pooled_ci']} | patient {res[name]['patient']} {res[name]['patient_ci']} | per label {res[name]['per_label']}")
json.dump(res, open("reports/hmcqu/domain_heads_results.json", "w"), indent=1); np.savez("reports/hmcqu/domain_scores.npz", **{k_: aligned(v_) for k_, v_ in S.items()})
