"""HMC-QU with the label-free components trained on NON-MI HMC-QU recordings (normals only, cross-validated by recording). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_domain
Folds = scripts.build_hmcqu_raw112 folds (KFold 5, seed 0, shuffle, over the 160 usable recordings). For each fold: circuits (3) and the head reference statistics are (re)trained on the features of the recordings with NO MI segment that are NOT in the fold (about 54), and the fold's recordings (MI and non-MI) are scored
by components that never saw them. Tracker and head CNNs stay the adult ones (features/breaks from data/cache/hmcqu_feats_r100.npz). Variants: adult (zero-shot, as scripts.hmcqu_eval), domain-ref (adult circuits, HMC-QU reference statistics for the heads), domain (circuits retrained + HMC-QU reference statistics).
Reports pooled segment AUROC (septum-left / base-down assignment, as chosen in scripts.hmcqu_eval), patient-level AUROC (any MI), per label. Output reports/hmcqu/domain_results.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import train_circuits  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = int(ok.sum()); F, brk, qs, cent, ratio = f["F"][ok], f["brk"][ok], f["qs"][ok], f["cent"][ok], f["ratio"][ok]
fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]; normal = ~L.any(1); ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); mu_a, sd_a = ck["mu"], ck["sd"]; DEV = "cuda"; rng = np.random.default_rng(0); print("normal recordings", int(normal.sum()), "of", n, flush=True)


def assignment(sept_right=False, base_down=True):  # the orientation chosen in scripts.hmcqu_eval: septum on the LEFT of the image, base at the bottom
    A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        sept, lat = (right, left) if sept_right else (left, right); y = cent[r, :, 1]; A[r] = np.concatenate([sept[np.argsort(-y[sept] if base_down else y[sept])], lat[np.argsort(y[lat] if base_down else -y[lat])]])
    return A


A1 = assignment(); aligned = lambda s: np.take_along_axis(s, A1, 1); auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)


def circ_scores(circuits, idx):  # circuits: list of (model, std, qmu, qsd, w, sign); returns (len(idx),6)
    out = []
    for m, std, qmu, qsd, w, sign in circuits:
        with torch.no_grad():
            q = m(torch.from_numpy(std(F[idx])).float().to(DEV))[1].cpu().numpy()
        out.append(-float(sign) * (((q - qmu) / qsd) @ w))
    return np.mean(out, 0)


adult_c = []
for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
    m = make_model("shared", 6, f=4).to(DEV); m.load_state_dict(sdict); adult_c.append((m.eval(), std, qmu, qsd, w, sign))
R = {k: np.zeros((n, 6)) for k in ("adult_heads", "adult_circ", "domref_heads", "domain_circ")}
for k in range(5):
    te = np.nonzero(fold == k)[0]; tr = np.nonzero((fold != k) & normal)[0]; mu, sd = brk[tr].mean(0), brk[tr].std(0) + 1e-6
    R["adult_heads"][te] = -((brk[te] - mu_a[None]) / sd_a[None]).mean((1, 3)); R["domref_heads"][te] = -((brk[te] - mu[None]) / sd[None]).mean((1, 3)); R["adult_circ"][te] = circ_scores(adult_c, te)
    cs = train_circuits(F[tr], ratio[tr], np.arange(len(tr))); R["domain_circ"][te] = circ_scores(cs, te); print("fold", k, "train normals", len(tr), flush=True)
S = {"adult (zero-shot): heads": R["adult_heads"], "adult (zero-shot): circuits": R["adult_circ"], "adult (zero-shot): fused": zs(R["adult_heads"]) + zs(R["adult_circ"]), "HMC-QU-normals reference for heads": R["domref_heads"], "HMC-QU-normals: circuits": R["domain_circ"], "HMC-QU-normals: fused (reference + circuits)": zs(R["domref_heads"]) + zs(R["domain_circ"])}
res = {}
for name, s in S.items():
    Sal = aligned(s); bs = []; bp = []
    for _ in range(300):
        i = rng.integers(0, n, n); bs.append(auc(L[i].ravel(), Sal[i].ravel())); bp.append(auc(L[i].any(1), Sal[i].mean(1)))
    res[name] = dict(pooled=round(auc(L.ravel(), Sal.ravel()), 3), pooled_ci=[round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)], patient=round(auc(L.any(1), Sal.mean(1)), 3), patient_ci=[round(float(np.nanpercentile(bp, 2.5)), 3), round(float(np.nanpercentile(bp, 97.5)), 3)], per_label=[round(auc(L[:, j], Sal[:, j]), 3) for j in range(6)])
    print(f"{name:46s} pooled {res[name]['pooled']} {res[name]['pooled_ci']} | patient {res[name]['patient']} {res[name]['patient_ci']} | per label {res[name]['per_label']}")
json.dump(res, open("reports/hmcqu/domain_results.json", "w"), indent=1)
