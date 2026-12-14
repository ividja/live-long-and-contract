"""HMC-QU A4C: per-segment Noether-head and Penrose-circuit scores from the v2 models (adult, retrained on the v2 tracker, chain-only) and their fusion with the mask-based radial profile. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_v2_regional
Windows = data/cache/hmcqu_windows.npz (ED->ES window, 25 frames, human wall-mask ED cavity / predicted for the rest). Head score per segment = minus the mean z of the break vs the v2 adult normal reference; circuit score per segment = oriented latent projection (3 circuits); mask score = scripts.hmcqu_seg_eval (radial profile + adult template). All zero-shot, label-free; assignment septum LEFT / base down (a priori from the A4C analysis).
Output reports/hmcqu/v2_regional.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from scripts.v2_hc_train import band_masks, tracker_v2  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from scripts.matrix_labelfree import part  # noqa: E402

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0); trk = tracker_v2("adult"); P = part("a4c"); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s}/model.pt")); heads.append(h.eval())
ck = torch.load("runs/v2_adult_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]; circs = []
for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
    m = make_model("shared", 6, f=4).cuda(); m.load_state_dict(sdict); circs.append((m.eval(), std, qmu, qsd, w, sign))
W = np.load("data/cache/hmcqu_windows.npz"); win, ed = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]; ef = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values
HS, CS = np.zeros((n, 6)), np.zeros((n, 6))
for i in range(n):
    m = ed[i]; x = torch.from_numpy(win[i]).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win[i], wedge, D.cpu().numpy()) for h in heads)])  # (3,6,24)
    HS[i] = -((brk - mu) / sd).mean((0, 2)); qs = [c[0](torch.from_numpy(c[1](F[None])).float().cuda())[1][0].detach().cpu().numpy() for c in circs]; CS[i] = np.mean([-float(c[5]) * (((q - c[2]) / c[3]) @ c[4]) for q, c in zip(qs, circs)], 0)
A = np.zeros((n, 6), int)
for r in range(n):  # our wedge segments -> label order, septum LEFT / base down
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
al = lambda s: np.take_along_axis(s, A, 1); zs = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9)
M = np.load("reports/hmcqu/contour_template_scores.npy")  # contour-displacement template score (field-based), sixths in label order
S = {"v2 Noether heads (per segment)": al(HS), "v2 Penrose circuits (per segment)": al(CS), "contour-displacement template (field-based)": M, "contour + heads": zs(M) + zs(al(HS)), "contour + circuits": zs(M) + zs(al(CS)), "contour + heads + circuits": zs(M) + zs(al(HS)) + zs(al(CS))}; res = {}
for nm, SS in S.items():
    res[nm] = {}
    for sn, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef >= 50)[0]}.items():
        Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []
        for _ in range(300):
            j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel()))
        res[nm][sn] = dict(patient=round(auc(Ld.any(1), Sd.mean(1)), 3), pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)])
    r_ = res[nm]; print(f"{nm:46s} all: patient {r_['all']['patient']:.3f} pooled {r_['all']['pooled']:.3f} REGIONAL {r_['all']['regional']:.3f} {r_['all']['regional_ci']} | EF>=50: patient {r_['EF>=50']['patient']:.3f} REGIONAL {r_['EF>=50']['regional']:.3f}")
json.dump(res, open("reports/hmcqu/v2_regional.json", "w"), indent=1)
