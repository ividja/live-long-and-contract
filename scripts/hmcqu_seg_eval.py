"""HMC-QU with the ED-trained segmenter (adult, scripts.seg_ed v2: trained on adult human ED outlines only; zero-shot on HMC-QU). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_seg_eval
Per recording the segmenter predicts the cavity in every frame of the marked cycle; ED = frame 0, ES = the frame of minimal predicted area. Global score = minus the fractional area change; regional score = radial shortening between the ED and ES cavities along rays from the ED centroid through the B-spline ED contour points (positive = contraction), compared with a template from 800 normal adult hearts (median / robust sd, shape-only), arc-length sixths in label order (septum LEFT / base down for A4C; the same a-priori assignment for A2C).
Metrics as scripts.hmcqu_eval (patient AUROC, pooled, regional-only, EF >= 50 subset). Output reports/hmcqu/seg_eval.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from src.metrics.contour_disp import canonical_contour  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; rng = np.random.default_rng(0); ck = torch.load("runs/segED_adult_b48e40_c50/model.pt"); net = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); net.load_state_dict(ck["state"]); net.eval()


@torch.no_grad()
def masks(frames):  # (T,H,W) -> (T,H,W) bool
    return (torch.sigmoid(net(torch.from_numpy(np.asarray(frames, np.float32))[:, None].cuda()))[:, 0] > 0.5).cpu().numpy()


def radial_profile(ed, es):  # shortening along rays from the ED centroid through 120 contour points
    ct = canonical_contour(ed)
    if ct is None or es.sum() < 5:
        return None
    c = ct["cen"]; d = ct["pts"] - c; r_ed = np.linalg.norm(d, axis=1) + 1e-6; u = d / r_ed[:, None]; rr = np.arange(0, 70, 0.5); P = c[None, None] + u[:, None] * rr[None, :, None]; xi = np.clip(np.round(P[..., 0]).astype(int), 0, 111); yi = np.clip(np.round(P[..., 1]).astype(int), 0, 111); inside = es[yi, xi]; first_out = np.where(~inside, rr[None], 1e9).min(1); r_es = np.minimum(first_out, 70); return (r_ed - np.minimum(r_es, r_ed * 1.5)) / r_ed


def tmpl(P):
    X = P[np.isfinite(P).all(1)]; X = X / X.mean(1, keepdims=True); return gaussian_filter1d(np.median(X, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(X - np.median(X, 0)), 0), 2) + 1e-6


def sixths(P, mu, sd):
    Q = P / np.nanmean(P, 1, keepdims=True); z = (mu[None] - Q) / sd[None]; idx = np.minimum((np.linspace(0, 1, P.shape[1]) * 6).astype(int), 5); return np.stack([z[:, idx == j].mean(1) for j in range(6)], 1)


# adult template from 800 normal TRAIN windows (the first window frame = ED, ES = minimal predicted area)
cyc, em, ef, _ = get("adult", "train"); sub = np.random.default_rng(0).permutation(len(em))[:800]; Pa = []
for i in sub:
    m = masks(cyc[i].astype(np.float32)); a = m.sum((1, 2)); p = radial_profile(m[0], m[int(a.argmin())]) if a[0] > 30 else None
    Pa.append(p if p is not None else np.full(120, np.nan))
mu, sd = tmpl(np.array(Pa)); print("template windows", int(np.isfinite(np.array(Pa)).all(1).sum()), flush=True)


def evaluate(view):
    if view == "a4c":
        d = np.load("data/cache/hmcqu_a4c.npz", allow_pickle=True); f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; frames = [d["frames"][i].astype(np.float32) for i in np.nonzero(ok)[0]]; L = f["labels"][ok]; ef_ = pd.read_csv("reports/hmcqu/ouyang_zeroshot.csv").ef_pred.values; ed_h = d["ed"][ok]
    else:
        d = np.load("data/cache/hmcqu_a2c.npz", allow_pickle=True); frames = [x.astype(np.float32) for x in d["frames"]]; L = d["labels"]; ef_ = pd.read_csv("reports/hmcqu/a2c_ouyang_zeroshot.csv").ef_pred.values; ed_h = d["ed"]
    n = len(frames); fac = np.full(n, np.nan); prof = np.full((n, 120), np.nan); dice = np.full(n, np.nan)
    for i, fr in enumerate(frames):
        m = masks(fr); a = m.sum((1, 2)).astype(float); dice[i] = 2 * (m[0] & ed_h[i]).sum() / (m[0].sum() + ed_h[i].sum() + 1e-6)
        if a[0] > 30:
            es = int(a.argmin()); fac[i] = 1 - a[es] / a[0]; p = radial_profile(m[0], m[es]); prof[i] = p if p is not None else np.nan
    S = sixths(np.nan_to_num(prof, nan=np.nanmean(prof)), mu, sd); res = dict(n=n, ED_dice_vs_human=round(float(np.nanmean(dice)), 3), methods={}); fac = np.nan_to_num(fac, nan=np.nanmean(fac)); sc = {"segmenter area change (global)": np.repeat(-fac[:, None], 6, 1), "segmenter radial profile + adult template (regional)": S, "same, mirrored assignment (control)": S[:, ::-1]}
    for nm, SS in sc.items():
        res["methods"][nm] = {}
        for sn, idx in {"all": np.arange(n), "EF>=50": np.nonzero(ef_[:n] >= 50)[0]}.items():
            Sd = SS[idx]; Ld = L[idx]; rel = Sd - Sd.mean(1, keepdims=True); b = []; bp = []
            for _ in range(300):
                j = rng.integers(0, len(idx), len(idx)); b.append(auc(Ld[j].ravel(), (Sd[j] - Sd[j].mean(1, keepdims=True)).ravel())); bp.append(auc(Ld[j].any(1), Sd[j].mean(1)))
            res["methods"][nm][sn] = dict(patient=round(auc(Ld.any(1), Sd.mean(1)), 3), patient_ci=[round(float(np.nanpercentile(bp, 2.5)), 3), round(float(np.nanpercentile(bp, 97.5)), 3)], pooled=round(auc(Ld.ravel(), Sd.ravel()), 3), regional=round(auc(Ld.ravel(), rel.ravel()), 3), regional_ci=[round(float(np.nanpercentile(b, 2.5)), 3), round(float(np.nanpercentile(b, 97.5)), 3)])
        r_ = res["methods"][nm]; print(f"{view} {nm:56s} all: patient {r_['all']['patient']:.3f} {r_['all']['patient_ci']} regional {r_['all']['regional']:.3f} {r_['all']['regional_ci']} | EF>=50: patient {r_['EF>=50']['patient']:.3f} regional {r_['EF>=50']['regional']:.3f}", flush=True)
    return res


out = {"a4c": evaluate("a4c"), "a2c": evaluate("a2c")}; print("ED Dice vs human outline: A4C", out["a4c"]["ED_dice_vs_human"], "A2C", out["a2c"]["ED_dice_vs_human"]); json.dump(out, open("reports/hmcqu/seg_eval.json", "w"), indent=1)
