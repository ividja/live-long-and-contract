"""Held-out confirmation of the frozen method v2 and v2 + Noether heads (reports/METHOD_V2.md): abnormal hearts that NO component ever saw and no analysis ever evaluated. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 python -m scripts.holdout_eval
Positives: the EF < 40 hearts of the TRAIN split of each dataset (all label-free components are trained on normal hearts only, so these hearts were never used for training; they were also never loaded by any development or test analysis). Negatives: the EF >= 50 hearts of the TEST split (as in every cell).
Frozen v2, own-source models, per dataset (the diagonal cell): tracker (b32d4 ED-only, chained) + the ED-trained segmenter joined iff the a-priori gate (train ED-Dice >= 0.85, reports/phase3/segED/gate_own.csv) is on; each component z-scored with the mean / sd of that component on the ORIGINAL test windows of the cell (frozen normalisation).
Reports AUROC (fresh positives vs test negatives) with a bootstrap CI over patients / videos next to the original cell AUROC. The supervised baselines are not compared here: they were trained on these abnormal TRAIN hearts. Output reports/phase3/holdout_v2.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert os.environ.get("TPN_NORMALS_ONLY") == "0", "the held-out hearts are the abnormal TRAIN hearts: run with TPN_NORMALS_ONLY=0"
from scripts.matrix_ours import get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402
from scripts.matrix_ours import FAMILY  # noqa: E402
import scripts.v2_hc_train as T  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402

DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; NEW = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; TAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}
gate = pd.read_csv("reports/phase3/segED/gate_own.csv").set_index(["source", "target"]).train_ED_dice; rng = np.random.default_rng(0); rows = []


def auc_boot(s_pos, g_pos, s_neg, g_neg, B=500):
    s = np.concatenate([s_pos, s_neg]); y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))]); g = np.concatenate([g_pos, g_neg]); ok = ~np.isnan(s); s, y, g = s[ok], y[ok], g[ok]
    df = pd.DataFrame(dict(s=s, y=y, g=g)).groupby("g").agg(s=("s", "mean"), y=("y", "max")).reset_index(); a = roc_auc_score(df.y, df.s); b = []
    for _ in range(B):
        j = rng.integers(0, len(df), len(df))
        if df.y.values[j].min() != df.y.values[j].max():
            b.append(roc_auc_score(df.y.values[j], df.s.values[j]))
    return float(a), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(y.sum()), int((1 - y).sum())


for d in DS:
    cy, em, ef, grp = get(d, "train"); pos = (ef < 40) & (em.sum((1, 2)) > 50); cy, em, grp = cy[pos], em[pos], np.asarray(grp)[pos]; print(d, "fresh abnormal hearts (EF<40) windows:", len(cy), flush=True)
    T.P = T.part(FAMILY[d]); hds = []
    for k_ in range(3):
        h_ = LocalHeads("shared", 6, 4).cuda(); h_.load_state_dict(torch.load(f"runs/v2_{d}_heads_s{k_}/model.pt")); hds.append(h_.eval())
    hds2 = []
    for k_ in range(3):
        h_ = LocalHeads("shared", 6, 4).cuda(); h_.load_state_dict(torch.load(f"runs/v2fast_{d}_heads_s{k_}/model.pt")); hds2.append(h_.eval())
    ref2 = np.load(f"runs/v2fast_{d}_ref.npz"); fh2 = np.full(len(cy), np.nan); cyT, emT, efT, grpT = get(d, "test"); fh2T = np.full(len(cyT), np.nan); _trk2 = T.tracker_v2(d)
    for j_ in range(len(cyT)):
        if emT[j_].sum() >= 50:
            _, b2_, _ = T.window_chain(_trk2, hds2, cyT[j_], emT[j_]); fh2T[j_] = np.mean([-((b2_[k_] - ref2["mu"][k_]) / ref2["sd"][k_]).mean() for k_ in range(3)])
    mh2, sh2 = np.nanmean(fh2T), np.nanstd(fh2T); zh2 = lambda v: np.where(np.isnan(v), 0.0, (v - mh2) / sh2)
    ckc = torch.load(f"runs/v2_{d}_circ.pt", weights_only=False); mu_h, sd_h = ckc["mu"], ckc["sd"]; fh = np.full(len(cy), np.nan); trk_v2 = T.tracker_v2(d)
    cfg = yaml.safe_load(open(f"runs/{NEW[d]}/config.yaml")); trk = RegUNet(in_ch=4 if cfg.get("ctx", False) else 2, base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{NEW[d]}/model.pt")); trk.eval()
    ck = torch.load(f"runs/segED_{TAG[d]}/model.pt"); seg = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); seg.load_state_dict(ck["state"]); seg.eval(); ft = np.full(len(cy), np.nan); fs = np.full(len(cy), np.nan)
    for i in range(len(cy)):
        x = torch.from_numpy(cy[i].astype(np.float32)).cuda(); e = torch.from_numpy(em[i].astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x)); ft[i] = 1 - float(warp(e, D[-1:]).sum() / e.sum()); a = (torch.sigmoid(seg(x[:, None]))[:, 0] > 0.5).sum((1, 2)).cpu().numpy().astype(float)
        fs[i] = 1 - a.min() / a[0] if a[0] > 20 else np.nan
        _, brk_, _ = T.window_chain(trk_v2, hds, cy[i], em[i]); fh[i] = np.mean([-((brk_[k_] - mu_h[k_]) / sd_h[k_]).mean() for k_ in range(3)]); _, brk2_, _ = T.window_chain(trk_v2, hds2, cy[i], em[i]); fh2[i] = np.mean([-((brk2_[k_] - ref2['mu'][k_]) / ref2['sd'][k_]).mean() for k_ in range(3)])
    t = np.load(f"reports/phase3/ratio_matrix/fac_{NEW[d]}_r0_{d}.npz", allow_pickle=True); sg = np.load(f"reports/phase3/segED/v2_{TAG[d]}_{d}.npz", allow_pickle=True); eft = t["ef"].astype(float); neg = eft >= 50; gneg = t["group"][neg]
    hco = np.load(f"reports/phase3/v2hc/{d}_{d}.npz", allow_pickle=True); mh, sh = np.nanmean(hco["heads"]), np.nanstd(hco["heads"]); mt, st = np.nanmean(-t["fac"]), np.nanstd(-t["fac"]); ms, ss = np.nanmean(-sg["fac_min"]), np.nanstd(-sg["fac_min"]); on = gate[(d, d)] >= 0.85
    zt = lambda f: (-f - mt) / st; zsg = lambda f: np.where(np.isnan(f), 0.0, (-f - ms) / ss); fuse = lambda ftr, fseg: zt(ftr) + (zsg(fseg) if on else 0.0); zh = lambda v: np.where(np.isnan(v), 0.0, (v - mh) / sh)
    orig_k = (eft < 40) | (eft >= 50); ok_orig = ~np.isnan(-t["fac"]); gorig = t["group"]
    def orig(s):
        df = pd.DataFrame(dict(s=s[orig_k & ok_orig], y=(eft < 40)[orig_k & ok_orig], g=gorig[orig_k & ok_orig])).groupby("g").agg(s=("s", "mean"), y=("y", "max")); return float(roc_auc_score(df.y, df.s))
    for nm, sp, sn, so in (("tracker", zt(ft), zt(-t["fac"][neg] * -1) if False else zt(t["fac"][neg]), zt(t["fac"])), ("segmenter", zsg(fs), zsg(sg["fac_min"][neg]), zsg(sg["fac_min"])), ("v2 (gated fusion)", fuse(ft, fs), fuse(t["fac"][neg], sg["fac_min"][neg]), fuse(t["fac"], sg["fac_min"])), ("Noether heads", zh(fh), zh(hco["heads"][neg]), zh(hco["heads"])), ("v2 + Noether heads", fuse(ft, fs) + zh(fh), fuse(t["fac"][neg], sg["fac_min"][neg]) + zh(hco["heads"][neg]), fuse(t["fac"], sg["fac_min"]) + zh(hco["heads"])), ("Noether heads (fast)", zh2(fh2), zh2(fh2T[neg]), zh2(fh2T)), ("v2 + Noether heads (fast)", fuse(ft, fs) + zh2(fh2), fuse(t["fac"][neg], sg["fac_min"][neg]) + zh2(fh2T[neg]), fuse(t["fac"], sg["fac_min"]) + zh2(fh2T))):
        a, lo, hi, npos, nneg = auc_boot(sp, grp, sn, gneg); rows.append(dict(dataset=d, component=nm, gate_on=int(on), auroc_fresh_positives=round(a, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), n_fresh_pos_units=npos, n_neg_units=nneg, auroc_original_cell=round(orig(so), 3))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("reports/phase3/holdout_fast.csv", index=False); r = pd.DataFrame(rows); print(r.pivot(index="dataset", columns="component", values="auroc_fresh_positives").round(3)); print(r.groupby("component")[["auroc_fresh_positives", "auroc_original_cell"]].mean().round(3))
