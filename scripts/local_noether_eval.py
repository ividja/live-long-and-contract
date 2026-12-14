"""Evaluate local (per-sector) Noether heads on pediatric PSAX. Usage: python -m scripts.local_noether_eval OUT_PREFIX
Global test: AUROC (EF<40 vs EF>=50) on PSAX val for (a) break score, plan direction (larger conservation break = abnormal; PRIMARY),
(b) the reversed direction (exploratory, direction chosen after seeing labels), (c) label-free oriented PC1 of the change in the quantities.
Localisation test: one sector of a normal heart made hypokinetic/akinetic/dyskinetic (scripts/make_lesions.py); top-1 hit rate and
per-video lesion-vs-other-sectors AUROC (chance 1/6 and 0.5) for the break maps and for an oriented raw-strain baseline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p2_circuits import load_feats, reduced_deformation  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.metrics.segfeatures import ring_segments, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.warp import warp  # noqa: E402

CFG = {"dataset": "ped_psax", "data_seed": 0, "data_root": ""}


def setup(data, idx):
    bands = band_masks(data["ed"][idx], 7)
    return [ring_segments(data["ed"][i], bands[k]) for k, i in enumerate(idx)]


@torch.no_grad()
def qtraj(heads, cyc, seg, D):
    x = torch.from_numpy(np.asarray(cyc, dtype=np.float32)).cuda(); Dt = torch.from_numpy(np.asarray(D, dtype=np.float32)).cuda()
    foot = sector_footprints(torch.from_numpy(seg).cuda(), Dt)
    return heads((x[None] * foot)[None])[0].cpu().numpy()  # (S,T,K)


@torch.no_grad()
def strain_feats(D, segU):
    seg, U, V = segU
    return segment_features(torch.from_numpy(np.asarray(D, dtype=np.float32)).cuda(), seg, U, V)  # (S,T,3)


def cav_ratio(ed, D):
    e = torch.from_numpy(ed.astype(np.float32))[None, None].cuda(); Dt = torch.from_numpy(np.asarray(D[-1:], dtype=np.float32)).cuda()
    return float(warp(e, Dt).sum() / e.sum())


def pc1_orient(ref_vec, ref_cav, other_vecs):
    """PC1 of reference vectors (rows), sign by correlation of its projection with tracker cavity shrinkage (no disease labels). Returns
    the projection function oriented so that larger = more abnormal (less shrinkage-like)."""
    mu, sd = ref_vec.mean(0), ref_vec.std(0) + 1e-8
    w = np.linalg.svd((ref_vec - mu) / sd, full_matrices=False)[2][0]
    sign = np.sign(np.corrcoef(((ref_vec - mu) / sd) @ w, 1 - ref_cav)[0, 1])
    return lambda v: -sign * (((v - mu) / sd) @ w)


def boot_ci(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); v = []
    for _ in range(n):
        i = rng.choice(idx, len(idx))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def main(prefix):
    va, tr = load(CFG, "VAL", 500), load(CFG, "TRAIN", 3100)
    # load every array once: indexing an NpzFile inside a loop re-reads the whole array each time
    fv = dict(np.load("data/cache/fields_psax_val.npz")); fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); ls = dict(np.load("data/cache/lesions_psax.npz"))
    vi, ri = fv["idx"], fr["idx"]; segs_v, segs_r = setup(va, vi), setup(tr, ri)
    segs_l = setup(va, ls["source"])
    ef = va["ef"][vi]; keep = (ef < 40) | (ef >= 50); y = (ef < 40)[keep]
    cav_v = np.array([cav_ratio(va["ed"][i], fv["fields"][k]) for k, i in enumerate(vi)]); cav_r = np.array([cav_ratio(tr["ed"][i], fr["fields"][k]) for k, i in enumerate(ri)])
    # strain features for the raw-strain baseline localiser (ref normals + lesion videos)
    SF_r = np.stack([strain_feats(fr["fields"][k], segs_r[k])[:, -1] for k in range(len(ri))])  # (Nr,S,3)
    SF_l = np.stack([strain_feats(ls["fields"][k], segs_l[k])[:, -1] for k in range(len(ls["source"]))])
    # per-sector strain z, pooled PC1 oriented by cavity shrinkage -> abnormality per sector
    mu_s, sd_s = SF_r.mean(0), SF_r.std(0) + 1e-8
    pool = ((SF_r - mu_s) / sd_s).reshape(-1, 3); w = np.linalg.svd(pool - pool.mean(0), full_matrices=False)[2][0]
    sign = np.sign(np.corrcoef((((SF_r - mu_s) / sd_s) @ w).mean(1), 1 - cav_r)[0, 1]); strain_loc = lambda sf: -sign * (((sf - mu_s) / sd_s) @ w)  # (N,S)
    rows = []
    # global comparators on the same val videos
    ft, fvv = load_feats("psaxR_train"), load_feats("psaxR_val"); nt = ft["ef"] >= 50
    rd = reduced_deformation(ft["feats"][nt], ft["cav"][nt], fvv["feats"])
    base = {"tracked cavity-area ratio": cav_v, "raw reduced-deformation score": rd[vi] if len(rd) != len(vi) else rd}
    for k, v in base.items():
        a = roc_auc_score(y, v[keep]); lo, hi = boot_ci(y, v[keep]); rows.append(dict(kind="baseline", seed=-1, test="global AUROC", score=k, value=a, lo=lo, hi=hi))
    # localisation with the strain baseline
    def loc_metrics(scores_true_first):  # scores (N,S) larger = more abnormal; lesion sector known
        pass
    true_s, alpha = ls["sector"], ls["alpha"]
    def loc(scores, name, kind, seed):
        top1 = scores.argmax(1) == true_s
        per = np.array([(scores[i, true_s[i]] > np.delete(scores[i], true_s[i])).mean() + 0.5 * (scores[i, true_s[i]] == np.delete(scores[i], true_s[i])).mean() for i in range(len(true_s))])
        for a in (0.5, 0.0, -0.5):
            m = alpha == a; rows.append(dict(kind=kind, seed=seed, test=f"localisation alpha={a}", score=name, value=float(top1[m].mean()), lo=float(per[m].mean()), hi=np.nan))
    loc(strain_loc(SF_l), "oriented raw-strain baseline (top-1 | mean lesion-vs-others AUC in lo)", "baseline", -1)
    for kind in ("shared", "independent"):
        for seed in range(3):
            path = Path(f"runs/ln_{kind}_s{seed}/model.pt")
            if not path.exists():
                continue
            heads = LocalHeads(kind, 6, 4).cuda(); heads.load_state_dict(torch.load(path)); heads.eval()
            Qv = np.stack([qtraj(heads, va["cycle"][i], segs_v[k][0], fv["fields"][k]) for k, i in enumerate(vi)])
            Qr = np.stack([qtraj(heads, tr["cycle"][i], segs_r[k][0], fr["fields"][k]) for k, i in enumerate(ri)])
            Ql = np.stack([qtraj(heads, ls["cycles"][k], segs_l[k][0], ls["fields"][k]) for k in range(len(true_s))])
            brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1)  # (N,S,T-1)
            Br = brk(Qr); mu, sd = Br.mean(0), Br.std(0) + 1e-6
            zv, zl = (brk(Qv) - mu) / sd, (brk(Ql) - mu) / sd
            plan, plan_max = zv.mean((1, 2)), zv.mean(2).max(1)
            dq = lambda Q: (Q[:, :, -1] - Q[:, :, 0]).reshape(len(Q), -1)
            orient = pc1_orient(dq(Qr), cav_r, None); orient_s = None
            # per-sector oriented map for localisation: pooled PC1 over sectors of per-sector delta-q
            Dr = (Qr[:, :, -1] - Qr[:, :, 0]); mu_q, sd_q = Dr.mean(0), Dr.std(0) + 1e-8; pool = ((Dr - mu_q) / sd_q).reshape(-1, Dr.shape[-1])
            wq = np.linalg.svd(pool - pool.mean(0), full_matrices=False)[2][0]; sq = np.sign(np.corrcoef((((Dr - mu_q) / sd_q) @ wq).mean(1), 1 - cav_r)[0, 1])
            oq = lambda Q: -sq * ((((Q[:, :, -1] - Q[:, :, 0]) - mu_q) / sd_q) @ wq)  # (N,S)
            for name, v in (("break, plan direction (larger break = abnormal) [PRIMARY]", plan), ("break max-sector, plan direction", plan_max),
                            ("break reversed direction [exploratory, direction chosen after seeing labels]", -plan), ("oriented PC1 of quantity change (label-free orientation)", orient(dq(Qv)))):
                a = roc_auc_score(y, v[keep]); lo, hi = boot_ci(y, v[keep]); rows.append(dict(kind=kind, seed=seed, test="global AUROC", score=name, value=a, lo=lo, hi=hi))
            loc(zl.mean(2), "break map, plan direction (larger break = lesion) [PRIMARY]", kind, seed)
            loc(-zl.mean(2), "break map, reversed [exploratory]", kind, seed)
            loc(oq(Ql), "oriented PC1 map (label-free orientation)", kind, seed)
            print(kind, seed, "global plan AUROC %.3f | oriented %.3f" % (roc_auc_score(y, plan[keep]), roc_auc_score(y, orient(dq(Qv))[keep])), flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_results.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
    print(df.groupby(["kind", "test", "score"], sort=False)[["value", "lo"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
