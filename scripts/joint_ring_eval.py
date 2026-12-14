"""Localisation of synthetic lesions by the joint Noether->Penrose ring circuit vs comparators (reports/improve2/PREREG_JOINT.md). Usage: python -m scripts.joint_ring_eval LESIONS.npz OUT_PREFIX
Same lesion set and reference normals for every score. Scores (N,S), larger = more abnormal: ring-circuit residual (joint / seq, 3 seeds), old 'least change' rule (shared heads ln_shared_s0-2),
raw-consensus strain baseline (no learning). Top-1 hit rate (chance 1/6) and mean lesion-vs-other-sectors AUC per severity and pooled; paired bootstrap over lesions vs the comparators."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import CFG, qtraj, setup, strain_feats  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.ring_circuit import RingCircuit  # noqa: E402

lesf, prefix = sys.argv[1:3]
va, tr = load(CFG, "VAL", 500), load(CFG, "TRAIN", 3100); fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); ls = dict(np.load(lesf))
ri = fr["idx"]; segs_r = setup(tr, ri); segs_l = setup(va, ls["source"]); true_s, alpha = ls["sector"], ls["alpha"]; n = len(true_s); print("lesions", n, "ref normals", len(ri), flush=True)


def hit(sc):
    return (sc.argmax(1) == true_s).astype(float)


def auc(sc):
    return np.array([(sc[i, true_s[i]] > np.delete(sc[i], true_s[i])).mean() + 0.5 * (sc[i, true_s[i]] == np.delete(sc[i], true_s[i])).mean() for i in range(n)])


def zmap(R, L):  # per-sector z of scores against the reference normals
    mu, sd = R.mean(0), R.std(0) + 1e-8; return (L - mu) / sd


S = {}
# raw-consensus baseline (no learning)
SF_r = np.stack([strain_feats(fr["fields"][k], segs_r[k])[:, -1] for k in range(len(ri))]); SF_l = np.stack([strain_feats(ls["fields"][k], segs_l[k])[:, -1] for k in range(n)])
def cons_dev(SF):
    out = np.zeros_like(SF)
    for s in range(6):
        out[:, s] = SF[:, s] - np.median(np.delete(SF, s, axis=1), axis=1)
    return out
Dr, Dl = cons_dev(SF_r), cons_dev(SF_l); mu, sd = Dr.mean(0), Dr.std(0) + 1e-8; S["raw consensus strain (no learning)"] = np.linalg.norm((Dl - mu) / sd, axis=-1)
# learned scores
for name, kind in (("ring residual, joint", "joint"), ("ring residual, sequential", "seq"), ("old rule: least change (shared heads)", "old"), ("least-change rule on the JOINT-trained heads", "joint_lc")):
    sc_seeds = []
    for seed in range(3):
        heads = LocalHeads("shared", 6, 4).cuda()
        if kind == "old":
            heads.load_state_dict(torch.load(f"runs/ln_shared_s{seed}/model.pt"))
        elif kind == "joint_lc":
            heads.load_state_dict(torch.load(f"runs/jr_joint_s{seed}/heads.pt"))
        else:
            heads.load_state_dict(torch.load(f"runs/jr_{kind}_s{seed}/heads.pt")); circ = RingCircuit().cuda(); circ.load_state_dict(torch.load(f"runs/jr_{kind}_s{seed}/circuit.pt")); circ.eval()
        heads.eval(); Qr = np.stack([qtraj(heads, tr["cycle"][i], segs_r[k][0], fr["fields"][k]) for k, i in enumerate(ri)]); Ql = np.stack([qtraj(heads, ls["cycles"][k], segs_l[k][0], ls["fields"][k]) for k in range(n)])
        if kind in ("old", "joint_lc"):
            brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1).mean(2); sc = -zmap(brk(Qr), brk(Ql))
        else:
            with torch.no_grad():
                res = lambda Q: circ.residual(torch.from_numpy(Q).float().cuda()).cpu().numpy()
                sc = zmap(res(Qr), res(Ql))
        sc_seeds.append(sc)
    S[name] = np.mean(sc_seeds, 0); S[name + " [per-seed top-1 pooled]"] = np.array([hit(s).mean() for s in sc_seeds])
rows = []; rng = np.random.default_rng(0)
for name, sc in S.items():
    if sc.ndim == 1:
        rows.append(dict(score=name, severity="pooled", top1=float(sc.mean()), auc=np.nan, top1_seed_sd=float(sc.std()))); continue
    h, a = hit(sc), auc(sc)
    rows.append(dict(score=name, severity="pooled", top1=float(h.mean()), auc=float(a.mean())))
    for al in (0.5, 0.0, -0.5):
        m = alpha == al; rows.append(dict(score=name, severity=f"alpha={al}", top1=float(h[m].mean()), auc=float(a[m].mean())))
df = pd.DataFrame(rows); df.to_csv(f"{prefix}_localisation.csv", index=False); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70); print(df.to_string(index=False))
main = "ring residual, joint"; pair = []
for comp in ("old rule: least change (shared heads)", "raw consensus strain (no learning)", "ring residual, sequential", "least-change rule on the JOINT-trained heads"):
    d = [hit(S[main])[j].mean() - hit(S[comp])[j].mean() for j in (rng.choice(n, n) for _ in range(2000))]; pair.append(dict(comparison=f"joint minus {comp}", pooled_top1_diff=round(float(np.mean(d)), 3), lo=round(float(np.percentile(d, 2.5)), 3), hi=round(float(np.percentile(d, 97.5)), 3)))
pd.DataFrame(pair).to_csv(f"{prefix}_paired.csv", index=False); print(pd.DataFrame(pair).to_string(index=False))
