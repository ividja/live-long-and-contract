"""Pre-registered confirmation (reports/phase4/PREREGISTRATION.md): localisation by the FROZEN rule on fresh synthetic lesions.
Usage: python -m scripts.local_noether_confirm LESIONS.npz OUT_PREFIX
Rule: sector score S[s] = mean_t z[s,t] of the break ||q[s,t]-q[s,0]|| (z vs 500 normal reference hearts); predicted lesion = argmin_s S[s].
Success: 95% bootstrap interval (over hearts) above chance 1/6 for all three severities and hypokinetic point estimate >= 0.40."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import CFG, qtraj, setup, strain_feats  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402

CHANCE = 1 / 6


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def boot(hit, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(hit)); m = [hit[rng.choice(idx, len(idx))].mean() for _ in range(n)]
    return float(hit.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(lesions, prefix):
    va, tr = load(CFG, "VAL", 500), load(CFG, "TRAIN", 3100)
    fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); ls = dict(np.load(lesions))
    segs_r, segs_l = setup(tr, fr["idx"]), setup(va, ls["source"]); true_s, alpha = ls["sector"], ls["alpha"]
    # record what was frozen
    files = ["src/models/local_noether.py", "scripts/train_local_noether.py", "scripts/cache_fields.py", "scripts/make_lesions.py", "scripts/local_noether_eval.py", "scripts/local_noether_confirm.py",
             "data/cache/fields_psax_refnormals.npz", lesions] + [f"runs/ln_{k}_s{s}/model.pt" for k in ("shared", "independent") for s in range(3)]
    Path("reports/phase4").mkdir(exist_ok=True)
    with open("reports/phase4/confirmation_hashes.txt", "w") as f:
        for p in files:
            f.write(f"{sha(p)}  {p}  (modified {pd.Timestamp(Path(p).stat().st_mtime, unit='s')})\n")
    # baselines defined in the pre-registration
    SF_r = np.stack([strain_feats(fr["fields"][k], segs_r[k])[:, -1] for k in range(len(fr["idx"]))]); SF_l = np.stack([strain_feats(ls["fields"][k], segs_l[k])[:, -1] for k in range(len(true_s))])
    Z = (SF_l - SF_r.mean(0)) / (SF_r.std(0) + 1e-8)
    scores = {"strain baseline (a): two-sided combined |z|": np.sqrt((Z ** 2).sum(-1)), "strain baseline (b): lower radial-strain z = lesion": -Z[..., 1]}
    hits = {}
    for name, sc in scores.items():
        hits[(name, "-")] = (sc.argmax(1) == true_s).astype(float)
    rows = []
    for kind in ("shared", "independent"):
        per_seed_min, per_seed_max, per_seed_auc = [], [], []
        for seed in range(3):
            heads = LocalHeads(kind, 6, 4).cuda(); heads.load_state_dict(torch.load(f"runs/ln_{kind}_s{seed}/model.pt")); heads.eval()
            Qr = np.stack([qtraj(heads, tr["cycle"][i], segs_r[k][0], fr["fields"][k]) for k, i in enumerate(fr["idx"])])
            Ql = np.stack([qtraj(heads, ls["cycles"][k], segs_l[k][0], ls["fields"][k]) for k in range(len(true_s))])
            brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1)
            Br = brk(Qr); z = (brk(Ql) - Br.mean(0)) / (Br.std(0) + 1e-6); S = z.mean(2)  # (N,S)
            per_seed_min.append((S.argmin(1) == true_s).astype(float)); per_seed_max.append((S.argmax(1) == true_s).astype(float))
            per_seed_auc.append(np.array([(S[i, true_s[i]] < np.delete(S[i], true_s[i])).mean() + 0.5 * (S[i, true_s[i]] == np.delete(S[i], true_s[i])).mean() for i in range(len(true_s))]))
        hits[(f"{kind} heads: FROZEN RULE (argmin)", "rule")] = np.mean(per_seed_min, 0)
        hits[(f"{kind} heads: plan direction (argmax)", "plan")] = np.mean(per_seed_max, 0)
        hits[(f"{kind} heads: lesion-vs-others AUC of frozen rule", "auc")] = np.mean(per_seed_auc, 0)
    for (name, tag), h in hits.items():
        for a in (0.5, 0.0, -0.5):
            m, lo, hi = boot(h[alpha == a]); rows.append(dict(method=name, alpha=a, value=m, lo=lo, hi=hi, n=int((alpha == a).sum())))
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_confirmation.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
    print(df.round(3).to_string(index=False))
    r = df[df.method.str.startswith("shared heads: FROZEN")].set_index("alpha")
    ok = bool((r.lo > CHANCE).all() and r.loc[0.5, "value"] >= 0.40)
    print(f"\nPRE-REGISTERED SUCCESS CRITERION (shared heads, interval above chance for all severities and hypokinetic >= 0.40): {'MET' if ok else 'NOT MET'}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
