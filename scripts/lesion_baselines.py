"""Fairer raw-strain baselines for the lesion localisation test (PSAX): per-sector z-scores of the final-frame tracker features
[log det J, strain along radial u, strain across v] against normal reference hearts, per sector. Reports top-1 hit rate and mean
lesion-vs-others AUC (chance 1/6 and 0.5) for: two-sided |z| (no sign needed), each single feature two-sided, and the one-sided
directions (flagged: direction picked after the fact = exploratory, like the reversed head result)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import CFG, setup, strain_feats  # noqa: E402
from scripts.train_baseline import load  # noqa: E402


def main():
    va, tr = load(CFG, "VAL", 500), load(CFG, "TRAIN", 3100)
    fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); ls = dict(np.load("data/cache/lesions_psax.npz"))
    segs_r, segs_l = setup(tr, fr["idx"]), setup(va, ls["source"])
    SF_r = np.stack([strain_feats(fr["fields"][k], segs_r[k])[:, -1] for k in range(len(fr["idx"]))])
    SF_l = np.stack([strain_feats(ls["fields"][k], segs_l[k])[:, -1] for k in range(len(ls["sector"]))])
    mu, sd = SF_r.mean(0), SF_r.std(0) + 1e-8; Z = (SF_l - mu) / sd  # (N,S,3)
    true_s, alpha = ls["sector"], ls["alpha"]
    def report(name, sc):
        top1 = sc.argmax(1) == true_s
        auc = np.array([(sc[i, true_s[i]] > np.delete(sc[i], true_s[i])).mean() + 0.5 * (sc[i, true_s[i]] == np.delete(sc[i], true_s[i])).mean() for i in range(len(true_s))])
        print(f"{name:52}" + "  ".join(f"a={a:+.1f}: top1 {top1[alpha == a].mean():.2f} auc {auc[alpha == a].mean():.2f}" for a in (0.5, 0.0, -0.5)))
    report("two-sided combined |z| (sqrt sum z^2), no sign", np.sqrt((Z ** 2).sum(-1)))
    for k, n in enumerate(["logdetJ", "strain along u (radial)", "strain across v (tangential)"]):
        report(f"two-sided |z| {n}", np.abs(Z[..., k]))
    for k, n in enumerate(["logdetJ", "strain along u", "strain across v"]):
        report(f"[exploratory] one-sided +z {n}", Z[..., k]); report(f"[exploratory] one-sided -z {n}", -Z[..., k])


if __name__ == "__main__":
    main()
