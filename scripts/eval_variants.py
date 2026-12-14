"""Evaluate saved variant scores (per-video tracked ES/ED cavity ratio; larger = less shrinkage = abnormal) on the development or check half.
Usage: python -m scripts.eval_variants HALF NAME[:SIGN] ...   (HALF dev|check; NAME 'a+b' = equal-weight z-sum of saved arrays a and b)
Reports AUROC (EF<40 vs >=50), Spearman rho with EF (evaluation only) and the paired bootstrap difference in AUROC vs the first name."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load  # noqa: E402


def getscore(spec, half):
    parts = []
    for p in spec.split("+"):
        a = np.load(f"data/cache/variants/{p}{'@check' if half == 'check' else ''}.npy"); parts.append(a)
    return sum((a - a.mean()) / a.std() for a in parts) if len(parts) > 1 else parts[0]


def main(half, *specs):
    va = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "VAL", 1300); idx = np.arange(1 if half == "check" else 0, len(va["ef"]), 2)
    ef = va["ef"][idx]; keep = (ef < 40) | (ef >= 50); y = (ef < 40)[keep]; ki = np.nonzero(keep)[0]; rng = np.random.default_rng(0)
    boots = [rng.choice(ki, len(ki)) for _ in range(2000)]; yy = ef < 40
    ref = None
    print(f"{half} half: {len(idx)} videos, {int((ef<40).sum())} abnormal, {int((ef>=50).sum())} normal")
    for sp in specs:
        s = getscore(sp, half); a = roc_auc_score(y, s[keep]); rho = spearmanr(-s, ef)[0]
        if ref is None:
            ref = s; extra = ""
        else:
            d = np.array([roc_auc_score(yy[b], s[b]) - roc_auc_score(yy[b], ref[b]) for b in boots if yy[b].min() != yy[b].max()])
            extra = f"  diff vs first {a - roc_auc_score(y, ref[keep]):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
        print(f"{sp:38} AUROC {a:.3f}  Spearman(shrink, EF) {rho:.3f}{extra}")


if __name__ == "__main__":
    main(*sys.argv[1:])
