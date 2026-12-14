"""T5: fixed equal-weight fusion of OUR OWN components' scores on adult val (z-scores over the evaluated half; no weights fitted, no labels used):
circuit learned-quantity score (shared, wedge features), circuit reconstruction top-2 (lower error = abnormal), cavity-reading local heads.
Seed-averaged per component. Reported on the development and check halves, plus fusion with the tracked cavity ratio for reference."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p2_circuits import load_feats  # noqa: E402

V = "data/cache/variants/"


def avg(pattern):
    a = np.mean([np.load(V + pattern.format(s=s)) for s in range(3)], 0); return a


def z(x, idx):
    return (x - x[idx].mean()) / x[idx].std()


def main():
    va = load_feats("adultW_val"); ef = va["ef"]; cav = va["cav"][:, -1]
    comps = {"circuit q-score (shared)": avg("circuit_adultW_shared_s{s}_q.npy"), "circuit reconstruction top-2 (shared)": avg("circuit_adultW_shared_s{s}_rec2.npy"),
             "circuit q-score (grown)": avg("circuit_adultW_grown_s{s}_q.npy"), "local heads, cavity wedge": avg("heads_cavity_s{s}_score.npy"), "local heads, wall": avg("heads_wall_s{s}_score.npy")}
    combos = {"heads cavity + circuit q (shared)": ["local heads, cavity wedge", "circuit q-score (shared)"],
              "heads cavity + circuit reconstruction": ["local heads, cavity wedge", "circuit reconstruction top-2 (shared)"],
              "circuit q + circuit reconstruction": ["circuit q-score (shared)", "circuit reconstruction top-2 (shared)"],
              "all three of our components": ["local heads, cavity wedge", "circuit q-score (shared)", "circuit reconstruction top-2 (shared)"]}
    H = {"dev": np.arange(0, len(ef), 2), "check": np.arange(1, len(ef), 2)}
    def au(idx, s):
        e = ef[idx]; k = (e < 40) | (e >= 50); return roc_auc_score(e[k] < 40, s[idx][k])
    print(f"{'score':52} dev    check")
    for n, s in comps.items():
        print(f"{n:52}", " ".join(f"{au(i, s):.3f}" for i in H.values()))
    for n, parts in combos.items():
        row = []
        for h, i in H.items():
            f = sum(z(comps[p], i) for p in parts); row.append(au(i, f))
        print(f"FUSED {n:46}", " ".join(f"{v:.3f}" for v in row))
    for n, parts in combos.items():
        row = []
        for h, i in H.items():
            f = sum(z(comps[p], i) for p in parts) + z(cav, i); row.append(au(i, f))
        print(f"+ tracked cavity ratio: {n:36}", " ".join(f"{v:.3f}" for v in row))
    print(f"{'tracked cavity ratio alone (reference)':52}", " ".join(f"{au(i, cav):.3f}" for i in H.values()))


if __name__ == "__main__":
    main()
