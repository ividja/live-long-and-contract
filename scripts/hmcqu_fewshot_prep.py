"""Label-budget subsets for the HMC-QU few-shot study. Usage: python -m scripts.hmcqu_fewshot_prep
For every budget m in {5, 10, 20, 40, 80} labelled recordings, repeat r in 0..2 and held-out fold k (the 5 folds of data/cache/hmcqu_raw112.npz): m recordings drawn at random from the other 4 folds, stratified by patient label (MI / non-MI, at least one of each).
All methods (our label-free representation + logistic read-out, fine-tuned EchoNet) use the same subsets. Output data/cache/hmcqu_fewshot_subsets.npz: subsets (5 budgets, 3 repeats, 5 folds, 80) int, -1 padded; budgets."""
import sys

import numpy as np

VIEW = sys.argv[1] if len(sys.argv) > 1 else "a4c"; d = np.load("data/cache/hmcqu_raw112.npz" if VIEW == "a4c" else "data/cache/hmcqu_a2c_raw112.npz", allow_pickle=True); L = d["labels"].any(1); fold = d["fold"]; B = [5, 10, 20, 40, 80]; R = 3; S = -np.ones((len(B), R, 5, 80), int)
for bi, m in enumerate(B):
    for r in range(R):
        for k in range(5):
            rng = np.random.default_rng(10000 * m + 100 * r + k); pool = np.nonzero(fold != k)[0]; mi = pool[L[pool]]; non = pool[~L[pool]]; n_mi = int(np.clip(round(m * len(mi) / len(pool)), 1, m - 1))
            idx = np.concatenate([rng.choice(mi, n_mi, replace=False), rng.choice(non, m - n_mi, replace=False)]); S[bi, r, k, :m] = rng.permutation(idx)
np.savez("data/cache/hmcqu_fewshot_subsets.npz" if VIEW == "a4c" else "data/cache/hmcqu_a2c_fewshot_subsets.npz", subsets=S, budgets=np.array(B)); print("saved", S.shape)
