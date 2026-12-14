"""TEST (adult EchoNet TEST cell, 600 normal TRAIN windows as reference; configuration frozen on dev: scripts/echo_flag_wasserstein_dev.py): Mahalanobis versus Wasserstein distances for the two-sided flag on echo. One point per video (tracked ED-cavity area ratio `fac`, mean |div D| in the 7-px ring),
so the transport distance between a video and the normal reference sample has closed forms: W2 to a point cloud = sqrt(||x-mu||^2 + tr S) (monotone in the Euclidean distance); per-feature W1 = E|x_j - Y_j|, summed (w1_sum); per-feature W2, root-sum-square (w2_sum).
Tasks (AUROC against normal EF 50-65): high EF (>=70), low EF (<40), both tails, and low EF against EF>=50 (the paper's task). Usage: .venv/bin/python -m scripts.echo_flag_wasserstein_test -> reports/improve2/echo_flag_wasserstein_test.csv"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as A

NAMES = [f"{n}_k{k}" for k in (4, 7, 10) for n in ("absdiv", "absJ1", "mag", "grad", "logJ", "int_mean", "int_std", "int_d")]; IX = NAMES.index("absdiv_k7")
tr = np.load("reports/phase3/ring/adult_train.npz", allow_pickle=True); va = np.load("reports/phase3/ring/adult_test.npz", allow_pickle=True)
Xr = np.c_[tr["fac"], tr["F"][:, IX]]; Xv = np.c_[va["fac"], va["F"][:, IX]]; ef = va["ef"].astype(float); ok = np.isfinite(Xv).all(1); Xv, ef = Xv[ok], ef[ok]; r = np.isfinite(Xr).all(1); Xr = Xr[r]
mu, sd = Xr.mean(0), Xr.std(0) + 1e-9; Zr, Zv = (Xr - mu) / sd, (Xv - mu) / sd; C = np.cov(Zr.T) * 0.7 + 0.3 * np.eye(2)
S = {"maha": np.einsum("ij,ij->i", Zv @ np.linalg.inv(C), Zv), "eucl": (Zv ** 2).sum(1)}
S["w1_sum"] = np.abs(Zv[:, None, :] - Zr[None]).mean(1).sum(1); S["w2_sum"] = np.sqrt(((Zv[:, None, :] - Zr[None]) ** 2).mean(1).sum(1)); S["one-sided (fac)"] = Zv[:, 0] * 0 + Xv[:, 0]
norm = (ef >= 50) & (ef < 65); tasks = {"high EF >=70 vs 50-65": (ef >= 70, norm), "low EF <40 vs 50-65": (ef < 40, norm), "both tails vs 50-65": ((ef >= 70) | (ef < 40), norm), "low EF <40 vs >=50 (paper)": (ef < 40, ef >= 50)}
rng = np.random.default_rng(0); rows = []
for tn, (pos, neg) in tasks.items():
    k = pos | neg; y = pos[k]; row = {"task": tn, "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
    for m, s in S.items():
        row[m] = float(A(y, s[k]))
    bs = []
    for _ in range(500):
        i = rng.integers(0, k.sum(), k.sum()); yy = y[i]
        if yy.min() == yy.max(): continue
        bs.append(A(yy, S["w2_sum"][k][i]) - A(yy, S["maha"][k][i]))
    row["w2_minus_maha_ci"] = f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"; rows.append(row)
df = pd.DataFrame(rows); pd.set_option("display.width", 250); print(df.round(3).to_string(index=False)); df.to_csv("reports/improve2/echo_flag_wasserstein_test.csv", index=False)
