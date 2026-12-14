"""Statistics over the 25 source-target cells for the main comparison (seed-averaged AUROC per cell): mean rank, Friedman test, Nemenyi critical difference, paired difference of ours with bootstrap 95% CI over cells, Wilcoxon signed-rank with Holm correction. Cells share data, so p values are descriptive."""
import json
import itertools

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

S = json.load(open("paper/tables/seeds.json"))
ORDER = ["Optical flow (Ours)", "Normal-only autoencoder", "BiomedParse area, all frames", "EchoFM encoder + head", "EchoCLIP encoder + head", "EchoNet R(2+1)D-18", "3D ResNet-18", "ResNet-18 + Transformer", "U-Net, ED/ES masks"]
ORDER = [k for k in ORDER if k in S]
NAMES = {"Optical flow (Ours)": "Optical flow", "Normal-only autoencoder": "Autoencoder", "BiomedParse area, all frames": "BiomedParse area", "Ours (v2 + heads)": "Ours", "EchoFM encoder + head": "EchoFM", "EchoCLIP encoder + head": "EchoCLIP", "EchoNet R(2+1)D-18": "EchoNet", "3D ResNet-18": "3D ResNet", "ResNet-18 + Transformer": "ResNet-Transformer", "U-Net, ED/ES masks": "U-Net"}
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def compute():
    cells = sorted(S[ORDER[0]]["cell_means"]); X = np.array([[S[k]["cell_means"][c] for k in ORDER] for c in cells]); N, K = X.shape
    R = np.array([rankdata(-x) for x in X]); mr = R.mean(0); fr = friedmanchisquare(*X.T); cd = Q05[K] * np.sqrt(K * (K + 1) / (6 * N)); rng = np.random.default_rng(0); out = {"names": [NAMES[k] for k in ORDER], "mean_rank": mr.tolist(), "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue), "cd": float(cd), "N": N, "K": K, "vs": {}}
    ps = []
    for j in range(1, K):
        d = X[:, 0] - X[:, j]; rel = 100 * (X[:, 0] / X[:, j] - 1); bs = [rng.choice(N, N) for _ in range(5000)]
        ci = np.percentile([d[b].mean() for b in bs], [2.5, 97.5]); cir = np.percentile([rel[b].mean() for b in bs], [2.5, 97.5]); p = wilcoxon(X[:, 0], X[:, j]).pvalue; ps.append(p)
        out["vs"][ORDER[j]] = dict(diff=float(d.mean()), ci=ci.tolist(), rel=float(rel.mean()), rel_ci=cir.tolist(), p=float(p))
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order): run = max(run, min(1, (m - rank) * ps[i])); adj[i] = run
    for i, j in enumerate(range(1, K)): out["vs"][ORDER[j]]["p_holm"] = float(adj[i])
    pp = {(i, j): wilcoxon(X[:, i], X[:, j]).pvalue for i, j in itertools.combinations(range(K), 2)}; ks = sorted(pp, key=pp.get); run = 0; H = np.ones((K, K))
    for rank, kk in enumerate(ks): run = max(run, min(1, (len(ks) - rank) * pp[kk])); H[kk] = H[kk[::-1]] = run
    out["pair_holm"] = H.tolist()
    return out


if __name__ == "__main__":
    r = compute(); json.dump(r, open("paper/tables/cell_stats.json", "w"), indent=1); print({k: v for k, v in r.items() if k != "vs"}); [print(k, v) for k, v in r["vs"].items()]
