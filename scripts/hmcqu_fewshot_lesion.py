"""Few-shot on HMC-QU: the contour-displacement detector pretrained on synthetic lesions (scripts.lesion_detector) and fine-tuned on m labelled recordings, vs the same network from scratch, vs a logistic read-out on the template z-profile sixths. Usage: python -m scripts.hmcqu_fewshot_lesion
Same subsets / folds / repeats as scripts.hmcqu_fewshot_prep (m = 5..80, 3 repeats, 5 folds); labels = the six segment labels in contour order (septum-left assignment). Fine-tuning: AdamW lr 5e-4, 40 epochs full batch, BCE. Pretrained init of repeat r = lesion_detector seed r.
Output reports/hmcqu/fewshot_lesion.json (patient AUROC, pooled segment AUROC, regional-only AUROC; mean +- sd over repeats)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan; DEV = "cuda"
from scipy.ndimage import gaussian_filter1d  # noqa: E402
tr = np.load("data/cache/contour_adult_train.npz"); hm = np.load("data/cache/contour_hmcqu.npz"); train_w = np.arange(480)


def template(P):
    X = P[np.isfinite(P).all(1)]; Xs = X / X.mean(1, keepdims=True); f = lambda A: (gaussian_filter1d(np.median(A, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(A - np.median(A, 0)), 0), 2) + 1e-6); return f(X), f(Xs)


TP = {k: template(tr[k][train_w]) for k in ("radial", "normal_in")}


def zprof(P, key):
    (mu, sd), (mus, sds) = TP[key]; Q = P / np.nanmean(P, 1, keepdims=True); return np.stack([(mu[None] - P) / sd[None], (mus[None] - Q) / sds[None]], 1)


Xh = np.nan_to_num(np.concatenate([zprof(hm["radial"], "radial"), zprof(hm["normal_in"], "normal_in")], 1)).astype(np.float32)
f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); L = f["labels"][f["ok"]].astype(np.float32); n = len(L); Z = np.load("data/cache/hmcqu_fewshot_subsets.npz"); S, B = Z["subsets"], Z["budgets"]; fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]


class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.f = nn.Sequential(nn.Conv1d(4, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 5, padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(6), nn.Conv1d(32, 1, 1))

    def forward(self, x):
        return self.f(x)[:, 0]


def fit(net, idx, epochs=40):
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-3); X = torch.from_numpy(Xh[idx]).to(DEV); Y = torch.from_numpy(L[idx]).to(DEV)
    for _ in range(epochs):
        loss = nn.functional.binary_cross_entropy_with_logits(net(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    return net


def metrics(P):  # P (n,6) out-of-fold scores
    rel = P - P.mean(1, keepdims=True); return dict(patient=auc(L.any(1), P.mean(1)), pooled=auc(L.ravel(), P.ravel()), regional=auc(L.ravel(), rel.ravel()))


res = {}
for method in ("pretrained on synthetic lesions + fine-tuned", "from scratch", "logistic on template z (sixth means)"):
    res[method] = {}
    for bi, m in enumerate(B):
        vals = []
        for r in range(S.shape[1]):
            P = np.zeros((n, 6))
            for k in range(5):
                tr_i = S[bi, r, k, :m]; te = np.nonzero(fold == k)[0]
                if method.startswith("logistic"):
                    zs = lambda i: Xh[i][:, 3].reshape(len(i), 6, 20).mean(2); Xt = np.stack([zs(tr_i).ravel(), np.tile(np.eye(6), (len(tr_i), 1)).argmax(1)], 1); clf = LogisticRegression(C=1.0, max_iter=2000).fit(np.concatenate([zs(tr_i).reshape(-1, 1), np.tile(np.eye(6), (len(tr_i), 1))], 1), L[tr_i].ravel()); P[te] = clf.predict_proba(np.concatenate([zs(te).reshape(-1, 1), np.tile(np.eye(6), (len(te), 1))], 1))[:, 1].reshape(len(te), 6)
                else:
                    torch.manual_seed(r); net = Net().to(DEV)
                    if method.startswith("pretrained"):
                        net.load_state_dict(torch.load(f"runs/lesion_detector_s{r}.pt"))
                    net = fit(net, tr_i); net.eval()
                    with torch.no_grad():
                        P[te] = net(torch.from_numpy(Xh[te]).to(DEV)).cpu().numpy()
            vals.append(metrics(P))
        v = {k_: [round(float(np.mean([x[k_] for x in vals])), 3), round(float(np.std([x[k_] for x in vals])), 3)] for k_ in ("patient", "pooled", "regional")}; res[method][int(m)] = v; print(method, m, v, flush=True)
json.dump(res, open("reports/hmcqu/fewshot_lesion.json", "w"), indent=1)
