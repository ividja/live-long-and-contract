"""Round 6 ideas 1-3 on the fully automatic adult VAL windows (reports/improve2/PREREG_ROUND6.md). Usage: python -m scripts.round6_eval
Every row is compared with its MATCHED CONTROL (paired bootstrap, full val, 1,000 resamples). Combiners are trained on the 2,500 labelled TRAIN windows (EF labels only inside the combiner); heads and circuits are label-free.
(L) label-free fusion = equal-weight z-sum of the ratio and our score; (S) supervised combiner = ridge / gradient boosting. Output reports/improve2/round6_ideas123.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p2_circuits import DEV, STEPS, Std, patient_split, train  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

T, V = dict(np.load("data/cache/round6_train.npz")), dict(np.load("data/cache/round6_val.npz")); vid = V["video"]; ef = V["ef"]; n = len(ef); k = (ef < 40) | (ef >= 50); y = ef < 40; idx = np.arange(n)
ok_v = np.array([(vid == i).any() for i in range(n)]); ok = ok_v & k


def per_video(p):  # median over a video's windows
    return np.array([np.median(p[vid == i]) if ok_v[i] else np.nan for i in range(n)])


def au(s, sel):
    return roc_auc_score(y[sel & ok], s[sel & ok])


rng = np.random.default_rng(0); ii = np.nonzero(ok)[0]; BI = [rng.choice(ii, len(ii)) for _ in range(1000)]
rows = []


def add(name, score_pv, control_pv, control_name):  # score_pv: per-video score, larger = more abnormal
    d = [roc_auc_score(y[j], score_pv[j]) - roc_auc_score(y[j], control_pv[j]) for j in BI if y[j].min() != y[j].max()]
    rows.append(dict(row=name, dev=round(au(score_pv, idx % 2 == 0), 3), check=round(au(score_pv, idx % 2 == 1), 3), full=round(au(score_pv, idx >= 0), 3), control=control_name, paired=round(float(np.mean(d)), 3), lo=round(float(np.percentile(d, 2.5)), 3), hi=round(float(np.percentile(d, 97.5)), 3)))
    print(rows[-1], flush=True)


def summ(W):
    c = W["wedge"][..., 0]; cv = W["curve"]
    return np.concatenate([c[:, :, -1], c.mean(2), c.min(2), cv[:, [6, 12, 18]]], 1)


def head_feats(W, p):
    q = W["q" + p].astype(np.float32); dq = q[:, :, -1] - q[:, :, 0]; return np.concatenate([dq.mean(1), np.abs(dq).mean(1), dq.std(1), W["brk" + p].mean((1, 2, 3))[:, None]], 1)


def head_score(Wref, W, p):  # label-free: -mean z of the break vs reference windows (train subsample), as everywhere
    b = Wref["brk" + p]; sub = np.random.default_rng(0).permutation(len(b))[:500]; mu, sd = b[sub].mean(0), b[sub].std(0) + 1e-6
    return np.mean([-((W["brk" + p][:, s] - mu[s]) / sd[s]).mean((1, 2)) for s in range(3)], 0)


def ridge(Xtr, Xva):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 14))).fit(Xtr, T["ef"]); return -m.predict(Xva)  # larger = more abnormal


def gbm(Xtr, Xva):
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=1.0, random_state=0).fit(Xtr, T["ef"]); return -m.predict(Xva)


z = lambda a: (a - np.nanmean(a)) / np.nanstd(a)
ratio_pv = per_video(V["r"]); R_tr, R_va = T["r"][:, None], V["r"][:, None]
add("[tracker only] ratio (baseline)", ratio_pv, ratio_pv, "-")
# ---- idea 1: Penrose curve circuit (label-free autoencoder on the wedge-area curves), latent summaries
curves_tr = T["wedge"][..., :1]; fit, inner = patient_split(np.arange(len(curves_tr)).astype(str), np.arange(len(curves_tr)), 0.2, np.random.default_rng(100)); std = Std(curves_tr[fit]); Tt = lambda a: torch.from_numpy(std(a)).float().to(DEV)
torch.manual_seed(0); circ = make_model("shared", 6, f=1).to(DEV); train(circ, Tt(curves_tr[fit]), Tt(curves_tr[inner]), STEPS)
def latent(W):
    with torch.no_grad():
        q = circ(Tt(W["wedge"][..., :1]))[1].cpu().numpy()  # (N,S,K)
    return np.concatenate([q.mean(1), q.min(1), q.max(1)], 1)
L_tr, L_va = latent(T), latent(V); raw_tr, raw_va = summ(T), summ(V)
s_circ = ridge(np.hstack([R_tr, L_tr]), np.hstack([R_va, L_va])); s_raw = ridge(np.hstack([R_tr, raw_tr]), np.hstack([R_va, raw_va]))
add("idea 1 (S): ridge [ratio + curve-circuit latent]", per_video(s_circ), per_video(s_raw), "ridge [ratio + raw curve summaries]")
add("idea 1 (S): ridge [ratio + curve-circuit latent]", per_video(s_circ), ratio_pv, "ratio")
add("control: ridge [ratio + raw curve summaries]", per_video(s_raw), ratio_pv, "ratio")
# label-free circuit score: first PC of the latent oriented by tracked shrinkage (no labels), fused with the ratio
pc = np.linalg.svd(StandardScaler().fit(L_tr).transform(L_tr) - 0, full_matrices=False)[2][0]; sc = StandardScaler().fit(L_tr); proj_tr = sc.transform(L_tr) @ pc; sign = np.sign(np.corrcoef(proj_tr, 1 - T["r"])[0, 1]); circ_lf = -sign * (sc.transform(L_va) @ pc)
add("idea 1 (L): z-sum(ratio, label-free curve-circuit score)", per_video(z(V["r"]) + z(circ_lf)), ratio_pv, "ratio")
# ---- idea 2: wall + cavity heads
hc_tr, hc_va, hw_tr, hw_va = head_feats(T, "c"), head_feats(V, "c"), head_feats(T, "w"), head_feats(V, "w")
for name, (a_, b_) in {"cavity heads": (hc_tr, hc_va), "wall heads": (hw_tr, hw_va), "cavity + wall heads": (np.hstack([hc_tr, hw_tr]), np.hstack([hc_va, hw_va]))}.items():
    add(f"idea 2 (S): ridge [ratio + {name}]", per_video(ridge(np.hstack([R_tr, a_]), np.hstack([R_va, b_]))), ratio_pv, "ratio")
for p, nm in (("c", "cavity"), ("w", "wall")):
    add(f"idea 2 (L): z-sum(ratio, {nm}-head score)", per_video(z(V["r"]) + z(head_score(T, V, p))), ratio_pv, "ratio")
add("idea 2 (L): z-sum(ratio, cavity + wall head scores)", per_video(z(V["r"]) + z(head_score(T, V, "c")) + z(head_score(T, V, "w"))), ratio_pv, "ratio")
add("[ours alone] cavity-head score (label-free)", per_video(head_score(T, V, "c")), ratio_pv, "ratio"); add("[ours alone] wall-head score (label-free)", per_video(head_score(T, V, "w")), ratio_pv, "ratio")
# ---- idea 3: quality-gated mixture (gradient boosting)
Q_tr, Q_va = T["quality"], V["quality"]; ours_tr, ours_va = np.hstack([hc_tr, hw_tr, L_tr]), np.hstack([hc_va, hw_va, L_va])
g_ctrl = gbm(np.hstack([R_tr, Q_tr]), np.hstack([R_va, Q_va])); g_ours = gbm(np.hstack([R_tr, Q_tr, ours_tr]), np.hstack([R_va, Q_va, ours_va]))
add("idea 3 (S): GBM [ratio + quality + OUR heads/circuit features]", per_video(g_ours), per_video(g_ctrl), "GBM [ratio + quality]")
add("idea 3 (S): GBM [ratio + quality + OUR heads/circuit features]", per_video(g_ours), ratio_pv, "ratio")
add("control: GBM [ratio + quality]", per_video(g_ctrl), ratio_pv, "ratio")
df = pd.DataFrame(rows); df.to_csv("reports/improve2/round6_ideas123.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); print(df.to_string(index=False))
