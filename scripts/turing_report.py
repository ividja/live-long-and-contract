"""Phase 3 final evaluation (reports/phase3_PREREG.md freeze rule): picks the configuration by mean validation AUROC, scores it ONCE on adult TEST, pediatric A4C TEST and CAMUS TEST (needs TPN_ALLOW_TEST=1), writes reports/phase3/turing_test.csv. Usage: TPN_ALLOW_TEST=1 python -m scripts.turing_report"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.turing_train import Setup  # noqa: E402
from src.boolean.nand_net import NandNet  # noqa: E402

assert os.environ.get("TPN_ALLOW_TEST") == "1"
dev = pd.read_csv("reports/phase3/turing_dev.csv"); cand = dev[dev.method.isin(["hill", "es", "diff"])].groupby(["method", "N"]).val_auroc_student.mean().round(3); print(cand.to_string())
best_v = cand.max(); tied = cand[cand >= best_v - 0.01].reset_index(); tied["cost"] = tied.N * 100 + tied.method.map({"diff": 0, "es": 1, "hill": 2}); pick = tied.sort_values("cost").iloc[0]; method, N = pick.method, int(pick.N); print("FROZEN configuration:", method, N, "(mean val AUROC", best_v, ")")
rng = np.random.default_rng(0)


def ci(y, s):
    bs = [roc_auc_score(y[j], s[j]) for j in (rng.choice(len(y), len(y)) for _ in range(500)) if y[j].min() != y[j].max()]; return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


rows = []
for target, f in (("adult TEST", "data/cache/turing_feats_test.npz"), ("ped A4C TEST", "data/cache/turing_feats_ped_a4c.npz"), ("CAMUS TEST", "data/cache/turing_feats_camus.npz")):
    for te in range(3):
        S = Setup(te, val_file=f); net = NandNet(n_in=32, n_units=N, k_out=4, units_per_q=16, ticks=4, seed=0, device="cuda"); ef = S.ef; k = (ef < 40) | (ef >= 50); y = ef < 40
        outs = {}
        for tag, path in ((method, f"runs/turing_{method}_N{N}_t{te}_s0.pt"), ("random-switch control", f"runs/turing_none_N256_t{te}_s0.pt")):
            ck = torch.load(path, weights_only=False); sw = ck["sw"].to("cuda"); u = np.concatenate([net.forward_hard(S.bits_val[i:i + 4096], sw).cpu().numpy() for i in range(0, len(S.bits_val), 4096)]).reshape(len(ef), 6, 4) if N == 256 or tag == method else None; outs[tag] = S.score(S.from_unit(u))
        s_tea = S.score(S.qval); a_t = roc_auc_score(y[k], s_tea[k]); a_s = roc_auc_score(y[k], outs[method][k]); a_c = roc_auc_score(y[k], outs["random-switch control"][k]); lo, hi = ci(y[k], outs[method][k])
        rows.append(dict(target=target, teacher=te, method=method, N=N, n=int(k.sum()), n_abn=int(y[k].sum()), auroc_teacher=round(a_t, 3), auroc_student=round(a_s, 3), student_ci_lo=round(lo, 3), student_ci_hi=round(hi, 3), auroc_random_switch_control=round(a_c, 3), retention=round(a_s / a_t, 3),
                         retention_above_chance=round((a_s - 0.5) / (a_t - 0.5), 3) if abs(a_t - 0.5) > 0.05 else None, G3_pass=bool(a_s / a_t >= 0.8), spearman_student_vs_teacher=round(float(spearmanr(outs[method], s_tea)[0]), 3)))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv("reports/phase3/turing_test.csv", index=False); pd.set_option("display.width", 260); print(df.drop(columns=["method", "N"]).to_string(index=False)); print(df.groupby("target")[["auroc_teacher", "auroc_student", "auroc_random_switch_control", "retention"]].mean().round(3).to_string())
