"""Do the learned g5 quantities add anything on top of the refined tracker? (adult A4C val, label-free scores)
Usage: python -m scripts.noether_eval
For each g5 seed: g trajectory per video (head reads frames x ED-only wall mask), scores:
  dg_mag   : ||g_ES - g_ED|| (plan's 'break' direction: larger change = abnormal)
  dg_max   : max_t ||g_t - g_ED||
  dg_pc1   : first PC of (g_ES - g_ED), sign set by the tracker's cavity shrinkage on normal training hearts (no disease labels)
  traj_pc1 : first PC of the whole centred trajectory, oriented the same way
Then fixed equal-weight combination with the tracked cavity-area ratio (z-scores from normal training hearts)."""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import dilate, load  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402

CFG = {"dataset": "echonet", "data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}


@torch.no_grad()
def g_traj(head, data, masked=True):
    out = []
    for i in range(len(data["cycle"])):
        x = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()[:, None]
        if masked:  # ED-only region (the head was trained on the dilated ED+ES union, which is nearly the same region)
            x = x * torch.from_numpy(dilate(data["ed"][i], 7).astype(np.float32)).cuda()[None, None]
        out.append(head(x).cpu().numpy())
    return np.stack(out)  # (N,25,4)


def auroc(ef, s):
    keep = (ef < 40) | (ef >= 50)
    return float(roc_auc_score(ef[keep] < 40, s[keep]))


def pc1(train, val):
    mu = train.mean(0); sd = train.std(0) + 1e-8
    w = np.linalg.svd((train - mu) / sd, full_matrices=False)[2][0]
    return ((train - mu) / sd) @ w, ((val - mu) / sd) @ w


def main():
    va, tr = load(CFG, "VAL", 1300), load(CFG, "TRAIN", 2500)
    fv = np.load("data/cache/feats_adultR_val.npz", allow_pickle=True); ft = np.load("data/cache/feats_adultR_train.npz", allow_pickle=True)
    assert [str(k) for k in fv["key"]] == [str(k) for k in va["names"]] and [str(k) for k in ft["key"]] == [str(k) for k in tr["names"]]
    ef_v, ef_t = va["ef"], tr["ef"]; nt = ef_t >= 50
    cav_v, cav_t = fv["cav"][:, -1], ft["cav"][:, -1]
    keep = (ef_v < 40) | (ef_v >= 50); y = ef_v < 40
    zc_t = (cav_t[nt].mean(), cav_t[nt].std()); zcav = (cav_v - zc_t[0]) / zc_t[1]  # abnormal-direction z of the tracker-only score
    rng = np.random.default_rng(0); idx = np.nonzero(keep)[0]; boots = [rng.choice(idx, len(idx)) for _ in range(1000)]
    print(f"tracker-only cavity ratio AUROC {auroc(ef_v, cav_v):.3f}")
    res = {}
    for seed in range(3):
        ck = torch.load(f"runs/g5_s{seed}/model.pt"); head = ConsHead(k=4).cuda(); head.load_state_dict(ck["head"]); head.eval()
        Gv, Gt = g_traj(head, va), g_traj(head, tr)
        d_v, d_t = Gv[:, -1] - Gv[:, 0], Gt[:, -1] - Gt[:, 0]
        mag_v, mag_t = np.linalg.norm(d_v, axis=1), np.linalg.norm(d_t, axis=1)
        max_v = np.linalg.norm(Gv - Gv[:, :1], axis=2).max(1)
        s = {"dg_mag (larger change = abnormal)": mag_v, "dg_max (larger change = abnormal)": max_v}
        for name, (a_t, a_v) in {"dg_pc1": pc1(d_t[nt], d_v), "traj_pc1": pc1((Gt - Gt[:, :1]).reshape(len(Gt), -1)[nt], (Gv - Gv[:, :1]).reshape(len(Gv), -1))}.items():
            # orient with the tracker's cavity shrinkage on normal TRAIN hearts: higher score = more shrinkage-like = healthier
            a_tt = pc1(d_t[nt] if name == "dg_pc1" else (Gt - Gt[:, :1]).reshape(len(Gt), -1)[nt], d_v if name == "dg_pc1" else (Gv - Gv[:, :1]).reshape(len(Gv), -1))[0]
            sign = np.sign(np.corrcoef(a_tt, 1 - cav_t[nt])[0, 1]); s[f"{name} (oriented by cavity shrinkage)"] = -sign * a_v
        gz = {}
        for k, v in s.items():
            row = {"auroc": auroc(ef_v, v), "corr_with_cavity_ratio": float(np.corrcoef(v, cav_v)[0, 1])}
            comb = zcav + (v - v.mean()) / v.std()  # fixed equal weight; both terms point in the "abnormal" direction as defined above
            row["auroc_combined_with_cavity"] = auroc(ef_v, comb)
            dd = np.array([roc_auc_score(y[b], comb[b]) - roc_auc_score(y[b], cav_v[b]) for b in boots])
            row["combined_minus_cavity"] = (float(row["auroc_combined_with_cavity"] - auroc(ef_v, cav_v)), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)))
            res[(seed, k)] = row
    import pandas as pd
    df = pd.DataFrame([{"seed": s, "score": k, **{kk: vv for kk, vv in r.items() if kk != "combined_minus_cavity"}, "diff": r["combined_minus_cavity"][0], "diff_lo": r["combined_minus_cavity"][1], "diff_hi": r["combined_minus_cavity"][2]} for (s, k), r in res.items()])
    df.to_csv("reports/phase1/noether_detection.csv", index=False)
    pd.set_option("display.width", 250); print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
