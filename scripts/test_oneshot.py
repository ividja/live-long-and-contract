"""One-shot evaluation of the FROZEN local Noether rule (reports/phase4/PREREGISTRATION.md). Usage:
  python -m scripts.test_oneshot MODE OUT_PREFIX      MODE: val_dryrun (code-path check on val) | test (PSAX folds 8-9; needs TPN_ALLOW_TEST=1)
Global: AUROC (EF<40 vs EF>=50) of -mean_s S[s] per head seed and for the seed-averaged score, patient-cluster bootstrap 95% CI, with
comparators (tracked cavity-area ratio, raw reduced-deformation score fitted on training normals).
Localisation: lesions on normal hearts, predicted sector = argmin_s S[s]; criterion = shared-head 95% interval above 1/6 for all severities
and hypokinetic >= 0.40."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import CFG, cav_ratio, qtraj, setup, strain_feats  # noqa: E402
from scripts.p2_circuits import load_feats, reduced_deformation  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402

MODES = {"val_dryrun": dict(split="VAL", n=500, fields="data/cache/fields_psax_val.npz", lesions="data/cache/lesions_psax_fresh.npz"),
         "test": dict(split="TEST", n=1000, fields="data/cache/fields_psax_test.npz", lesions="data/cache/lesions_psax_test.npz")}
CHANCE = 1 / 6


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def auroc(y, s):
    return float(roc_auc_score(y, s))


def cluster_ci(y, s, groups, n=2000, seed=0):
    """95% CI of AUROC resampling patients (clusters) with replacement."""
    rng = np.random.default_rng(seed); ids = list(groups); out = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.choice(len(ids), len(ids)) for i in [ids[i]]])
        if y[idx].min() != y[idx].max():
            out.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_mean(h, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = [h[rng.choice(len(h), len(h))].mean() for _ in range(n)]
    return float(h.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(mode, prefix):
    cfg = MODES[mode]; data = load(CFG, cfg["split"], cfg["n"]); tr = load(CFG, "TRAIN", 3100)
    F, L = dict(np.load(cfg["fields"])), dict(np.load(cfg["lesions"])); fr = dict(np.load("data/cache/fields_psax_refnormals.npz"))
    vi = F["idx"]; segs_v, segs_r, segs_l = setup(data, vi), setup(tr, fr["idx"]), setup(data, L["source"])
    ef = data["ef"][vi]; patient = np.array([str(p) for p in data["patient"][vi]]) if "patient" in data else np.array([str(k) for k in data["names"][vi]])
    keep = (ef < 40) | (ef >= 50); y = (ef < 40)[keep]; keep_idx = np.nonzero(keep)[0]
    groups = {}
    for j, i in enumerate(keep_idx):
        groups.setdefault(patient[i], []).append(j)
    groups = {k: np.array(v) for k, v in groups.items()}
    print(f"[{mode}] videos {len(vi)}, abnormal {int((ef < 40).sum())}, normal {int((ef >= 50).sum())}, patients {len(set(patient))}, lesion videos {len(L['sector'])}", flush=True)
    rows = []
    # comparators
    cav_v = np.array([cav_ratio(data["ed"][i], F["fields"][k]) for k, i in enumerate(vi)])
    feats_v = np.stack([strain_feats(F["fields"][k], segs_v[k]) for k in range(len(vi))]); ft = load_feats("psaxR_train"); nt = ft["ef"] >= 50
    rd = reduced_deformation(ft["feats"][nt], ft["cav"][nt], feats_v)
    for name, v in (("tracked cavity-area ratio (comparator)", cav_v), ("raw reduced-deformation score (comparator)", rd)):
        lo, hi = cluster_ci(y, v[keep], groups); rows.append(dict(test="global AUROC", method=name, seed=-1, value=auroc(y, v[keep]), lo=lo, hi=hi))
    true_s, alpha = L["sector"], L["alpha"]; hits = {}
    for kind in ("shared", "independent"):
        Sv_all, hit_seed, auc_seed = [], [], []
        for seed in range(3):
            heads = LocalHeads(kind, 6, 4).cuda(); heads.load_state_dict(torch.load(f"runs/ln_{kind}_s{seed}/model.pt")); heads.eval()
            Qr = np.stack([qtraj(heads, tr["cycle"][i], segs_r[k][0], fr["fields"][k]) for k, i in enumerate(fr["idx"])])
            Qv = np.stack([qtraj(heads, data["cycle"][i], segs_v[k][0], F["fields"][k]) for k, i in enumerate(vi)])
            Ql = np.stack([qtraj(heads, L["cycles"][k], segs_l[k][0], L["fields"][k]) for k in range(len(true_s))])
            brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1)
            Br = brk(Qr); mu, sd = Br.mean(0), Br.std(0) + 1e-6
            Sv, Sl = ((brk(Qv) - mu) / sd).mean(2), ((brk(Ql) - mu) / sd).mean(2)
            gscore = -Sv.mean(1); Sv_all.append(gscore)
            lo, hi = cluster_ci(y, gscore[keep], groups); rows.append(dict(test="global AUROC", method=f"{kind} heads, frozen global rule", seed=seed, value=auroc(y, gscore[keep]), lo=lo, hi=hi))
            hit_seed.append((Sl.argmin(1) == true_s).astype(float))
            auc_seed.append(np.array([(Sl[i, true_s[i]] < np.delete(Sl[i], true_s[i])).mean() + 0.5 * (Sl[i, true_s[i]] == np.delete(Sl[i], true_s[i])).mean() for i in range(len(true_s))]))
        avg = np.mean([(g - g.mean()) / g.std() for g in Sv_all], 0)
        lo, hi = cluster_ci(y, avg[keep], groups); rows.append(dict(test="global AUROC", method=f"{kind} heads, frozen global rule, seed-averaged score", seed=-1, value=auroc(y, avg[keep]), lo=lo, hi=hi))
        hits[kind] = (np.mean(hit_seed, 0), np.mean(auc_seed, 0))
    for kind, (h, a_) in hits.items():
        for a in (0.5, 0.0, -0.5):
            m, lo, hi = boot_mean(h[alpha == a]); rows.append(dict(test=f"localisation top-1, alpha={a}", method=f"{kind} heads, frozen rule", seed=-1, value=m, lo=lo, hi=hi))
            m, lo, hi = boot_mean(a_[alpha == a]); rows.append(dict(test=f"localisation lesion-vs-others AUC, alpha={a}", method=f"{kind} heads, frozen rule", seed=-1, value=m, lo=lo, hi=hi))
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_results.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 75); print(df.round(3).to_string(index=False))
    r = df[(df.test.str.startswith("localisation top-1")) & (df.method == "shared heads, frozen rule")]
    ok = bool((r.lo > CHANCE).all() and r[r.test.str.contains("alpha=0.5")].value.iloc[0] >= 0.40)
    print(f"\nLOCALISATION CRITERION (shared heads, interval above chance for all severities and hypokinetic >= 0.40): {'MET' if ok else 'NOT MET'}")
    with open(f"{prefix}_hashes.txt", "w") as f:
        for p in ["scripts/test_oneshot.py", "src/models/local_noether.py", "scripts/local_noether_eval.py", "data/cache/fields_psax_refnormals.npz", cfg["fields"], cfg["lesions"]] + [f"runs/ln_{k}_s{s}/model.pt" for k in ("shared", "independent") for s in range(3)]:
            f.write(f"{sha(p)}  {p}\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
