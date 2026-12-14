"""Review analyses from cached outputs (no training): (1) headline with and without the cross-modality cells, absolute AUROC differences with bootstrap CI over cells; (2) classical optical-flow baseline per cell (source-independent); (3) rank correlation of the tracked area change with EF; (4) HMC-QU regional AUROC with a paired bootstrap over recordings against fine-tuned EchoNet and the position prior.
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_cheap  -> reports/rev_baselines/cheap.json"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AU

DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; ECHO = DS[:4]; S = json.load(open("paper/tables/seeds.json")); rng = np.random.default_rng(0); out = {}
ORDER = ["Optical flow (Ours)", "Ours (v2 + heads)", "Tracker only", "EchoFM encoder + head", "EchoCLIP encoder + head", "EchoNet R(2+1)D-18", "3D ResNet-18", "ResNet-18 + Transformer", "U-Net, ED/ES masks"]
cm = lambda k, s, t: S[k]["cell_means"][str((s, t))]


def cell_auc(sc, ef, g, tgt):
    ok = ~np.isnan(sc); df = pd.DataFrame(dict(s=sc[ok], ef=ef[ok], g=g[ok]))
    if tgt == "acdc":
        df = df.groupby("g").mean()
    k = (df.ef < 40) | (df.ef >= 50); return float(AU(df.ef[k] < 40, df.s[k]))


# (1) subsets of cells
subsets = {"all 25": [(s, t) for s in DS for t in DS], "without echo->MRI": [(s, t) for s in DS for t in DS if not (s in ECHO and t == "acdc")], "without any cross-modality": [(s, t) for s in DS for t in DS if (s == "acdc") == (t == "acdc")], "echo only (16)": [(s, t) for s in ECHO for t in ECHO]}
out["subsets"] = {}
for nm, cells in subsets.items():
    row = {}
    for k in ORDER:
        row[k] = float(np.mean([cm(k, s, t) for s, t in cells]))
    ours = np.array([cm(ORDER[0], s, t) for s, t in cells]); diffs = {}
    for k in [k for k in ORDER[3:] if k in S]:
        d = ours - np.array([cm(k, s, t) for s, t in cells]); bs = [d[rng.choice(len(d), len(d))].mean() for _ in range(5000)]; diffs[k] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]
    out["subsets"][nm] = dict(n=len(cells), mean=row, ours_minus=diffs)
# (2) optical flow (no training; one value per target, same for every source)
of = {}
for t in DS:
    z = np.load(f"reports/rev_baselines/optflow_{t}.npz", allow_pickle=True); of[t] = cell_auc(z["fac"], z["ef"], z["group"], t)  # score: area ratio (high = little contraction = abnormal)
out["optflow_per_target"] = of; out["optflow_mean25"] = float(np.mean([of[t] for s in DS for t in DS]))
# (3) rank correlation of tracked area change (1 - fac) with EF, per cell, seed-averaged
rho = []
for s in DS:
    for t in DS:
        r = []
        for sd in range(5):
            z = np.load(f"reports/phase3/seeds/s{sd}_{s}_{t}.npz", allow_pickle=True); ok = ~np.isnan(z["fac"]); r.append(spearmanr(1 - z["fac"][ok], z["ef"][ok].astype(float)).correlation)
        rho.append(dict(source=s, target=t, rho=float(np.mean(r))))
R = pd.DataFrame(rho); out["spearman_area_ef"] = dict(mean=float(R.rho.mean()), min=float(R.rho.min()), in_domain={t: float(R[(R.source == t) & (R.target == t)].rho.iloc[0]) for t in DS})
# (4) HMC-QU regional AUROC, paired bootstrap over the 160 recordings
L = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True); lab = L["labels"].astype(int); names = [str(n) for n in L["names"]]
reg = lambda S_, idx: AU(lab[idx].ravel(), (S_[idx] - S_[idx].mean(1, keepdims=True)).ravel())
ours = np.mean([np.load(f"reports/hmcqu/seeds/s{s}.npz")["heads6_peak"] for s in range(5)], 0)
ft = []
for f in ["reports/hmcqu/ouyang_cv.csv"] + sorted(glob.glob("reports/hmcqu/ouyang_cv_s*.csv")):
    d = pd.read_csv(f).set_index("name"); ft.append(d.loc[names, [f"seg{i}" for i in range(6)]].values)
ft = np.mean(ft, 0); all_ = np.arange(len(lab)); bsi = [rng.choice(len(lab), len(lab)) for _ in range(2000)]
o_b = np.array([reg(ours, b) for b in bsi]); f_b = np.array([reg(ft, b) for b in bsi])
out["hmcqu_regional"] = dict(ours=float(reg(ours, all_)), ours_ci=np.percentile(o_b, [2.5, 97.5]).tolist(), echonet_ft=float(reg(ft, all_)), echonet_ft_ci=np.percentile(f_b, [2.5, 97.5]).tolist(), diff_ci=np.percentile(o_b - f_b, [2.5, 97.5]).tolist(), p_ours_le_ft=float(np.mean(o_b - f_b <= 0)))
json.dump(out, open("reports/rev_baselines/cheap.json", "w"), indent=1); print(json.dumps(out, indent=1))
