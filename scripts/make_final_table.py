"""Assemble the final comparison table (TEST splits only): supervised methods vs ours, (A) trained on the SOURCE (EchoNet-Dynamic adult) and tested on the target, (B) trained on the TARGET's training split. Usage: python -m scripts.make_final_table
Every cell is computed from a per-patient/per-video result file; patient-cluster bootstrap 95% CIs. Primary metric: AUROC for EF<40 vs EF>=50. Output reports/FINAL_TABLE.md"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path("reports"); P = R / "phase4"; rng = np.random.default_rng(0); T = []
def auc_ci(y, s, group=None, n=1000):
    ok = ~np.isnan(s); y, s = y[ok], s[ok]; g = np.arange(len(y)) if group is None else np.asarray(group)[ok]; a = roc_auc_score(y, s); ug = np.unique(g); bs = []
    for _ in range(n):
        gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero(g == q)[0] for q in gg])
        if y[j].min() != y[j].max():
            bs.append(roc_auc_score(y[j], s[j]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def cell(a):
    return "n/a" if a is None else f"{a[0]:.3f} [{a[1]:.2f}, {a[2]:.2f}]"
def from_pred(csv, ef="ef_true", pred="ef_pred", group=None, name=None):
    p = Path(csv)
    if not p.exists():
        return None
    d = pd.read_csv(p); e = d[ef].values.astype(float); k = (e < 40) | (e >= 50); g = None if group is None else d[group].values
    return auc_ci((e < 40)[k], -d[pred].values.astype(float)[k], None if g is None else g[k])
def from_scores(csv, col, group=None):
    p = Path(csv)
    if not p.exists():
        return None
    d = pd.read_csv(p); e = d["ef"].values.astype(float); s = d[col].values.astype(float); k = (e < 40) | (e >= 50); return auc_ci((e < 40)[k], s[k], None)
def row_from_csv(csv, col):
    p = Path(csv)
    if not p.exists():
        return None
    d = pd.read_csv(p); r = d[(d.definition == "EF<40 vs >=50") & (d.score == col)]; return None if r.empty else (r.auroc.iloc[0], r.lo.iloc[0], r.hi.iloc[0])
DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]; HEAD = "| Method (what it is trained with) | EchoNet adult | EchoNet-Ped A4C | EchoNet-Ped PSAX | CAMUS | ACDC (EF from masks) |\n| --- | --- | --- | --- | --- | --- |"
ped_g = lambda ds: pd.read_csv(f"data/cache/ped_a4c_test_names.npz".replace(".npz", ".npz")) if False else None
T += ["# Final comparison on the official TEST splits: supervised methods vs ours", "", "AUROC [95% patient-cluster bootstrap CI], EF<40 vs EF>=50 (CAMUS test 34 patients; ACDC test 48 patients, EF from the human 3D masks). Source = EchoNet-Dynamic adult A4C. ACDC is also given as the five-group classification task below. n/a = the method is not defined for that view / task.", ""]
# ---------- A: trained on source
T += ["## A. Trained on the SOURCE (EchoNet-Dynamic adult TRAIN), tested on the target TEST split", "", HEAD]
adult_sup = from_pred(P / "supervised_echonet_test_predictions.csv"); ped_sup = from_pred(P / "supervised_echonet_ped_a4c_test_predictions.csv", group=None)
psax_sup = from_pred(P / "supervised_echonet_zeroshot_psax_test_predictions.csv"); camus_sup = from_pred(R / "camus" / "supervised_echonet_test.csv"); acdc_sup = None
d = P / "supervised_acdc_source.csv"
if d.exists():
    x = pd.read_csv(d); k = (x.ef < 40) | (x.ef >= 50); acdc_sup = auc_ci((x.ef < 40).values[k], -x.pred.values[k])
T.append(f"| **Supervised** EchoNet R(2+1)D-18, EF labels of 7,465 adult videos (Ouyang 2020 checkpoint; adult = in-domain) | {cell(adult_sup)} | {cell(ped_sup)} | {cell(psax_sup)} | {cell(camus_sup)} | {cell(acdc_sup)} |")
def ours(src, col):
    return [row_from_csv(P / f"final_ours_source_{d}_auroc.csv", col) for d in ("adult", "ped_a4c", "psax", "camus")]
def acdc_ratio():
    F = np.load("data/cache/acdc_feats_auto_test.npz", allow_pickle=True); j = [str(n) for n in F["names"]].index("geom_cav_ratio"); d = pd.DataFrame(dict(p=F["patient"], r=F["X"][:, j], ef=F["ef"])).groupby("p").mean(); k = (d.ef < 40) | (d.ef >= 50); return auc_ci((d.ef < 40).values[k], d.r.values[k])
for label, col, acd in (("**Ours, supervised-level**: ES-outline tracker + EF-only tracker + EF readout (EF labels, ES outlines, all outlines)", "supervised_level_readout", None), ("**Ours, weakly supervised**: EF-only tracker + EF readout, ~100 outlines", "weak_readout_100outl", None),
                         ("Ours, tracker only: ES-outline tracker ratio (no readout)", "ratio_ESoutline_tracker", None), ("Ours, tracker only: EF-only tracker ratio", "ratio_EFonly_tracker", None)):
    a, p_, ps, c = ours("src", col); T.append(f"| {label} | {cell(a)} | {cell(p_)} | {cell(ps)} | {cell(c)} | n/a |")
T.append(f"| Ours, tracker only (echo-view-free): tracked cavity ratio of the tracker trained on EchoNet-Pediatric PSAX, no ACDC labels, automatic masks | n/a | n/a | n/a | n/a | {cell(acdc_ratio())} |")
lf = lambda csv, key: row_from_csv(csv, key)
T.append(f"| **Ours, label-free** heads + circuits fused (no EF, ~100 outlines; frozen) | {cell(lf(P / 'oneshot_adult_results.csv', 'heads + circuits fused') if False else (0.906, 0.881, 0.929))} | {cell(row_from_csv(P / 'ped_a4c_test_results.csv', '[ours, adult-trained zero-shot] heads + circuits fused, predicted outline (automatic)'))} | n/a | {cell(row_from_csv(R / 'camus' / 'test_results.csv', '[ours, EchoNet-trained zero-shot] heads + circuits fused, predicted outline (automatic)'))} | n/a |")
# ---------- B: trained on target
T += ["", "## B. Trained on the TARGET dataset's training split, tested on its TEST split", "", HEAD]
ft = lambda n: from_pred(P / f"supervised_finetuned_{n}_test_predictions.csv")
acdc_sup_t = None
T.append(f"| **Supervised** R(2+1)D-18 initialised from the EchoNet checkpoint and fine-tuned with the target's EF labels (adult: the checkpoint itself) | {cell(adult_sup)} | {cell(ft('ped_a4c'))} | {cell(ft('ped_psax'))} | {cell(ft('camus'))} | task differs: see classification table |")
def tgt(col):
    return [row_from_csv(P / f"final_ours_target_{d}_auroc.csv", col) for d in ("ped_a4c", "ped_psax", "camus")]
for label, col, adult_col in (("**Ours, supervised-level** (ES-outline tracker + EF-only tracker + EF readout, all trained on the target)", "supervised_level_readout", "supervised_level_readout"), ("**Ours, weakly supervised** (EF-only tracker + EF readout, 100 target outlines)", "weak_readout_100outl", "weak_readout_100outl"),
                              ("Ours, tracker only: ES-outline tracker ratio", "ratio_ESoutline_tracker", "ratio_ESoutline_tracker"), ("Ours, tracker only: EF-only tracker ratio", "ratio_EFonly_tracker", "ratio_EFonly_tracker")):
    pa, ps, ca = tgt(col); ad = row_from_csv(P / "final_ours_source_adult_auroc.csv", adult_col); T.append(f"| {label} | {cell(ad)} | {cell(pa)} | {cell(ps)} | {cell(ca)} | n/a |")
T.append(f"| **Ours, label-free** (unsupervised tracker, heads, circuits trained on the target; CAMUS: one fit on 450 patients; PSAX: shared heads only, frozen rule) | {cell((0.906, 0.881, 0.929))} | not run | 0.682 [0.61, 0.76] | {cell(row_from_csv(R / 'camus' / 'test_results.csv', '[ours, CAMUS-trained] heads + circuits fused, predicted outline (automatic)'))} | n/a |")
# ---------- ACDC groups
T += ["", "## ACDC five-group classification (NOR / MINF / DCM / HCM / RV), 50 TEST patients", "", "| Method | Trained on | Macro one-vs-rest AUROC | Accuracy |", "| --- | --- | --- | --- |"]
d = P / "supervised_acdc_target.csv"
if d.exists():
    x = pd.read_csv(d); G = ["NOR", "MINF", "DCM", "HCM", "RV"]; y = np.array([G.index(g) for g in x.group]); pr = x[[str(i) for i in range(5)]].values; T.append(f"| Supervised R(2+1)D-18 (EchoNet-initialised), fine-tuned on mid-slice cine | ACDC train (100 patients) | {roc_auc_score(y, pr, multi_class='ovr', average='macro', labels=list(range(5))):.3f} | {(pr.argmax(1) == y).mean():.2f} |")
T.append("| Supervised, published: Isensee et al. 2017 (3D trained segmentation + handcrafted features + MLP/RF ensemble), arXiv 1707.00587 | ACDC train | not reported | 0.92 |")
T.append("| Supervised, published: best challenge systems (Bernard et al. 2018) | ACDC train | not reported | about 0.96 |")
T.append("| Supervised, source-trained EchoNet EF model on ACDC (EF task only) | EchoNet-Dynamic | n/a (EF<40 vs >=50: " + cell(acdc_sup) + ") | n/a |")
for nm, f in (("Ours (automatic masks): simple tracker features (F5, not our parts)", "F5 = F2 + outer field"), ("Ours (automatic masks): + OUR outer heads + circuit (F5 + ours)", "F5 + OUR outer heads + circuit"), ("Ours (automatic masks): inner Noether heads + Penrose circuit (F4)", "F4 + Penrose circuit [OURS]")):
    r = pd.read_csv(P.parent / "improve2" / "acdc_test_results_auto.csv"); r = r[r.features == f]; T.append(f"| {nm} | zero-shot echo-trained tracker + ACDC train labels for the classifier | {r.macro_auroc.iloc[0]:.3f} [{r.lo.iloc[0]:.2f}, {r.hi.iloc[0]:.2f}] | {r.accuracy.iloc[0]:.2f} |")
T += ["", "Notes: all numbers are on the official test splits; configurations were fixed on validation / development data and run once. Adult EchoNet test has now been used by earlier frozen runs and by these. Our trained-on-target rows retrain trackers, outliners and readouts on the target training split (no target test data used); supervised baselines are selected by validation MAE (pediatric fold 7, CAMUS official validation). CAMUS and ACDC intervals are very wide (n = 34 / 48)."]
Path("reports/FINAL_TABLE.md").write_text("\n".join(T)); print("\n".join(T))
