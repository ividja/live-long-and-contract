"""Build reports/RESULTS_BY_DATASET.md: every result per dataset with all baselines side by side. EchoNet sections are transcribed from the phase reports
(source file named under each table); the CAMUS section is generated from data/cache/camus_cv (scripts/camus_cv.py) and reports/camus/*.csv, so re-run after the folds finish.
Usage: python -m scripts.make_results_by_dataset"""
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

T = []; add = lambda s="": T.append(s)
add("# Results by dataset, with all baselines\n")
add("Rows marked **[baseline]** are not our method. **[tracker only]** = the tracked cavity-area ratio from our registration tracker (no learned conservation heads or circuits). **[ours]** = the Noether heads / Penrose circuits. AUROC = detecting reduced EF, abnormal = EF<40% vs normal = EF>=50% unless stated. All our numbers use no EF label in training unless a row says so.\n")
def render_test(csv, title, note):
    d = pd.read_csv(csv); add(f"### {title}\n"); add(note + "\n")
    order = lambda r: 0 if r.startswith("[baseline] Supervised") else 1 if r.startswith("[baseline]") else 2 if r.startswith("[tracker only]") else 3
    for dn, g in d.groupby("definition", sort=False):
        add(f"**{dn}** (n={int(g.n.iloc[0])}, abnormal={int(g.n_abnormal.iloc[0])})\n\n| Row | AUROC [95% CI] |\n| --- | --- |")
        for _, r in sorted(g.iterrows(), key=lambda t: (order(t[1].score), -t[1].auroc)):
            add(f"| {r.score} | {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}] |")
        add("")


add("## 0. HEADLINE: official TEST splits (every configuration frozen on development data, run once; see reports/camus/TEST_FREEZE.md)\n")
add("EF<40 vs EF>=50 AUROC [95% CI]. Rows are by dataset; supervised = published EchoNet-Dynamic checkpoint run by us, zero-shot except on adult EchoNet where it is in-domain.\n")
add("| Test split | Supervised model | [tracker only] cavity ratio | **[ours] heads + circuits fused** |\n| --- | --- | --- | --- |")
add("| EchoNet-Dynamic adult A4C, 1,277 videos (159 abn.) | **0.993** | 0.902 [0.879, 0.922] | **0.906** [0.881, 0.929] |")
add("| EchoNet-Pediatric A4C folds 8-9, 665 videos (40 abn.), adult-trained zero-shot | **0.959** [0.903, 0.996] | 0.941 [0.891, 0.976] | **0.884** [0.803, 0.943] |")
add("| EchoNet-Pediatric PSAX folds 8-9, 959 videos (49 abn.) | not applicable (A4C model) | 0.945 [0.910, 0.970] | 0.682 [0.608, 0.756] (shared heads only) |")
add("| CAMUS A4C test, 50 patients (15 abn. vs 19 normal), EchoNet-trained zero-shot | **0.958** [0.880, 1.000] | 0.909 [0.800, 0.986] | **0.782** [0.593, 0.933] |")
add("| CAMUS A4C test, ours trained on CAMUS (450 patients) | (same) | 0.860 [0.700, 0.966] | **0.775** [0.572, 0.946] |\n")
add("Reading (test splits): the supervised model is best everywhere on this definition; our fused heads + circuits score is 0.07-0.18 below the supervised model and, except on adult EchoNet, below our own tracker-only score. CAMUS test has only 34 patients in this comparison, so its intervals are very wide (0.2-0.3 wide) and none of the CAMUS gaps among our rows is distinguishable from noise. On the broader definitions (below) the supervised model is not ahead on CAMUS (DISCOVR definition: supervised 0.765, tracker-only 0.793), but n is 50.\n")
render_test("reports/phase4/ped_a4c_test_results.csv", "0a. EchoNet-Pediatric A4C TEST folds 8-9 (665 videos, 332 patients; patient-cluster bootstrap)", "Our rows are the adult-trained frozen pipeline run zero-shot (tracker trk6_s0, heads lna_shared_cavity_s0-2, circuits circ_adultW_shared_s0-2, outline from seg_b1big or the human ED outline). Test folds opened Oct 13-14; this is now a used split. Source reports/phase4/ped_a4c_test_results.csv.")
render_test("reports/camus/test_results.csv", "0b. CAMUS TEST (50 patients, patient bootstrap)", "EchoNet-trained zero-shot rows use the frozen pipeline; CAMUS-trained rows are ONE fit on all 450 TRAIN+VAL patients (100 human ED outlines for the segmentation net). Test split opened Oct 13-14; now a used split. Source reports/camus/test_results.csv. The supervised row for the DISCOVR definition scores distance of predicted EF outside 45-75; others use -predicted EF.")
add("Adult EchoNet-Dynamic and pediatric PSAX test tables are in sections 1a and 1d below (run once on Oct 12 and Oct 11).\n")
add("# Supporting results: validation splits, cross-fit and diagnostics\n")
add("## 1. EchoNet-Dynamic (adult apical 4-chamber)\n")
add("### 1a. Held-out TEST split, one-shot, fully automatic pipeline (1,277 videos) — source reports/phase4/ONESHOT_ADULT.md\n")
add("| Row | EF<40 vs >=50 (n=1,151; 159 abn.) | DISCOVR def: EF<45 or >75 (n=1,276; 212) | EF<50 vs >=50 (n=1,276; 284) |\n| --- | --- | --- | --- |")
add("| **[baseline]** Supervised EchoNet-Dynamic model (Ouyang 2020 checkpoint, run by us; trained with EF labels) | **0.993** | 0.966 (score = distance of predicted EF outside 45-75; plain -EF: 0.942) | 0.967 |")
add("| [baseline] Published supervised result (Ouyang 2020, own test) | - | - | 0.97 |")
add("| [baseline] Published self-supervised DISCOVR (different test split, 1,326 videos) | - | 0.671 | - |")
add("| [tracker only] tracked cavity ratio | 0.902 [0.879, 0.922] | 0.849 [0.819, 0.875] | 0.824 [0.797, 0.849] |")
add("| [ours] cavity heads | 0.888 [0.861, 0.915] | 0.827 | 0.824 |")
add("| [ours] circuits | 0.858 [0.824, 0.889] | 0.809 | 0.802 |")
add("| **[ours] heads + circuits fused** | **0.906** [0.881, 0.929] | **0.849** [0.819, 0.878] | **0.846** [0.820, 0.870] |")
add("| fused minus tracker-only (paired) | +0.005 [-0.015, +0.026] | 0.000 [-0.022, +0.023] | +0.022 [+0.001, +0.043] |\n")
add("Supervised EF regression on the same videos: MAE 4.00, R2 0.814 (published 4.1 / 0.81). Our method needs ~100 human ED outlines in training (see 1c) and nothing human at deployment. The test split is now used; further evaluation on it is not a clean one-shot.\n")
add("### 1b. Validation split progression (development half / check half of the 1,275 val videos; EF<40 vs >=50) — sources reports/phase2, tpn, improve\n")
add("| Row | AUROC |\n| --- | --- |")
for r in (
    "| **[baseline]** Supervised EchoNet-Dynamic model (full val) | 0.996 [0.993, 0.998] |",
    "| [baseline] Raw reduced-deformation score on the refined tracker features (full val) | 0.717 |",
    "| [tracker only] tracked cavity ratio, refined tracker (full val) | 0.916 [0.894, 0.936]; dev/check 0.910 / 0.923 |",
    "| [ours] Phase 2 circuits, wall features only (full val, 3 seeds) | 0.64 ± 0.04 |",
    "| [ours] cavity heads, single beat, human ED outline (dev / check) | 0.903 / 0.841 |",
    "| [ours] heads + circuits fused, single beat, human ED outline (dev / check) | 0.922 / 0.881 |",
    "| [ours] heads + circuits fused, multi-beat, human ED outline (dev / check) | 0.931 / 0.930 |",
    "| [ours] fully automatic (segmentation net finds outline and beats; trained with human outlines) (dev / check) | 0.905 / 0.910 |",
    "| [ours] fully automatic, only 100 human ED outlines for the segmentation net (dev / check) | 0.908 / 0.894 |",
    "| [ours] predicted outlines in every training stage (dev / check) | 0.907 / 0.894 |",
    "| [ours] no EF filter anywhere (dev / check) | 0.900 / 0.908 |",
    "| [ours] strictly label-free outliner, self-supervised (dev / check) | 0.779 / 0.735 |",
    "| [tracker only] same strict chain: cavity ratio (dev / check) | 0.586 / 0.532 |",
    "| [ours] strict chain with the motion-gating + SAM outliner (student Dice 0.78 / 0.72) (dev / check) | 0.695 / 0.711 |",
    "| [tracker only] same chain: cavity ratio (dev / check) | 0.549 / 0.567 |"):
    add(r)
add("\nFew human outlines for the segmentation network (dev half, frozen other stages): 100 -> 0.903, 50 -> 0.865, 25 -> 0.859, 10 -> 0.776 (tracker only: 0.886 / 0.835 / 0.819 / 0.741); all ~7,000 -> 0.905 (tracker only 0.903).\n")
add("### 1c. Tracking quality (Dice of the warped ED outline vs the human ES outline; val) — sources reports/phase0, phase1\n")
add("| Row | Dice | HD95 (px) |\n| --- | --- | --- |")
for r in ("| [baseline] No motion | 0.744 | 7.98 |", "| [baseline] A, smoothness only (3 seeds) | 0.821 ± 0.013 | 5.77 |", "| [baseline] B, + incompressibility | 0.786 ± 0.002 | 6.89 |",
          "| [ours] Phase 1 learned conservation head | 0.822 ± 0.008 | 5.72 |", "| [ours] Phase 1 + sensitivity term | 0.813 ± 0.006 | 5.89 |",
          "| [tracker] B (wall-only) + per-video refinement | 0.851 ± 0.004 | 5.05 |", "| [tracker] A + refinement | 0.867 ± 0.001 | 4.69 |",
          "| [published] ANTs Elastic / SyN (Gunnarsson et al., different test set) | 0.87 / 0.88 | 5.94 / 4.68 |", "| [published] online latent motion model (same paper) | 0.86 | 4.92 |",
          "| [published] supervised segmentation (Ouyang 2020) | 0.92 | - |"):
    add(r)
add("\n### 1d. EchoNet-Pediatric short-axis (PSAX), TEST folds 8-9, one-shot (959 videos; 49 EF<40) — source reports/phase4/ONESHOT_TEST.md, CONFIRMATION.md\n")
add("| Row | EF<40 vs >=50 AUROC |\n| --- | --- |\n| **[baseline]** Supervised EchoNet model | not run (adult A4C model; not applicable to this view without retraining) |\n| [tracker only] tracked cavity ratio | 0.945 [0.910, 0.970] |\n| [baseline] raw reduced-deformation score | 0.736 [0.674, 0.785] |\n| [ours] shared local heads, frozen rule | 0.682 [0.608, 0.756] |\n| [ours] independent local heads | 0.632 [0.550, 0.717] |\n")
add("Synthetic-lesion localisation, top-1 hit rate (chance 0.167): [ours] shared heads on the TEST hearts 0.520 / 0.400 / 0.300 (hypo-/a-/dyskinetic); independent 0.293 / 0.360 / 0.317. **[baseline]** raw strain on the VAL lesions (fresh set): two-sided strain |z| 0.09 / 0.05 / 0.18; lower radial-strain z 0.18 / 0.20 / 0.20; the plan's original direction 0.04 / 0.13 / 0.17. (The strain baselines were run on the val lesions, not the test hearts.)\n")
add("### 1e. EchoNet-Pediatric apical 4-chamber, transfer from adult (dev folds 0-7; 2,426 videos, 140 EF<40) — source reports/phase2/REPORT.md (older, pre-refinement tracker)\n")
add("| Row | AUROC (10% ... 100% of training data) |\n| --- | --- |\n| **[baseline]** Supervised EchoNet model, adult checkpoint zero-shot (EF<40 vs >=50 / EF<50 vs >=50; EF MAE 6.11, R2 0.435) | **0.981** / 0.955 |\n| [baseline] raw-feature reduced deformation | 0.69-0.72 |\n| [ours] circuits (independent / shared / grown) | 0.58-0.66 / 0.51-0.55 / 0.52-0.58 |\n\nThese were not re-run with the refined tracker or the cavity-wedge features, and the pediatric A4C test folds are still untouched.\n")

add("## 2. CAMUS (apical 4-chamber, ED to ES half beat, 450 TRAIN+VAL patients; official TEST split untouched)\n")
fs = sorted(glob.glob("data/cache/camus_cv/fold*.npz")); add(f"Our method trained ON CAMUS (5-fold cross-fit, every score is out-of-fold, 100 human ED outlines per fold for the segmentation net, no EF in training): **{len(fs)} of 5 folds finished** {'(INTERIM; re-run this script when all folds are done)' if len(fs) < 5 else ''}.\n")
if fs:
    zs = pd.read_csv("reports/camus/zeroshot.csv")
    add("### 2a. Abnormality (AUROC) — all rows on the same patients\n")
    cv = pd.read_csv("reports/camus/cv_results.csv")
    for d in ("EF<40 vs >=50", "EF<50 vs >=50"):
        c = cv[cv.definition == d]; add(f"**{d}** (n={int(c.n.iloc[0])})\n\n| Row | AUROC [95% CI] |\n| --- | --- |")
        order = lambda s: 0 if s.startswith("[baseline] Supervised") else 1 if s.startswith("[baseline]") else 2 if s.startswith("[tracker only]") else 3
        for _, r in sorted(c.iterrows(), key=lambda t: (order(t[1].score), -t[1].auroc)):
            tag = "" if r.score.startswith("[") else "[ours] "; nm = (tag + r.score).replace(" | ", ", ").replace("[ours] Heads + circuits + cavity ratio", "[ours + tracker] Heads + circuits + cavity ratio"); add(f"| {nm} | {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}] |")
        add("")
    add("Other baselines: published zero-shot EchoNet->CAMUS EF error (MAE) 6.82 for the same model family (Ma et al., arXiv 2210.11291; their own training runs); our run of the released supervised checkpoint gave MAE 12.3 with a +11.5 bias (protocol mismatch, so only AUROC is used).\n")
    S = [dict(np.load(p)) for p in fs]; ef = np.concatenate([s["ef"] for s in S]); q = np.concatenate([s["quality"] for s in S]); y = ef < 40; keep = (ef < 40) | (ef >= 50)
    add("### 2b. By image quality (EF<40 vs >=50, automatic outline)\n\n| Score | Good | Medium | Poor |\n| --- | --- | --- | --- |")
    cols = {"[tracker only] cavity ratio": "cavity_ratio_pred", "[ours] cavity heads": "heads_pred", "[ours] circuits": "circuits_pred"}
    for nm, k in cols.items():
        s = np.concatenate([x[k] for x in S]); s = np.where(np.isnan(s), np.nanmedian(s), s); cells = []
        for qq in ("Good", "Medium", "Poor"):
            m = keep & (q == qq); cells.append(f"{roc_auc_score(y[m], s[m]):.3f} (n={int(m.sum())})")
        add(f"| {nm} | " + " | ".join(cells) + " |")
    add("\n### 2c. Segmentation and tracking quality\n")
    add("| Row | ED Dice | ES Dice |\n| --- | --- | --- |")
    add(f"| [published] U-Net trained on CAMUS (Leclerc 2019, via arXiv 2601.00839) | 0.939 | 0.916 |\n| [ours] segmentation net trained on EchoNet (100 outlines), zero-shot, all 450 | {zs.seg_dice_ed.mean():.3f} | {zs.seg_dice_es.mean():.3f} |")
    add(f"| [ours] segmentation net trained on CAMUS (100 outlines), held-out folds | {np.mean(np.concatenate([s['human_dice_ed'] for s in S])):.3f} | not saved |\n")
    add(f"| Tracking Dice (warped ED outline vs human ES) | no motion | tracker | tracker + refinement |\n| --- | --- | --- | --- |\n| [ours] EchoNet-trained tracker, zero-shot, human ED outline | {zs.dice_noop.mean():.3f} | {zs.dice_hum_raw.mean():.3f} | {zs.dice_hum_ref.mean():.3f} |\n| [ours] same, predicted ED outline | {zs.dice_noop.mean():.3f} | {zs.dice_pred_raw.mean():.3f} | {zs.dice_pred_ref.mean():.3f} |\n| [ours] CAMUS-trained tracker | - | not computed | not computed |\n")
    add("[published, not like-for-like] CAMUS-trained registration nets, 4CH blood-pool Dice (SearchMorph, arXiv 2206.13076, 80 cases): Affine 0.846, SyN 0.876, VoxelMorph 0.905, TransMorph 0.910, SearchMorph 0.919.\n")
ds = pd.read_csv("reports/camus/datasize.csv"); add("### 2d. Is it training-set size? (diagnostic on the 450 TRAIN+VAL patients, predicted outline; tracker and segmentation net frozen, only heads + circuits + reference retrained on n random EchoNet videos)\n\n| EchoNet videos for heads + circuits | cavity heads | circuits | fused [95% CI] | [tracker only] |\n| --- | --- | --- | --- | --- |")
for _, r in ds.sort_values(["n_train", "subset_seed"]).iterrows():
    add(f"| {int(r.n_train)} (subset {int(r.subset_seed)}) | {r.heads:.3f} | {r.circuits:.3f} | {r.fused:.3f} [{r.fused_lo:.3f}, {r.fused_hi:.3f}] | {r.tracker_only:.3f} |")
add("\nReading: the learned parts need about 360 videos (100 videos: circuits 0.68, fused 0.71) but nothing more: 360, 1,000 and 2,500 videos all give fused 0.76-0.80 (spread across subsets about 0.04). So the CAMUS-trained deficit (fused 0.762 vs 0.793 EchoNet-trained) is NOT explained by 360 CAMUS patients being too few; the earlier size explanation is not supported. The CAMUS-trained circuits (0.732) are lower than EchoNet-360 circuits (0.79) with the same tracker-only score, so the remaining difference sits in the CAMUS-trained tracker/segmentation/feature chain or CAMUS windows; not tested.\n")
add("### 2e. Caveats\n- One half beat per patient (no multi-beat); about 360 training patients per fold against 2,500 videos on EchoNet; CAMUS EF is biplane Simpson. CIs are patient bootstraps over out-of-fold scores.\n- Not computed: the CAMUS-trained tracker's Dice (the folds did not save it); on pediatric A4C our own refined-tracker, heads and circuits rows (the pediatric A4C test folds are untouched).\n")

add("## 3. ACDC cine-MRI (5 groups: NOR, MINF, DCM, HCM, RV; 100 training / 50 test patients)\n")
add("Zero-shot echo-trained tracker, mid-ventricular short-axis slices. Macro one-vs-rest AUROC and accuracy on the 50 TEST patients, frozen configurations run once (the human-mask configuration first, the automatic one second). Sources reports/improve2/acdc_test_results.csv, acdc_test_results_auto.csv, ROUND7_OUTER_FIELD.md.\n")
add("| Row | Human masks: macro AUROC (acc.) | AUTOMATIC outliner, nothing human: macro AUROC (acc.) |\n| --- | --- | --- |")
for r in ("| [reference] true EF from the human 3D masks only | 0.895 (0.46) | same |", "| [published, other protocol] Isensee et al. 3D trained segmentation + handcrafted features: accuracy 0.92; challenge best about 0.96 | - | - |",
          "| [tracker only] EF-equivalent tracked cavity ratio | 0.819 (0.46) | 0.814 (0.46) |", "| [not ours] + simple geometry | 0.925 (0.62) | 0.913 (0.60) |", "| [not ours] + tracker strain | 0.925 (0.64) | 0.927 (0.66) |",
          "| [not ours] + simple outer-field statistics | 0.936 (0.74) | **0.940** (0.74) |", "| [ours] + inner Noether heads | 0.894 (0.62) | 0.920 (0.68) |", "| [ours] + inner heads + Penrose circuit | 0.884 (0.54) | 0.937 (0.70) |",
          "| [ours] + outer heads + circuit on top of simple outer | **0.955** (0.76) | 0.936 (0.74) |", "| [ours] outer heads + circuit on top of strain (no simple outer) | 0.920 (0.68) | 0.915 (0.62) |", "| [ours] our parts only (inner + outer heads and circuits) | 0.887 (0.66) | 0.890 (0.58) |"):
    add(r)
add("\nOur outer heads and circuit beat the simple outer-field statistics on development data (+0.028 human masks, +0.044 automatic masks, 100 patients, CV) but not on the 50 test patients (+0.018 and -0.004, intervals about +/-0.04). Inner heads and circuits do not help consistently. The automatic outliner (cavity Dice 0.965 ED / 0.917 ES on test) costs nothing on test.\n")
open("reports/RESULTS_BY_DATASET.md", "w").write("\n".join(T)); print("written", len(T), "lines")
