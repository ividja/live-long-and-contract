"""Aggregates runs/echo_{A,B}_s{0,1,2} into reports/phase0/{results.csv,fig*.png}. Run: python -m scripts.make_phase0_report"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.strain import total_field  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

OUT = Path("reports/phase0"); OUT.mkdir(parents=True, exist_ok=True)
COL = {"A": "#4C78A8", "B": "#E08A2E"}
rows = []
for n in "AB":
    for s in range(3):
        r = yaml.safe_load(open(f"runs/echo_{n}_s{s}/final_val.yaml")); r.update(yaml.safe_load(open(f"runs/echo_{n}_s{s}/abnormality_auc.yaml")))
        rows.append(dict(baseline=n, seed=s, **r))
df = pd.DataFrame(rows); df.to_csv(OUT / "results.csv", index=False)
print(df.groupby("baseline").agg(["mean", "std"]).T.round(3).to_string())

# Published reference values (see reports/phase0/published_refs.csv for sources and caveats).
PUB = {"dice": [("None*", .74), ("Elastic*", .87), ("SyN*", .88), ("Online*", .86)], "hd95": [("None*", 8.37), ("Elastic*", 5.94), ("SyN*", 4.68), ("Online*", 4.92)]}
pd.DataFrame([dict(source="Gunnarsson et al., arXiv 2410.11491, Table 1 (EchoNet-Dynamic, LV, ED<->ES, 483 test videos, ANTs on the pair; HD95 in pixels)", metric=m, method=n.strip("*"), value=v)
              for m, L in PUB.items() for n, v in L] +
             [dict(source="Ouyang et al., Nature 2020 (supervised EchoNet-Dynamic, internal test)", metric="dice_lv_segmentation", method="supervised", value=0.92),
              dict(source="Ouyang et al., Nature 2020 (supervised; HFrEF defined as EF<50%)", metric="auroc_hfref", method="supervised", value=0.97)]).to_csv(OUT / "published_refs.csv", index=False)
GRAY = "#9A9A9A"
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.5, 1.5, 0.7]})
for a, (k, t) in zip(ax, [("dice", "Dice (ES cavity)"), ("hd95", "HD95 (px)"), ("area_drift", "Band-area drift")]):
    for i, n in enumerate("AB"):
        v = df[df.baseline == n][k]; a.bar(i, v.mean(), color=COL[n], alpha=.85); a.scatter([i] * 3, v, c="k", s=12, zorder=3)
    labels = ["A", "B"]
    if k in PUB:
        for j, (nm, val) in enumerate(PUB[k]):
            a.bar(2.4 + j, val, color=GRAY, alpha=.6, hatch="//", edgecolor="white"); labels.append(nm)
        a.set_xticks([0, 1] + [2.4 + j for j in range(4)])
    else:
        a.set_xticks([0, 1])
    a.set_xticklabels(labels, fontsize=8); a.set_title(t, fontsize=10)
    if k == "dice":
        a.axhline(df.dice_identity.mean(), ls="--", c="gray", lw=.8); a.text(-.4, df.dice_identity.mean() - .004, "ours: no motion", ha="left", va="top", fontsize=7, color="gray")
        a.axhline(.92, ls=":", c="k", lw=.8); a.text(5.9, .921, "supervised LV segmentation (Ouyang)", ha="right", va="bottom", fontsize=7); a.set_ylim(.7, .95)
    if k == "hd95":
        a.axhline(df.hd95_identity.mean(), ls="--", c="gray", lw=.8)
fig.suptitle("Echo tracking on VAL: ours (A, B; mean of 3 seeds, dots = seeds) vs published (*, other protocol, see published_refs.csv)", fontsize=9); fig.tight_layout(); fig.savefig(OUT / "fig1_tracking.png", dpi=150)

names = [("mahalanobis", "Mahalanobis"), ("robust_mahalanobis", "Robust\nMahalanobis"), ("reduced_deformation_pc1", "Reduced\ndeformation"), ("tracked_cavity_area_ratio", "Tracked cavity\narea (global)")]
fig, ax = plt.subplots(figsize=(8, 3.5))
for j, n in enumerate("AB"):
    for i, (k, _) in enumerate(names):
        v = df[df.baseline == n][k]; x = i + (j - .5) * .38
        ax.bar(x, v.mean(), .36, color=COL[n], alpha=.85, label=f"Baseline {n}" if i == 0 else None); ax.scatter([x] * 3, v, c="k", s=10, zorder=3)
ax.axhline(.5, ls="--", c="gray"); ax.axhline(.97, ls=":", c="k", lw=.9); ax.text(3.45, .972, "published supervised EchoNet-Dynamic (EF<50%, Ouyang)", ha="right", va="bottom", fontsize=7); ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n in names], fontsize=9)
ax.set_ylabel("AUROC, EF<40% vs EF>=50%"); ax.set_ylim(.3, 1.02); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9)); fig.tight_layout(); fig.savefig(OUT / "fig2_auroc.png", dpi=150)

try:
    cfg = yaml.safe_load(open("runs/echo_A_s1/config.yaml")); va = load(cfg, "VAL", 300)
    ef = va["ef"]; picks = [int(np.argmin(np.where(ef > 55, ef, 1e9))), int(np.argmin(np.where(ef < 35, -ef, 1e9)))]
    picks = [int(np.nonzero(ef >= 60)[0][0]), int(np.nonzero(ef < 30)[0][0])]
    fig, ax = plt.subplots(2, 3, figsize=(9, 6))
    for r, i in enumerate(picks):
        cyc = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()
        ax[r, 0].imshow(cyc[0].cpu(), cmap="gray"); ax[r, 0].contour(va["ed"][i], [.5], colors="c"); ax[r, 0].set_title(f"ED, EF={ef[i]:.0f}%", fontsize=9)
        for c, n in enumerate("AB"):
            m = RegUNet(base=16, depth=3).cuda(); m.load_state_dict(torch.load(f"runs/echo_{n}_s1/model.pt")); m.eval()
            with torch.no_grad():
                D = total_field(predict_fields(m, cyc)); w = warp(torch.from_numpy(va["ed"][i].astype(np.float32))[None, None].cuda(), D)[0, 0].cpu().numpy()
            ax[r, c + 1].imshow(cyc[-1].cpu(), cmap="gray"); ax[r, c + 1].contour(va["es"][i], [.5], colors="lime"); ax[r, c + 1].contour(w, [.5], colors="red")
            ax[r, c + 1].set_title(f"ES, Baseline {n}: warped ED (red) vs true ES (green)", fontsize=7)
    for a in ax.ravel(): a.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "fig3_examples.png", dpi=150)
except RuntimeError as e:  # GPU busy (e.g. training running): keep the existing fig3
    print("skipped fig3:", str(e)[:80])
