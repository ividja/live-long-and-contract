"""FINAL table, Block B: OUR method trained on the TARGET dataset's training split, scored once on its TEST split. Usage: TPN_ALLOW_TEST=1 python -m scripts.final_ours_target ped_a4c|camus|ped_psax
Everything is retrained on the target: ES-outline tracker (mode sup) and EF-only tracker (mode weak: no incompressibility + cycle consistency) with scripts/train_tracker_sup.py; outliner U-Nets from all TRAIN outlines and from 100 outlines (scripts/camus_cv.train_seg);
EF ridge readout fitted on the target's TRAIN windows (labelled ED->ES cycles, human ED outline). Rows: ratios of each tracker | supervised-level = readout over both trackers (all-outline outliner) | weakly supervised = EF-only tracker + readout (100-outline outliner).
TEST windows: the cached labelled ED->ES test windows with the PREDICTED outline (PSAX: outliner trained on the target PSAX outlines as well). Selection of every setting was fixed on the adult validation split; nothing is tuned on the target test split."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_cv import seg_masks, train_seg  # noqa: E402
from scripts.final_ours_source import segnet, summ, tracker  # noqa: E402
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, ring_segments, segment_features  # noqa: E402
from src.models.warp import warp  # noqa: E402

assert os.environ.get("TPN_ALLOW_TEST") == "1"


def feats(model, cyc, m, psax):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = direct_fields(model, x)
    sg, U, V = (ring_segments if psax else a4c_segments)(m, band); wedge = (ring_segments if psax else a4c_segments)(m, m.astype(np.float32))[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    with torch.no_grad():
        return np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32), float(warp(e, D[-1:]).sum() / e.sum())


def main(ds):
    psax = ds == "ped_psax"; cfg = {"dataset": ds, "data_seed": 0, "data_root": ""}; tr = load(cfg, "TRAIN", 3100 if ds != "camus" else 400)
    for name, mode, env in ((f"tgt_{ds}_sup", "sup", {}), (f"tgt_{ds}_weak", "weak", {"TPN_LINC": "0", "TPN_CYC": "0.1"})):
        if not Path(f"runs/{name}/model.pt").exists():
            e = {**os.environ, **env}; subprocess.run([sys.executable, "-m", "scripts.train_tracker_sup", name, mode, "6000", ds], env=e, check=True, stdout=open(f"logs/final_target_{name}.log", "w"), stderr=subprocess.STDOUT)
    for tag, nsub in (("all", 0), ("n100", 100)):
        d = Path(f"runs/tgtseg_{ds}_{tag}")
        if not (d / "model.pt").exists():
            idx = np.random.default_rng(0).permutation(len(tr["ef"]))[:nsub] if nsub else np.arange(len(tr["ef"])); net = train_seg(tr["cycle"][idx][:, 0], tr["ed"][idx], steps=4000); d.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), d / "model.pt"); open(d / "seg_cfg.txt", "w").write("32 4")
    S, W = tracker(f"tgt_{ds}_sup"), tracker(f"tgt_{ds}_weak"); segs = {t: segnet(f"tgt{'seg'}_{ds}_{t}") if False else None for t in ()}
    from src.models.unet import SegUNet
    def sn(tag):
        n = SegUNet(base=32, depth=4).cuda(); n.load_state_dict(torch.load(f"runs/tgtseg_{ds}_{tag}/model.pt")); return n.eval()
    sall, s100 = sn("all"), sn("n100"); n = len(tr["ef"]); XS = np.stack([summ(*feats(S, tr["cycle"][i], tr["ed"][i], psax)) for i in range(n)]); XW = np.stack([summ(*feats(W, tr["cycle"][i], tr["ed"][i], psax)) for i in range(n)]); efT = tr["ef"]
    fit = lambda X: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 14))).fit(X, efT); rd_both, rd_weak = fit(np.hstack([XS, XW])), fit(XW)
    if ds == "ped_a4c":
        z = dict(np.load("data/cache/ped_a4c_test_all.npz", allow_pickle=True)); group = z["patient"]
    elif ds == "ped_psax":
        z = dict(np.load("data/cache/ped_psax_TEST_1000_s0.npz", allow_pickle=True)); group = z["patient"] if "patient" in z else np.arange(len(z["ef"]))
    else:
        z = dict(np.load("data/cache/camus_test_4ch.npz", allow_pickle=True)); group = np.arange(len(z["ef"]))
    ef = z["ef"].astype(float); R = []
    for i in range(len(ef)):
        cyc = z["cycle"][i].astype(np.float32); m1, m2 = [largest_component((torch.sigmoid(nt(std_frames(torch.from_numpy(cyc[0]).cuda()[None, None]))) > 0.5)[0, 0].cpu().numpy()) for nt in (sall, s100)]
        if m1.sum() < 100 or m2.sum() < 100:
            R.append((np.nan,) * 5); continue
        fS, rS = feats(S, cyc, m1, psax); fW, rW = feats(W, cyc, m1, psax); fW2, rW2 = feats(W, cyc, m2, psax)
        R.append((rW, rS, float(-rd_both.predict(np.hstack([summ(fS, rS), summ(fW, rW)])[None])[0]), rW2, float(-rd_weak.predict(summ(fW2, rW2)[None])[0])))
    df = pd.DataFrame(R, columns=["ratio_EFonly_tracker", "ratio_ESoutline_tracker", "supervised_level_readout", "ratio_EFonly_tracker_100outl", "weak_readout_100outl"]); df["ef"] = ef; df.to_csv(f"reports/phase4/final_ours_target_{ds}.csv", index=False)
    rng = np.random.default_rng(0); ug = np.unique(group); rows = []
    for dn, keep, y in (("EF<40 vs >=50", (ef < 40) | (ef >= 50), ef < 40), ("EF<50 vs >=50", np.ones(len(ef), bool), ef < 50)):
        for col in [c for c in df.columns if c != "ef"]:
            s = df[col].values.astype(float); ok = keep & ~np.isnan(s); bs = []
            for _ in range(1000):
                gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((group == g_) & ok)[0] for g_ in gg])
                if len(j) and y[j].min() != y[j].max():
                    bs.append(roc_auc_score(y[j], s[j]))
            rows.append(dict(dataset=ds, definition=dn, score=col, auroc=round(roc_auc_score(y[ok], s[ok]), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), n=int(ok.sum()), n_abn=int(y[ok].sum())))
    out = pd.DataFrame(rows); out.to_csv(f"reports/phase4/final_ours_target_{ds}_auroc.csv", index=False); pd.set_option("display.width", 220); print(out.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
