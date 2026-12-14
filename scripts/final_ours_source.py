"""FINAL table, Block A: OUR method trained on the SOURCE (EchoNet-Dynamic adult TRAIN) and run frozen on the TEST split of a target. Usage: TPN_ALLOW_TEST=1 python -m scripts.final_ours_source adult|ped_a4c|camus|psax
Configurations frozen on adult VAL (reports/improve2/ROUND5_BEAT_THE_TRACKER.md): trackers trkS_sup (ES-outline supervised) and trkW_all (EF-only); outlines: seg_b1big (all adult outlines) or seg_n100 (~100 outlines);
rows: tracked ratio (each tracker) | supervised-level = EF ridge readout over BOTH trackers' summary features (seg_b1big) | weakly supervised = EF-only tracker + EF readout (seg_n100) | EF-only tracker ratio (seg_n100). Readouts are fitted on adult TRAIN only (features s2train_*).
adult: automatic windows of the 1,277 test videos (median over beats); ped_a4c / camus: the cached labelled ED->ES test windows with the PREDICTED outline; psax: tracked ratio only (human ED outline, no PSAX outliner; A4C readouts do not apply to short-axis).
Output reports/phase4/final_ours_source_{dataset}.csv (per-video scores) and a printed AUROC table with patient-bootstrap CIs."""
import os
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
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.train_baseline import band_masks  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

assert os.environ.get("TPN_ALLOW_TEST") == "1"


def tracker(name):
    p = Path(f"runs/{name}/cfg.txt"); b, d = (int(v) for v in p.read_text().split()) if p.exists() else (16, 3); m = RegUNet(base=b, depth=d).cuda(); m.load_state_dict(torch.load(f"runs/{name}/model.pt")); return m.eval()


def segnet(name):
    b, d = (int(v) for v in Path(f"runs/{name}/seg_cfg.txt").read_text().split()); n = SegUNet(base=b, depth=d).cuda(); n.load_state_dict(torch.load(f"runs/{name}/model.pt")); return n.eval()


@torch.no_grad()
def seg_mask(net, frame):  # one (H,W) z-scored frame -> predicted LV cavity mask
    return largest_component((torch.sigmoid(net(std_frames(torch.from_numpy(frame.astype(np.float32)).cuda()[None, None]))) > 0.5)[0, 0].cpu().numpy())


@torch.no_grad()
def window_feats(model, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); D = direct_fields(model, x); band = band_masks(m[None], 7)[0]; sg, U, V = a4c_segments(m, band); wedge = a4c_segments(m, m.astype(np.float32))[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    return np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32), float(warp(e, D[-1:]).sum() / e.sum())


def summ(f, r):
    return np.concatenate([[r], f[:, -1].reshape(-1), f.min(1).reshape(-1), f.mean(1).reshape(-1)])


def main(ds):
    S, W = tracker("trkS_sup"), tracker("trkW_all"); b1, n100 = segnet("seg_b1big"), segnet("seg_n100")
    tr = {t: np.load(f"data/cache/s2train_{t}.npz", allow_pickle=True) for t in ("trkS_sup", "trkW_all")}; Xs = {t: np.stack([summ(tr[t]["feats"][i], tr[t]["cav"][i, -1]) for i in range(len(tr[t]["ef"]))]) for t in tr}; efT = tr["trkS_sup"]["ef"]
    fit = lambda X: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 14))).fit(X, efT); rd_both = fit(np.hstack([Xs["trkS_sup"], Xs["trkW_all"]])); rd_weak = fit(Xs["trkW_all"])
    R = []  # one row per window: video id, scores
    if ds == "adult":
        fl = pd.read_csv(f"{ROOT}/FileList.csv"); fl = fl[fl.Split == "TEST"]; names, ef = list(fl.FileName), fl.EF.values.astype(float); group = np.arange(len(ef))
        for i, nme in enumerate(names):
            vid = echonet.read_video(f"{ROOT}/Videos/{nme}.avi"); masks1, beats = auto_beats(b1, vid); masks2, _ = auto_beats(n100, vid)
            for a, e in beats:
                m1, m2 = largest_component(masks1[a]), largest_component(masks2[a]) if a < len(masks2) else largest_component(masks1[a])
                if m1.sum() < 200 or m2.sum() < 200:
                    continue
                cyc = zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32); fS, rS = window_feats(S, cyc, m1); fW, rW = window_feats(W, cyc, m1); fW2, rW2 = window_feats(W, cyc, m2)
                R.append((i, rW, rS, float(-rd_both.predict(np.hstack([summ(fS, rS), summ(fW, rW)])[None])[0]), rW2, float(-rd_weak.predict(summ(fW2, rW2)[None])[0])))
            if i % 200 == 0:
                print(i, len(names), flush=True)
        df = pd.DataFrame(R, columns=["video", "ratio_EFonly_tracker", "ratio_ESoutline_tracker", "supervised_level_readout", "ratio_EFonly_tracker_100outl", "weak_readout_100outl"]).groupby("video").median().reindex(range(len(ef)))
    else:
        if ds == "ped_a4c":
            z = dict(np.load("data/cache/ped_a4c_test_all.npz", allow_pickle=True)); group = z["patient"]
        elif ds == "camus":
            z = dict(np.load("data/cache/camus_test_4ch.npz", allow_pickle=True)); group = np.arange(len(z["ef"]))
        else:
            z = dict(np.load("data/cache/ped_psax_TEST_1000_s0.npz", allow_pickle=True)); group = z["patient"] if "patient" in z else np.arange(len(z["ef"]))
        ef = z["ef"].astype(float)
        for i in range(len(ef)):
            cyc = z["cycle"][i].astype(np.float32)
            if ds == "psax":  # ratio only, human ED outline
                m = z["ed"][i]; _, rW = window_feats(W, cyc, m) if m.sum() > 50 else (None, np.nan); _, rS = window_feats(S, cyc, m) if m.sum() > 50 else (None, np.nan); R.append((i, rW, rS, np.nan, np.nan, np.nan)); continue
            m1, m2 = seg_mask(b1, cyc[0]), seg_mask(n100, cyc[0])
            if m1.sum() < 200 or m2.sum() < 200:
                R.append((i,) + (np.nan,) * 5); continue
            fS, rS = window_feats(S, cyc, m1); fW, rW = window_feats(W, cyc, m1); fW2, rW2 = window_feats(W, cyc, m2)
            R.append((i, rW, rS, float(-rd_both.predict(np.hstack([summ(fS, rS), summ(fW, rW)])[None])[0]), rW2, float(-rd_weak.predict(summ(fW2, rW2)[None])[0])))
        df = pd.DataFrame(R, columns=["video", "ratio_EFonly_tracker", "ratio_ESoutline_tracker", "supervised_level_readout", "ratio_EFonly_tracker_100outl", "weak_readout_100outl"]).set_index("video")
    df["ef"] = ef; df.to_csv(f"reports/phase4/final_ours_source_{ds}.csv"); rng = np.random.default_rng(0); ug = np.unique(group); rows = []
    for dn, keep, y in (("EF<40 vs >=50", (ef < 40) | (ef >= 50), ef < 40), ("EF<50 vs >=50", np.ones(len(ef), bool), ef < 50)):
        for col in [c for c in df.columns if c != "ef"]:
            s = df[col].values.astype(float); ok = keep & ~np.isnan(s)
            if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
                continue
            sc = s if "readout" not in col else s  # readout columns already oriented larger = abnormal (negative predicted EF); ratio columns: larger ratio = less shrinkage = abnormal
            bs = []
            for _ in range(1000):
                gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((group == g_) & ok)[0] for g_ in gg])
                if len(j) and y[j].min() != y[j].max():
                    bs.append(roc_auc_score(y[j], sc[j]))
            rows.append(dict(dataset=ds, definition=dn, score=col, auroc=round(roc_auc_score(y[ok], sc[ok]), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), n=int(ok.sum()), n_abn=int(y[ok].sum())))
    out = pd.DataFrame(rows); out.to_csv(f"reports/phase4/final_ours_source_{ds}_auroc.csv", index=False); pd.set_option("display.width", 220); print(out.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
