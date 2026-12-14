"""Round 5, ideas 2-4 on the FULLY AUTOMATIC adult VAL pipeline (reports/improve2/PREREG_ROUND5.md). Usage: python -m scripts.round5_auto TRACKER SEGRUN   (TRACKER must support backward tracking: trkW_all)
Per automatic beat window (segmentation net -> area curve -> ED peak -> next trough, 25 frames): forward fields D_f (frame t -> ED coordinates) and backward fields D_b (ED -> frame t) from the direct tracker.
 r0   ratio: predicted ED mask tracked forward, soft area ES/ED                                   (baseline)
 r2   idea 2: ED outline REFINED = frame masks carried back to ED with D_b and averaged (>0.5), then r0 recipe
 v0/v2 idea 3: Simpson disc-volume ratio and long-axis ratio of the tracked mask (unrefined / refined)
 err  idea 4: forward-backward consistency error inside the ED mask (compose(D_b, D_f)), at the last frame and mean over frames
Outputs data/cache/round5_TRACKER_SEGRUN.npz (per window) and prints per-video median AUROC (EF<40 vs >=50; dev / check / full) with paired bootstrap vs r0. TEST untouched."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


def disc_vl(mask, n_discs=20):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return 0.0, 0.0
    pts = np.stack([xs, ys], 1).astype(np.float64); c = pts.mean(0); u = np.linalg.svd(pts - c, full_matrices=False)[2][0]; v = np.array([-u[1], u[0]]); a, b = (pts - c) @ u, (pts - c) @ v; lo, hi = a.min(), a.max(); L = hi - lo
    edges = np.linspace(lo, hi, n_discs + 1); vol = 0.0
    for k in range(n_discs):
        m = (a >= edges[k]) & (a < edges[k + 1] + (1e-9 if k == n_discs - 1 else 0))
        if m.any():
            d = b[m].max() - b[m].min() + 1.0; vol += np.pi / 4 * d * d * (L / n_discs)
    return float(vol), float(L)


@torch.no_grad()
def main(trk, segrun):
    cfgp = Path(f"runs/{trk}/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); model = RegUNet(base=bb, depth=dd).cuda(); model.load_state_dict(torch.load(f"runs/{trk}/model.pt")); model.eval()
    b_, d_ = (int(v) for v in Path(f"runs/{segrun}/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load(f"runs/{segrun}/model.pt")); seg.eval()
    va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); n = len(va["ef"]); W = {k: [] for k in ("video", "r0", "r2", "v0", "v2", "l0", "l2", "err_last", "err_mean", "ed0", "ed2", "es_seg")}
    for i in range(n):
        vid = echonet.read_video(f"{ROOT}/Videos/{va['names'][i]}.avi"); masks, beats = auto_beats(seg, vid)
        for a, e in beats:
            pos = np.round(np.linspace(a, e, 25)).astype(int); m0 = largest_component(masks[a])
            if m0.sum() < 200:
                continue
            x = torch.from_numpy(zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32)).cuda(); f0 = x[:1].expand(24, -1, -1)[:, None]; xt = x[1:, None]
            Df = model(torch.cat([xt, f0], 1)); Db = model(torch.cat([f0, xt], 1))  # (24,2,H,W)
            fm = torch.from_numpy(np.stack([largest_component(masks[p]) if masks[p].any() else masks[p] for p in pos]).astype(np.float32)).cuda()  # (25,H,W) frame masks
            acc = fm[0] + warp(fm[1:, None], Db)[:, 0].sum(0); ed_ref = largest_component((acc / 25 > 0.5).cpu().numpy()); ed_ref = ed_ref if ed_ref.sum() >= 200 else m0
            ratios, vols, lens = [], [], []
            for m in (m0, ed_ref):
                mt = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); w = warp(mt, Df[-1:])[0, 0]; ratios.append(float(w.sum() / mt.sum())); v1, l1 = disc_vl((w > 0.5).cpu().numpy()); v0, l0 = disc_vl(m); vols.append(v1 / max(v0, 1.0)); lens.append(l1 / max(l0, 1.0))
            ex = compose(Db, Df); mm = torch.from_numpy(m0.astype(np.float32)).cuda(); mag = ex.norm(dim=1); err = (mag * mm).sum((1, 2)) / mm.sum()  # per frame
            for k, val in zip(("r0", "r2", "v0", "v2", "l0", "l2", "err_last", "err_mean", "ed0", "ed2", "es_seg", "video"), (ratios[0], ratios[1], vols[0], vols[1], lens[0], lens[1], float(err[-1]), float(err.mean()), float(m0.sum()), float(ed_ref.sum()), float(fm[-1].sum()), i)):
                W[k].append(val)
        if i % 200 == 0:
            print(i, n, flush=True)
    W = {k: np.array(v) for k, v in W.items()}; np.savez(f"data/cache/round5_{trk}_{segrun}.npz", **W, ef=va["ef"]); report(W, va["ef"], trk, segrun)


def wmedian(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, 0.5 * c[-1])]


def report(W, ef, trk, segrun):
    n = len(ef); vid = W["video"]; k = (ef < 40) | (ef >= 50); idx = np.arange(n); y = ef < 40
    def per_video(vals, weights=None):
        out = np.full(n, np.nan)
        for i in range(n):
            m = vid == i
            if m.any():
                out[i] = wmedian(vals[m], weights[m]) if weights is not None else np.median(vals[m])
        return out
    sig = np.median(W["err_last"]); rel = np.exp(-W["err_last"] / sig)
    S = {"r0 area ratio (baseline)": per_video(W["r0"]), "idea 2: refined-outline area ratio": per_video(W["r2"]), "idea 3: disc-volume ratio (unrefined outline)": per_video(W["v0"]), "idea 3: disc-volume ratio (refined outline)": per_video(W["v2"]),
         "idea 3: long-axis ratio": per_video(W["l0"]), "idea 4: reliability-weighted median of r0": per_video(W["r0"], rel), "idea 4: reliability-weighted median of r2": per_video(W["r2"], rel),
         "idea 2+3+4: refined disc-volume ratio, reliability-weighted": per_video(W["v2"], rel)}
    ok = ~np.isnan(S["r0 area ratio (baseline)"]) & k; rng = np.random.default_rng(0); ii = np.nonzero(ok)[0]; rows = []; au = lambda s, sel: roc_auc_score(y[sel & ok], s[sel & ok]); base = S["r0 area ratio (baseline)"]
    bidx = [rng.choice(ii, len(ii)) for _ in range(1000)]
    for nm, s in S.items():
        d = [roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], base[j]) for j in bidx if y[j].min() != y[j].max()]
        rows.append(dict(score=nm, dev=round(au(s, idx % 2 == 0), 3), check=round(au(s, idx % 2 == 1), 3), full=round(au(s, idx >= 0), 3), paired_vs_r0=round(float(np.mean(d)), 3), lo=round(float(np.percentile(d, 2.5)), 3), hi=round(float(np.percentile(d, 97.5)), 3)))
    df = pd.DataFrame(rows); df.to_csv(f"reports/improve2/round5_ideas234_{trk}_{segrun}.csv", index=False); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70); print(df.to_string(index=False))
    print("corr(err_last, |r0 - median r0 of video|):", round(float(np.corrcoef(W["err_last"], np.abs(W["r0"] - per_video(W["r0"])[vid]))[0, 1]), 3))


if __name__ == "__main__":
    main(*sys.argv[1:3])
