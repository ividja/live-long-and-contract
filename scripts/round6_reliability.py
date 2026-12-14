"""Round 6 idea 5: LEARNED, self-supervised reliability of the tracker's field (reports/improve2/PREREG_ROUND6.md). Usage: python -m scripts.round6_reliability
Training (label-free): for the 2,500 TRAIN windows the tracker's field D is taken as reference and corrupted by a smooth random field e (Gaussian-blurred noise, sigma 6-14 px, mean |e| = a ~ U(0, 4) px inside the ED region of interest);
a CNN sees [ED frame, last frame, ED frame warped by D+e, |warped - last|, D+e (2 ch), ROI mask] and regresses a. Deployment: applied to the REAL field D of each automatic val window (seg_b1big outline and beats) -> predicted field error.
Checks: (1) correlation of the predicted error with the actual per-window ratio error |100(1-r^1.5) - EF|; (2) reliability-weighted median over beats (weights exp(-err/median err)) vs the plain median of the ratio, paired bootstrap. TEST untouched.
Output reports/improve2/round6_reliability.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.refine import gaussian_blur  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def make_net():
    c = lambda i, o, k, s: [nn.Conv2d(i, o, k, s, k // 2), nn.ReLU()]
    return nn.Sequential(*c(7, 32, 5, 2), *c(32, 64, 3, 2), *c(64, 64, 3, 2), *c(64, 128, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


def inp(x0, xT, D, roi):  # (B,H,W) frames, D (B,2,H,W), roi (B,H,W)
    w = warp(x0[:, None], D)[:, 0]; return torch.cat([x0[:, None], xT[:, None], w[:, None], (w - xT).abs()[:, None], D, roi[:, None]], 1)


def smooth_noise(B, roi, a):
    out = torch.zeros(B, 2, 112, 112, device="cuda")
    for sigma in (6.0, 10.0, 14.0):
        idx = [b for b in range(B) if b % 3 == (0, 6.0, 10.0, 14.0).index(sigma) - 1]
        if idx:
            nz = torch.randn(len(idx), 2, 112, 112, device="cuda"); out[idx] = torch.stack([gaussian_blur(nz[:, c:c + 1], sigma)[:, 0] for c in range(2)], 1)
    m = (out.abs().sum(1) * roi).sum((1, 2)) / (2 * roi.sum((1, 2)).clamp_min(1)); out = out / m.clamp_min(1e-6)[:, None, None, None] * a[:, None, None, None]; return out


def main():
    torch.manual_seed(0); np.random.seed(0); trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/trkW_all/model.pt")); trk.eval(); cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}; tr = load(cfg, "TRAIN", 2500)
    roi_all = torch.from_numpy(np.stack([(band_masks(m[None], 7)[0] > 0) | m for m in tr["ed"]]).astype(np.float32)); net = make_net().cuda(); opt = torch.optim.Adam(net.parameters(), lr=3e-4); n = len(tr["ef"])
    for step in range(1, 3001):
        v = np.random.randint(0, n, 16); x = torch.from_numpy(tr["cycle"][v].astype(np.float32)).cuda(); roi = roi_all[v].cuda()
        with torch.no_grad():
            D = trk(torch.cat([x[:, -1:], x[:, :1]], 1)); a = torch.rand(16, device="cuda") * 4; D2 = D + smooth_noise(16, roi, a)
        pred = net(inp(x[:, 0], x[:, -1], D2, roi))[:, 0]; loss = (pred - a).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print(step, "L1 %.3f px" % loss.item(), flush=True)
    net.eval(); b_, d_ = (int(v) for v in Path("runs/seg_b1big/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load("runs/seg_b1big/model.pt")); seg.eval()
    va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); nvid = len(va["ef"]); W = dict(video=[], r=[], err=[], err_syn_check=[])
    with torch.no_grad():
        for i in range(nvid):
            vid = echonet.read_video(f"{ROOT}/Videos/{va['names'][i]}.avi"); masks, beats = auto_beats(seg, vid)
            for a, e in beats:
                m = largest_component(masks[a])
                if m.sum() < 200:
                    continue
                x = torch.from_numpy(zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32)).cuda(); D = direct_fields(trk, x)[-1:]; roi = torch.from_numpy(((band_masks(m[None], 7)[0] > 0) | m).astype(np.float32))[None].cuda(); ed = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
                W["video"].append(i); W["r"].append(float(warp(ed, D).sum() / ed.sum())); W["err"].append(float(net(inp(x[:1], x[-1:], D, roi))[0, 0]))
            if i % 200 == 0:
                print(i, nvid, flush=True)
    vid_, r, err = np.array(W["video"]), np.array(W["r"]), np.array(W["err"]); ef = va["ef"]; proxy = np.abs(100 * (1 - np.clip(r, 1e-3, None) ** 1.5) - ef[vid_]); corr = float(np.corrcoef(err, proxy)[0, 1]); print("corr(predicted field error, actual per-window ratio error) =", round(corr, 3))
    from scipy.stats import spearmanr
    print("spearman:", round(float(spearmanr(err, proxy)[0]), 3), "| predicted error range", np.percentile(err, [5, 50, 95]).round(2))
    k = (ef < 40) | (ef >= 50); y = ef < 40; idx = np.arange(nvid); ok_v = np.array([(vid_ == i).any() for i in range(nvid)]); ok = ok_v & k
    def agg(wts):
        out = np.full(nvid, np.nan)
        for i in range(nvid):
            m = vid_ == i
            if m.any():
                o = np.argsort(r[m]); c = np.cumsum((wts[m] if wts is not None else np.ones(m.sum()))[o]); out[i] = r[m][o][np.searchsorted(c, 0.5 * c[-1])]
        return out
    base = agg(None); S = {"plain median of ratio (baseline)": base, "reliability-weighted median (learned reliability)": agg(np.exp(-err / np.median(err))), "weighted median, inverse-error weights": agg(1.0 / (err + 0.5))}
    rng = np.random.default_rng(0); ii = np.nonzero(ok)[0]; bi = [rng.choice(ii, len(ii)) for _ in range(1000)]; rows = []
    for nm, s in S.items():
        d = [roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], base[j]) for j in bi if y[j].min() != y[j].max()]; au = lambda sel: roc_auc_score(y[sel & ok], s[sel & ok])
        rows.append(dict(score=nm, dev=round(au(idx % 2 == 0), 3), check=round(au(idx % 2 == 1), 3), full=round(au(idx >= 0), 3), paired=round(float(np.mean(d)), 3), lo=round(float(np.percentile(d, 2.5)), 3), hi=round(float(np.percentile(d, 97.5)), 3), corr_pred_vs_actual_error=round(corr, 3)))
    df = pd.DataFrame(rows); df.to_csv("reports/improve2/round6_reliability.csv", index=False); pd.set_option("display.width", 230); print(df.to_string(index=False))


if __name__ == "__main__":
    main()
