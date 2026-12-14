"""Heart rate from the TRACKER (no segmenter in the signal): the step fields d_t of the adult tracker over the whole video give
  trk_div : mean divergence of the step field over the central image region, cumulated over time (area-change signal of the moving cavity), autocorrelation lag
  trk_spd : mean step-field speed (peaks at systole and diastole), autocorrelation lag; doubled-peak safe via best lag in the HR range
Compared with the HMC-QU marked cycle (see hr_hmcqu.py). Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_tracker"""
import os, sys
import cv2, numpy as np, pandas as pd, torch, yaml
from scipy.stats import spearmanr, pearsonr
from scripts.hr_estimate import read, best_lag
from scripts.train_baseline import predict_fields
from src.models.unet import RegUNet
from scripts.hr_hmcqu_ref import ITEMS


def load_trk(tag):
    cfg = yaml.safe_load(open(f"runs/{tag}/config.yaml")); m = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); m.load_state_dict(torch.load(f"runs/{tag}/model.pt")); return m.eval()


@torch.no_grad()
def signals(v, trk):
    T = len(v); z = torch.from_numpy(((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)).cuda(); d = predict_fields(trk, z)  # (T-1,2,H,W)
    H = d.shape[-1]; c = slice(H // 5, 4 * H // 5)
    dx = torch.gradient(d[:, 0], dim=-1)[0]; dy = torch.gradient(d[:, 1], dim=-2)[0]; div = (dx + dy)[:, c, c].mean((1, 2)).cpu().numpy(); spd = d.norm(dim=1)[:, c, c].mean((1, 2)).cpu().numpy()
    return np.cumsum(div), spd


def hr_ac(x, fps, hr=(40, 160)):
    T = len(x); x = x - np.polyval(np.polyfit(np.arange(T), x, 1), np.arange(T)); x = x - x.mean(); ac = np.correlate(x, x, "full")[T - 1:]; ac = ac / (ac[0] + 1e-9)
    lo = max(2, int(round(60 * fps / hr[1]))); hi = min(int(round(60 * fps / hr[0])), int(0.6 * T))
    if hi <= lo + 1: return np.nan
    lag, _ = best_lag(ac, np.arange(lo, hi + 1)); return 60 * fps / lag


if __name__ == "__main__":
    trk = load_trk("b32d4_edonly_s4000"); out = []
    for name, p, a, b in ITEMS:
        v, fps = read(p); v = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in v]); dv, sp = signals(v, trk)
        out.append(dict(name=name, ref=60 * fps / (b - a), trk_div=hr_ac(dv, fps), trk_spd=hr_ac(sp, fps)))
    df = pd.DataFrame(out); df.to_csv("reports/hr/hr_tracker_hmcqu.csv", index=False)
    old = pd.read_csv("reports/hr/hr_hmcqu.csv"); df = df.merge(old[["name", "seg_ac"]], on="name")
    df["fuse"] = df[["trk_div", "seg_ac"]].median(1)
    for k in ["trk_div", "trk_spd", "seg_ac", "fuse"]:
        m = df[["ref", k]].dropna(); e = m[k] - m.ref
        print(k, "n", len(m), "MAE %.1f" % e.abs().mean(), "bias %.1f" % e.mean(), "within10 %.2f" % (e.abs() < 10).mean(), "r %.2f" % pearsonr(m.ref, m[k])[0], "rho %.2f" % spearmanr(m.ref, m[k])[0])
