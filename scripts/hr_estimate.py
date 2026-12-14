"""Heart rate from our model. Three estimators per full video (fps from the file):
  seg_ac  : autocorrelation of the cavity area curve of the ED-trained segmenter (the same segmenter used for the beat windows); lag from the dataset's plausible heart-rate range (adult 40-160, pediatric 60-200, fetal 100-200 bpm), at most 0.6 T, HR = 60 / lag (parabolic refinement).
  seg_pk  : peaks of the smoothed area curve (the beat detector of the pipeline), HR = 60 (n - 1) / (t_last - t_first).
  ss      : model-free reference, mean frame self-similarity (56 x 56 pixel correlation of frames t and t + lag), same lag range.
Datasets (full videos): EchoNet-Dynamic test (adult A4C, fps 47-53), EchoNet-Pediatric A4C and PSAX test (fps 30-50, short videos). Segmenter per dataset: adult_b48e40_c50, ped_a4c_v2, ped_psax_v2. Output reports/hr/hr_{dataset}.csv.
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_estimate DATASET|fetal"""
import sys

import cv2
import numpy as np
import os
import pandas as pd
import torch
from scipy.signal import find_peaks

from src.models.unet import SegUNet


def load(tag):
    ck = torch.load(f"runs/segED_{tag}/model.pt"); net = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); net.load_state_dict(ck["state"]); return net.eval()


def read(path):
    cap = cv2.VideoCapture(path); fps = cap.get(5); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return np.stack(fr).astype(np.float32), fps


def refine(c, k):
    if 0 < k < len(c) - 1:
        d = c[k - 1] - 2 * c[k] + c[k + 1]
        return k + float(np.clip(0.5 * (c[k - 1] - c[k + 1]) / d if d != 0 else 0.0, -0.5, 0.5))
    return float(k)


def best_lag(c, lags):
    k = lags[0] + int(np.argmax(c[lags[0]:lags[-1] + 1])); return refine(c, k), float(c[k])


os.makedirs("reports/hr", exist_ok=True)  # outputs of the heart-rate scripts
HRR = {'adult': (40, 160), 'ped_a4c': (60, 200), 'ped_psax': (60, 200), 'fetal': (100, 200)}


def estimate(v, fps, net, hr_range=(30, 240)):
    T = len(v); z = (v - v.mean()) / (v.std() + 1e-6)
    with torch.no_grad():
        m = np.concatenate([(torch.sigmoid(net(torch.from_numpy(z[i:i + 64])[:, None].cuda()))[:, 0] > .5).cpu().numpy() for i in range(0, T, 64)])
    a = m.reshape(T, -1).sum(1).astype(float); lo = max(2, int(round(60 * fps / hr_range[1]))); hi = min(int(round(60 * fps / hr_range[0])), int(0.6 * T)); out = dict(frames=T, fps=fps, sec=T / fps)
    if hi <= lo + 1:
        return dict(out, seg_ac=np.nan, seg_pk=np.nan, ss=np.nan, ac_peak=np.nan, ss_peak=np.nan)
    x = a - np.polyval(np.polyfit(np.arange(T), a, 1), np.arange(T)); x = x - x.mean(); ac = np.correlate(x, x, "full")[T - 1:]; ac = ac / (ac[0] + 1e-9)
    lag, pk_ = best_lag(ac, np.arange(lo, hi + 1)); out["seg_ac"] = 60 * fps / lag; out["ac_peak"] = pk_
    sm = np.convolve(a, np.ones(3) / 3, mode="same"); prom = .08 * (sm.max() - sm.min()) + 1e-6; pks, _ = find_peaks(sm, distance=max(2, lo), prominence=prom)
    out["seg_pk"] = 60 * fps * (len(pks) - 1) / (pks[-1] - pks[0]) if len(pks) >= 3 else np.nan
    s = np.stack([cv2.resize(f, (56, 56), interpolation=cv2.INTER_AREA) for f in v]).reshape(T, -1); s = s - s.mean(0, keepdims=True); s = s - s.mean(1, keepdims=True); s = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-6)
    sim = np.array([np.mean(np.sum(s[:T - l] * s[l:], 1)) for l in range(hi + 3)]); pk2, pr = find_peaks(sim, prominence=0.01)
    pk2 = [(p_, q_) for p_, q_ in zip(pk2, pr["prominences"]) if lo <= p_ <= hi]
    if pk2:
        p_, q_ = max(pk2, key=lambda t: t[1]); out["ss"] = 60 * fps / refine(sim, p_); out["ss_peak"] = float(q_)
    else:
        out["ss"] = np.nan; out["ss_peak"] = np.nan
    return out


if __name__ == "__main__":
    ds = sys.argv[1]
    if ds == "fetal":
        net = load("ped_a4c_v2"); rows = []
        for n in ["NORMAL", "CHD-AVSD", "CHD-Septumdefect"]:
            v = np.load(f"data/fetal/work/{n}_112.npy").astype(np.float32); rows.append(dict(name=n, **estimate(v, 30.0, net, HRR['fetal'])))
        df = pd.DataFrame(rows); print(df.round(1).to_string())
    else:
        if ds == "adult":
            fl = pd.read_csv("data/EchoNet/raw/EchoNet-Dynamic/FileList.csv"); fl = fl[fl.Split == "TEST"]; items = [(f"data/EchoNet/raw/EchoNet-Dynamic/Videos/{n}.avi", dict(name=n, ef=e)) for n, e in zip(fl.FileName, fl.EF)]; net = load("adult_b48e40_c50")
        else:
            view = "A4C" if ds == "ped_a4c" else "PSAX"; root = f"data/EchoNetPediatric/echonetpediatric/pediatric_echo_avi/pediatric_echo_avi/{view}"; fl = pd.read_csv(f"{root}/FileList.csv"); T = np.load(f"data/cache/targets_ped_{view.lower()}.npz", allow_pickle=True); te = set(str(x) if str(x).endswith(".avi") else str(x) + ".avi" for x in T["names_te"]); fl = fl[fl.FileName.isin(te)]; items = [(f"{root}/Videos/{n}", dict(name=n, ef=e, age=a)) for n, e, a in zip(fl.FileName, fl.EF, fl.Age)]; net = load("ped_a4c_v2" if ds == "ped_a4c" else "ped_psax_v2")
        rows = []
        for k, (p, meta) in enumerate(items):
            v, fps = read(p); rows.append(dict(meta, **estimate(v, fps, net, HRR[ds])))
            if k % 200 == 0:
                print(ds, k, len(items), flush=True)
        pd.DataFrame(rows).to_csv(f"reports/hr/hr_{ds}.csv", index=False); print("done", ds)
