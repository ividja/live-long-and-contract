"""Hemodynamic timing features per EchoNet video from the segmenter's full-video area curve (scripts.multibeat_v2): heart rate, systolic fraction, normalised peak ejection / filling rates, diastasis fraction. Output dict per split."""
import numpy as np
import pandas as pd


def timing(split):
    d = np.load(f"reports/phase3/multibeat/{split}.npz", allow_pickle=True); fl = pd.read_csv("data/EchoNet/raw/EchoNet-Dynamic/FileList.csv").set_index("FileName"); F = []
    for a, pk, tr, nme in zip(d["curve"], d["peaks"], d["troughs"], d["names"]):
        fps = float(fl.loc[nme, "FPS"]); sm = np.convolve(a, np.ones(5) / 5, mode="same"); row = [np.nan] * 7
        if len(pk) >= 2:
            per = np.diff(pk).mean(); hr = 60 * fps / per; sf, pe, pf, ds = [], [], [], []
            for p0, p1 in zip(pk[:-1], pk[1:]):
                t = [x for x in tr if p0 < x < p1]
                if not t:
                    continue
                t = t[0]; amp = max(sm[p0] - sm[t], 1e-6); sf.append((t - p0) / (p1 - p0)); sys_ = np.diff(sm[p0:t + 1]); dia = np.diff(sm[t:p1 + 1])
                if len(sys_) and len(dia):
                    pe.append(-sys_.min() / amp * fps); pf.append(dia.max() / amp * fps); ds.append(float((sm[t:p1 + 1] > sm[p1] - .05 * amp).mean()))
            if sf:
                row = [hr, np.mean(sf), np.mean(pe), np.mean(pf), np.mean(ds), per / fps, len(sf)]
        F.append(row)
    return np.array(F), d["ef"].astype(float), d["names"].astype(str)


NAMES = ["HR", "sys_frac", "peak_eject", "peak_fill", "diastasis", "period_s", "n_beats"]
