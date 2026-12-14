"""Multi-beat v2 proxies per echo video (no human outline, no labelled frames at inference): the ED-trained segmenter (segED_adult_b48e40_c50) outlines the cavity in every frame; the smoothed area curve gives beats (peak -> next trough); per beat: v2 tracker (b32d4_edonly_s4000, chained) tracked cavity area ratio at ES from the PREDICTED outline at the ED peak, and the segmenter min-area ratio.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.multibeat_v2 VAL|TEST [N]
Output reports/phase3/multibeat/{split}.npz: object arrays per video of per-beat (r_trk, r_seg), ef, names."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT  # noqa: E402
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import load, predict_fields  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

split = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 1300; seg = load_model("adult_b48e40_c50"); trk = tracker_v2("adult"); d = load({"data_seed": 0, "data_root": ROOT}, split, N); R = []; CURVES, PKS, TRS = [], [], []
for i in range(len(d["ef"])):
    vid = echonet.read_video(f"{ROOT}/Videos/{d['names'][i]}.avi"); x = std_frames(torch.from_numpy(vid).cuda()[:, None])
    with torch.no_grad():
        masks = np.concatenate([(torch.sigmoid(seg(x[j:j + 128])) > .5)[:, 0].cpu().numpy() for j in range(0, len(x), 128)])
    a = masks.reshape(len(masks), -1).sum(1).astype(float); sm = np.convolve(a, np.ones(5) / 5, mode="same"); prom = .1 * (sm.max() - sm.min()) + 1e-6; pk, _ = find_peaks(sm, distance=12, prominence=prom); tr, _ = find_peaks(-sm, distance=12, prominence=prom); beats = []
    for t in tr:
        prev = pk[pk < t]
        if len(prev) and t - prev[-1] >= 5:
            beats.append((int(prev[-1]), int(t)))
    CURVES.append(a.astype(np.float32)); PKS.append(pk.astype(int)); TRS.append(tr.astype(int)); rows = []
    for p, t in beats:
        m = largest_component(masks[p])
        if m.sum() < 200:
            continue
        cyc = zscore(resample_time(vid[p:t + 1], 25)).astype(np.float32)
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, torch.from_numpy(cyc).cuda())); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); r = float(warp(e, D[-1:]).sum() / e.sum())
        rows.append((r, float(a[t] / max(a[p], 1))))
    R.append(np.array(rows, np.float32).reshape(-1, 2))
    if i % 100 == 0:
        print(i, len(R[-1]), flush=True)
Path("reports/phase3/multibeat").mkdir(parents=True, exist_ok=True); o = np.empty(len(R), object); o[:] = R; oc = np.empty(len(R), object); oc[:] = CURVES; op = np.empty(len(R), object); op[:] = PKS; ot = np.empty(len(R), object); ot[:] = TRS; np.savez(f"reports/phase3/multibeat/{split}.npz", beats=o, curve=oc, peaks=op, troughs=ot, ef=d["ef"].astype(float), names=np.asarray(d["names"]).astype(str)); print("done", flush=True)
