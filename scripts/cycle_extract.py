"""Full-cycle (ED -> ES -> ED, one auto beat = peak to next peak of the segmenter area curve) Penrose-cycle trajectories on EchoNet A4C. Per beat: v2 tracker (adult, chained fields over the whole cycle), predicted ED outline (ED-trained segmenter at the peak frame), 6 a4c segments x 25 frames x 4 features (scripts.v2_hc_train recipe), tracked cavity area curve (25), closure defect = mean |D_end| inside the outline (the chained field should return to identity after a full cycle).
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.cycle_extract TRAIN|VAL|TEST [N]
Output reports/phase3/cycle/{split}.npz (F object (n,) of (nb,6,25,4) float16, area (nb,25), closure (nb), ef, names)."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.v2_hc_train as T  # noqa: E402
from scripts.matrix_ours import ROOT  # noqa: E402
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

split = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else (2500 if split == "TRAIN" else 1300); seg = load_model("adult_b48e40_c50"); trk = T.tracker_v2("adult"); T.P = T.part("a4c"); d = load({"data_seed": 0, "data_root": ROOT}, split, N)
idx = np.random.default_rng(0).permutation(len(d["ef"]))[:700] if split == "TRAIN" else np.arange(len(d["ef"])); FS_, AR, CL, EF, NM = [], [], [], [], []
for i in idx:
    vid = echonet.read_video(f"{ROOT}/Videos/{d['names'][i]}.avi"); x = std_frames(torch.from_numpy(vid).cuda()[:, None])
    with torch.no_grad():
        masks = np.concatenate([(torch.sigmoid(seg(x[j:j + 128])) > .5)[:, 0].cpu().numpy() for j in range(0, len(x), 128)])
    a = masks.reshape(len(masks), -1).sum(1).astype(float); sm = np.convolve(a, np.ones(5) / 5, mode="same"); prom = .1 * (sm.max() - sm.min()) + 1e-6; pk, _ = find_peaks(sm, distance=12, prominence=prom); Fb, Ab, Cb = [], [], []
    for p0, p1 in zip(pk[:-1], pk[1:]):
        m = largest_component(masks[p0])
        if m.sum() < 200 or p1 - p0 < 12:
            continue
        cyc = zscore(resample_time(vid[p0:p1 + 1], 25)).astype(np.float32); band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, torch.from_numpy(cyc).cuda())); sg, U, V = T.P(m, band); wedge = T.P(m, m.astype(np.float32))[0]; Fm = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float16); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
            ar = (warp(e.expand(len(D), -1, -1, -1), D).flatten(1).sum(1) / e.sum()).cpu().numpy(); cl = float((torch.sqrt(D[-1][0] ** 2 + D[-1][1] ** 2) * e[0, 0]).sum() / e.sum() / np.sqrt(m.sum()))
        Fb.append(Fm); Ab.append(ar); Cb.append(cl)
    FS_.append(np.stack(Fb) if Fb else np.zeros((0, 6, 25, 4), np.float16)); AR.append(np.stack(Ab) if Ab else np.zeros((0, 25), np.float32)); CL.append(np.array(Cb, np.float32)); EF.append(float(d["ef"][i])); NM.append(str(d["names"][i]))
    if len(EF) % 100 == 0:
        print(len(EF), flush=True)
Path("reports/phase3/cycle").mkdir(parents=True, exist_ok=True)
o = np.empty(len(EF), object); o[:] = FS_; oa = np.empty(len(EF), object); oa[:] = AR; oc = np.empty(len(EF), object); oc[:] = CL
np.savez(f"reports/phase3/cycle/{split.lower()}.npz", F=o, area=oa, closure=oc, ef=np.array(EF), names=np.array(NM)); print("done", flush=True)
