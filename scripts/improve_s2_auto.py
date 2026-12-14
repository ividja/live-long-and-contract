"""S2 evaluation, FULLY AUTOMATIC multi-beat on adult VAL (nothing human at test time): segmentation net -> area curve -> beat windows (ED peak -> next trough) -> direct ED-anchored tracker (label-trained trkS_*)
-> tracked cavity-area ratio of the PREDICTED ED outline per beat, median over beats; also saves per-window segment features for readouts. Usage: python -m scripts.improve_s2_auto TRACKER SEGRUN [MAXV]
Output data/cache/s2auto_TRACKER_SEGRUN.npz and AUROC (EF<40 vs >=50) dev/check/full printed + appended to reports/improve2/s2_auto.csv. TEST untouched."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


@torch.no_grad()
def direct_fields(model, x):
    """x (T,H,W) -> D (T,2,H,W) ED-anchored displacement fields, D_0 = 0."""
    f0 = x[:1].expand(len(x) - 1, -1, -1)[:, None]; d = model(torch.cat([x[1:, None], f0], 1)); return torch.cat([torch.zeros_like(d[:1]), d])


def main(trk, segrun, maxv=10 ** 9):
    maxv = int(maxv); cfgp = Path(f"runs/{trk}/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); model = RegUNet(base=bb, depth=dd).cuda(); model.load_state_dict(torch.load(f"runs/{trk}/model.pt")); model.eval()
    b_, d_ = (int(v) for v in Path(f"runs/{segrun}/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load(f"runs/{segrun}/model.pt")); seg.eval()
    data = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); n = min(len(data["ef"]), maxv); W = dict(video=[], cavr=[], feats=[]); nb = []
    for i in range(n):
        vid = echonet.read_video(f"{ROOT}/Videos/{data['names'][i]}.avi"); masks, beats = auto_beats(seg, vid); used = 0
        for a, e in beats:
            mask = largest_component(masks[a])
            if mask.sum() < 200:
                continue
            x = torch.from_numpy(zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32)).cuda(); D = direct_fields(model, x); band = band_masks(mask[None], 7)[0]
            sg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]
            W["feats"].append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float16)); e_ = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
            W["video"].append(i); W["cavr"].append(float(warp(e_, D[-1:]).sum() / e_.sum())); used += 1
        nb.append(used)
        if i % 200 == 0:
            print(i, n, flush=True)
    vid_, cav = np.array(W["video"]), np.array(W["cavr"]); med = np.array([np.median(cav[vid_ == i]) if (vid_ == i).any() else np.nan for i in range(n)]); ef = data["ef"][:n]
    np.savez(f"data/cache/s2auto_{trk}_{segrun}.npz", video=vid_, cavr=cav, feats=np.stack(W["feats"]), med=med, ef=ef, n_beats=np.array(nb))
    k = ((ef < 40) | (ef >= 50)) & ~np.isnan(med); au = lambda ii: roc_auc_score(ef[ii & k] < 40, med[ii & k]); idx = np.arange(n); r = dict(tracker=trk, seg=segrun, auroc_dev=round(au(idx % 2 == 0), 3), auroc_check=round(au(idx % 2 == 1), 3), auroc_full=round(au(idx >= 0), 3), no_beat=int(np.isnan(med).sum()))
    print(r); pd.DataFrame([r]).to_csv("reports/improve2/s2_auto.csv", mode="a", header=not os.path.exists("reports/improve2/s2_auto.csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
