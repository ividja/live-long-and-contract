"""Round 6 feature extraction (reports/improve2/PREREG_ROUND6.md). Usage: python -m scripts.round6_extract train|val
Tracker trkW_all (direct ED-anchored fields). Per window: tracked ratio r and the global area-ratio curve (25), wedge-area curves (6,25,1), strain features (6,25,3), frozen label-free CAVITY heads (lna_shared_cavity_s0-2) and WALL heads
(lna_shared_wall_s0-2) quantity trajectories q (6,25,4, seed-averaged) and break maps (3,6,24), image-quality features. train = the 2,500 labelled ED->ES TRAIN cycles (human ED outline); val = FULLY AUTOMATIC windows
(segmentation net seg_b1big outline and beats). Output data/cache/round6_{train,val}.npz"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

TRK = "trkW_all"


def load_heads(prefix):
    hs = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/{prefix}_s{s}/model.pt")); h.eval(); hs.append(h)
    return hs


def blocks(model, hc, hw, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); D = direct_fields(model, x); band = band_masks(m[None], 7)[0]; sg, U, V = a4c_segments(m, band); wedge = a4c_segments(m, m.astype(np.float32))[0]
    e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); curve = (warp(e.expand(len(D), -1, -1, -1).contiguous(), D).sum((1, 2, 3)) / e.sum()).cpu().numpy(); Dn = D.cpu().numpy()
    wc = np.asarray(cavity_wedge_features(D, wedge)); F = np.asarray(segment_features(D, sg, U, V)); out = dict(r=float(curve[-1]), curve=curve, wedge=wc, strain=F)
    for name, heads, reg in (("c", hc, wedge), ("w", hw, sg)):
        Q = [qtraj(h, cyc, reg, Dn) for h in heads]; out["q" + name] = np.mean(Q, 0).astype(np.float16); out["brk" + name] = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in Q])
    ring = band > 0; cav = m > 0; f0 = cyc[0]; lap = cv2.Laplacian(f0.astype(np.float32), cv2.CV_32F)
    out["quality"] = np.array([m.sum(), (f0[ring].mean() - f0[cav].mean()), f0[cav].std(), f0[ring].std(), lap.var(), np.abs(np.diff(cyc, axis=0)).mean(), curve[len(curve) // 2]], np.float32)
    return out


@torch.no_grad()
def main(which):
    cfgp = Path(f"runs/{TRK}/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); model = RegUNet(base=bb, depth=dd).cuda(); model.load_state_dict(torch.load(f"runs/{TRK}/model.pt")); model.eval()
    hc, hw = load_heads("lna_shared_cavity"), load_heads("lna_shared_wall"); R = []; video = []
    if which == "train":
        tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500)
        for i in range(len(tr["ef"])):
            R.append(blocks(model, hc, hw, tr["cycle"][i].astype(np.float32), tr["ed"][i])); video.append(i)
            if i % 250 == 0:
                print(i, flush=True)
        ef = tr["ef"]
    else:
        b_, d_ = (int(v) for v in Path("runs/seg_b1big/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load("runs/seg_b1big/model.pt")); seg.eval()
        va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); ef = va["ef"]
        for i in range(len(ef)):
            vid = echonet.read_video(f"{ROOT}/Videos/{va['names'][i]}.avi"); masks, beats = auto_beats(seg, vid)
            for a, e in beats:
                m = largest_component(masks[a])
                if m.sum() < 200:
                    continue
                R.append(blocks(model, hc, hw, zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32), m)); video.append(i)
            if i % 200 == 0:
                print(i, len(ef), flush=True)
    np.savez(f"data/cache/round6_{which}.npz", video=np.array(video), ef=ef, **{k: np.stack([r[k] for r in R]) for k in R[0]}); print("saved", len(R))


if __name__ == "__main__":
    main(sys.argv[1])
