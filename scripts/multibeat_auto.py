"""Fully automatic multi-beat TPN extraction: NO human outline and NO labelled ED/ES frames at test time.
Usage: python -m scripts.multibeat_auto SPLIT N TAG START STEP MAXV SEGRUN
A segmentation network (SEGRUN, trained on training-set ED outlines) outlines the LV cavity in every frame of the whole video; the area curve
gives the beats (peaks = ED, troughs = ES); the predicted mask at each ED frame is that beat's outline. Everything after that is as in
scripts/multibeat.py (tracker + refinement, wedge features, cavity heads), so the saved arrays have the same format."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.train_local_adult import region_masks  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

ROOT = "data/EchoNet/raw/EchoNet-Dynamic"


def largest_component(m):
    n, lab = cv2.connectedComponents(m.astype(np.uint8))
    if n <= 1:
        return m.astype(bool)
    k = 1 + int(np.argmax([(lab == j).sum() for j in range(1, n)])); return lab == k


@torch.no_grad()
def auto_beats(seg, vid):
    """Predicted cavity masks for every frame, area curve, beat windows (ED peak -> next ES trough)."""
    x = std_frames(torch.from_numpy(vid).cuda()[:, None]); masks = []
    for j in range(0, len(x), 128):
        masks.append((torch.sigmoid(seg(x[j:j + 128])) > 0.5)[:, 0].cpu().numpy())
    masks = np.concatenate(masks); a = masks.reshape(len(masks), -1).sum(1).astype(float); sm = np.convolve(a, np.ones(5) / 5, mode="same")
    prom = 0.1 * (sm.max() - sm.min()) + 1e-6; pk, _ = find_peaks(sm, distance=12, prominence=prom); tr, _ = find_peaks(-sm, distance=12, prominence=prom); out = []
    for t in tr:
        prev = pk[pk < t]
        if len(prev) and t - prev[-1] >= 5:
            out.append((int(prev[-1]), int(t)))
    return masks, out


def main(split, n, tag, start, step, maxv, segrun):
    n, start, step, maxv = int(n), int(start), int(step), int(maxv)
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load(f"runs/{os.environ.get('TPN_TRACKER', 'trk6_s0')}/model.pt")); model.eval()
    b_, d_ = (int(v) for v in Path(f"runs/{segrun}/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load(f"runs/{segrun}/model.pt")); seg.eval()
    data = load({"data_seed": 0, "data_root": ROOT}, split, n); idx = np.arange(start, len(data["ef"]), step)[:maxv]
    heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/{os.environ.get('TPN_HEADS', 'lna_shared_cavity')}_s{s}/model.pt")); h.eval(); heads.append(h)
    W = dict(video=[], feats=[], brk=[], cavr=[], n_beats=[])
    for i in idx:
        vid = echonet.read_video(f"{ROOT}/Videos/{data['names'][i]}.avi"); masks, beats = auto_beats(seg, vid); used = 0
        for a, e in beats:
            mask = largest_component(masks[a])
            if mask.sum() < 200:
                continue
            cyc = zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32); band = band_masks(mask[None], 7)[0]; x = torch.from_numpy(cyc).cuda()
            with torch.no_grad():
                D = chain_fields(predict_fields(model, x))
            D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
            sg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]
            F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1); Dn = D.cpu().numpy(); reg = region_masks(mask, band, "cavity"); b = []
            for h in heads:
                Q = qtraj(h, cyc, reg, Dn); b.append(np.linalg.norm(Q[:, 1:] - Q[:, :1], axis=-1))
            e_ = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
            W["video"].append(int(i)); W["feats"].append(F.astype(np.float16)); W["brk"].append(np.stack(b)); W["cavr"].append(float(warp(e_, D[-1:]).sum() / e_.sum())); used += 1
        W["n_beats"].append(used)
        if len(W["n_beats"]) % 50 == 0:
            print(len(W["n_beats"]), len(idx), "windows", len(W["video"]), flush=True)
    np.savez(f"data/cache/multibeat_{tag}.npz", video=np.array(W["video"]), is_label=np.zeros(len(W["video"]), bool), feats=np.stack(W["feats"]), brk=np.stack(W["brk"]), cavr=np.array(W["cavr"]),
             n_beats=np.array(W["n_beats"]), matched=np.zeros(len(W["n_beats"]), bool), idx=idx)
    print(tag, "videos", len(idx), "windows", len(W["video"]), "median beats", float(np.median(W["n_beats"])), "videos with no beat", int((np.array(W["n_beats"]) == 0).sum()))


if __name__ == "__main__":
    main(*sys.argv[1:8])
