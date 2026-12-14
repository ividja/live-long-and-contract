"""Multi-beat TPN extraction. Usage: python -m scripts.multibeat SPLIT N TAG START STEP NORMALS_ONLY MAXV
For each video: label-free beat windows (ED-similarity curve) over the whole video; each window (resampled to 25 frames) goes through the tracker +
refinement; the human ED outline is moved to each beat's ED frame by registering that frame to the labelled ED frame (no new annotation).
Per window it stores the 4-channel segment features (wall strain x3 + cavity-wedge area change), the cavity-head break magnitudes (3 seeds) and the
tracked global cavity ratio. Saves data/cache/multibeat_TAG.npz."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.train_local_adult import region_masks  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.beats import detect_beats  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

ROOT = "data/EchoNet/raw/EchoNet-Dynamic"


def main(split, n, tag, start, step, normals_only, maxv):
    n, start, step, maxv = int(n), int(start), int(step), int(maxv)
    cfg = yaml.safe_load(open("runs/trk6_s0/config.yaml")); model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trk6_s0/model.pt")); model.eval()
    data = load({"data_seed": 0, "data_root": ROOT}, split, n); fl, tr = echonet.load_index(ROOT)
    idx = np.arange(start, len(data["ef"]), step)
    if int(normals_only):
        idx = idx[data["ef"][idx] >= 50]
    idx = idx[:maxv]
    heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lna_shared_cavity_s{s}/model.pt")); h.eval(); heads.append(h)
    W = dict(video=[], is_label=[], feats=[], brk=[], cavr=[], n_beats=[], matched=[])
    for i in idx:
        name = str(data["names"][i]); rows = tr[tr.FileName == name + ".avi"]; fr = sorted(rows.Frame.unique()); f0, fes = int(fr[0]), int(fr[1])
        vid = echonet.read_video(f"{ROOT}/Videos/{name}.avi"); mask0 = data["ed"][i]
        beats, _ = detect_beats(vid, f0, mask0); matched = any(a == f0 and abs(e - fes) <= 3 for a, e in beats)
        frame0 = torch.from_numpy(zscore(vid[f0]).astype(np.float32)).cuda()
        for a, e in beats:
            cyc = zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32)
            if a == f0:
                mask = mask0
            else:  # move the labelled ED outline to this beat's ED frame by registering that frame to the labelled one
                pair = torch.stack([frame0, torch.from_numpy(zscore(vid[a]).astype(np.float32)).cuda()]); Dp = refine(pair, torch.zeros(2, 2, 112, 112, device="cuda"), steps=100, lam=0.5, lam_fold=100.0)
                mask = (warp(torch.from_numpy(mask0.astype(np.float32))[None, None].cuda(), Dp[1:2])[0, 0] > 0.5).cpu().numpy()
            if mask.sum() < 200:
                continue
            band = band_masks(mask[None], 7)[0]; x = torch.from_numpy(cyc).cuda()
            with torch.no_grad():
                D = chain_fields(predict_fields(model, x))
            D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
            seg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]
            F = np.concatenate([segment_features(D, seg, U, V), cavity_wedge_features(D, wedge)], -1); Dn = D.cpu().numpy()
            reg = region_masks(mask, band, "cavity"); b = []
            for h in heads:
                Q = qtraj(h, cyc, reg, Dn); b.append(np.linalg.norm(Q[:, 1:] - Q[:, :1], axis=-1))
            e_ = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
            W["video"].append(int(i)); W["is_label"].append(a == f0); W["feats"].append(F.astype(np.float16)); W["brk"].append(np.stack(b)); W["cavr"].append(float(warp(e_, D[-1:]).sum() / e_.sum()))
        W["n_beats"].append(len(beats)); W["matched"].append(matched)
        if len(W["n_beats"]) % 50 == 0:
            print(len(W["n_beats"]), len(idx), "windows", len(W["video"]), flush=True)
    np.savez(f"data/cache/multibeat_{tag}.npz", video=np.array(W["video"]), is_label=np.array(W["is_label"]), feats=np.stack(W["feats"]), brk=np.stack(W["brk"]), cavr=np.array(W["cavr"]),
             n_beats=np.array(W["n_beats"]), matched=np.array(W["matched"]), idx=idx)
    print(tag, "videos", len(idx), "windows", len(W["video"]), "median beats", float(np.median(W["n_beats"])), "labelled beat re-found", float(np.mean(W["matched"])))


if __name__ == "__main__":
    main(*sys.argv[1:8])
