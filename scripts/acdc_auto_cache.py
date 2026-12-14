"""Automatic ACDC cache: nothing human (reports/improve2/PREREG_ACDC_AUTO.md). Usage: python -m scripts.acdc_auto_cache train | test   (test needs TPN_ALLOW_TEST=1)
TRAIN patients: masks from the cross-fitting fold model that did NOT see the patient (out-of-fold); TEST patients: average of the 5 fold models. Per patient: segment every frame of every slice (cavity, myocardium); cavity-area curves;
ED = frame of maximal total cavity area in the first third of the cine, ES = frame of minimal area after it; slices with cavity at ED, middle half (ranks 25-75%); crop 112 x 112 around the predicted ED cavity centroid; ED -> ES frames
resampled to 25 and z-scored; predicted ED/ES cavity and myocardium masks. Human masks / Info.cfg frames are stored ONLY for evaluation (ed_h, edm_h, es_h, det_*). Output data/cache/acdc_auto_{split}_sax.npz"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.datasets import acdc  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.models.unet import SegUNet2  # noqa: E402

R = "data/acdc/ACDC/database"


def load_nets():
    nets = []
    for f in range(5):
        n = SegUNet2().cuda(); n.load_state_dict(torch.load(f"runs/acdcseg_f{f}/model.pt")); n.eval(); nets.append(n)
    return nets


@torch.no_grad()
def seg_probs(nets, imgs):  # imgs (M,256,256) -> (M,2,256,256) probabilities averaged over the given nets
    out = []
    for j in range(0, len(imgs), 48):
        x = std_frames(torch.from_numpy(imgs[j:j + 48]).cuda()[:, None]); out.append(torch.stack([torch.sigmoid(n(x)) for n in nets]).mean(0).cpu().numpy())
    return np.concatenate(out)


def crop(a, cy, cx, size=112):
    out = np.zeros((size, size), a.dtype); y0, x0 = cy - size // 2, cx - size // 2; ys, xs = max(0, y0), max(0, x0); ye, xe = min(a.shape[0], y0 + size), min(a.shape[1], x0 + size)
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def clean_myo(myo, cav):
    d = cv2.dilate(cav.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))).astype(bool); m = myo & ~cav & d; return largest_component(m) if m.any() else m


def main(split):
    if split == "test":
        assert os.environ.get("TPN_ALLOW_TEST") == "1"
    nets = load_nets(); sd = dict(np.load("data/cache/acdc_seg_train.npz")); fold_of = dict(zip(sd["patient"], sd["fold"])); human = dict(np.load(f"data/cache/acdc_{split}_sax.npz")); ef_of = dict(zip(human["patient"], human["ef"])); grp_of = dict(zip(human["patient"], human["group"]))
    keys = ("cycle", "ed", "es", "edm", "esm", "ed_h", "es_h", "edm_h", "esm_h"); A = {k: [] for k in keys}; meta = {k: [] for k in ("ef", "group", "patient", "zrel")}; det = {}; pids = acdc.patients(R, split.upper())
    for pid in pids:
        cfg = acdc.read_cfg(Path(R) / ("training" if split == "train" else "testing") / pid / "Info.cfg"); ed_gt, es_gt = int(cfg["ED"]) - 1, int(cfg["ES"]) - 1; T = int(cfg["NbFrame"])
        imgs = acdc.canvas_images(R, split.upper(), pid, list(range(T))); Z = imgs.shape[0]; use = [nets[fold_of[pid]]] if split == "train" else nets
        P = seg_probs(use, imgs.reshape(Z * T, 256, 256)).reshape(Z, T, 2, 256, 256); cav = P[:, :, 0] > 0.5; area = cav.sum((2, 3)).astype(float); valid = area.max(1) >= 200
        if valid.sum() == 0:
            print("no LV found", pid); continue
        tot = area[valid].sum(0); ed_t = int(np.argmax(tot[:max(T // 3, 1) + 1])); es_t = ed_t + int(np.argmin(tot[ed_t:])); det[pid] = (ed_t - ed_gt, es_t - es_gt)
        zs = [z for z in range(Z) if area[z, ed_t] >= 200]; L = len(zs) - 1; pick = zs[int(round(0.25 * L)): int(round(0.75 * L)) + 1] or zs
        gt_ed, gt_es = acdc.canvas_gt(R, split.upper(), pid, ed_gt + 1), acdc.canvas_gt(R, split.upper(), pid, es_gt + 1)
        for z in pick:
            ed_c = largest_component(cav[z, ed_t]); ys, xs = np.nonzero(ed_c)
            if len(xs) < 50:
                continue
            cy, cx = int(round(ys.mean())), int(round(xs.mean())); lo, hi = sorted((ed_t, es_t)); frames = np.stack([crop(imgs[z, t], cy, cx) for t in range(lo, hi + 1)])
            if ed_t > es_t:
                frames = frames[::-1]
            es_c = largest_component(cav[z, es_t]) if cav[z, es_t].any() else np.zeros_like(ed_c); ed_m = clean_myo(P[z, ed_t, 1] > 0.5, ed_c); es_m = clean_myo(P[z, es_t, 1] > 0.5, es_c)
            for k, a in zip(keys, (zscore(resample_time(frames, 25)).astype(np.float16), crop(ed_c, cy, cx), crop(es_c, cy, cx), crop(ed_m, cy, cx), crop(es_m, cy, cx), crop(gt_ed[z, 0], cy, cx), crop(gt_es[z, 0], cy, cx), crop(gt_ed[z, 1], cy, cx), crop(gt_es[z, 1], cy, cx))):
                A[k].append(a)
            meta["ef"].append(ef_of[pid]); meta["group"].append(grp_of[pid]); meta["patient"].append(pid); meta["zrel"].append(z / max(Z - 1, 1))
        print(pid, "ED/ES frame error", det[pid], "slices", len(pick), flush=True)
    dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1); S = {k: np.stack(v) for k, v in A.items()}
    print(f"cavity Dice ED {np.mean([dice(a, b) for a, b in zip(S['ed'], S['ed_h'])]):.3f} ES {np.mean([dice(a, b) for a, b in zip(S['es'], S['es_h'])]):.3f} | myocardium Dice ED {np.mean([dice(a, b) for a, b in zip(S['edm'], S['edm_h'])]):.3f}")
    e = np.array(list(det.values())); print("ED detected within 1 frame: %.0f%%  ES within 1 frame: %.0f%%" % (100 * (np.abs(e[:, 0]) <= 1).mean(), 100 * (np.abs(e[:, 1]) <= 1).mean()))
    np.savez_compressed(f"data/cache/acdc_auto_{split}_sax.npz", **S, **{k: np.array(v) for k, v in meta.items()}, det_ed=e[:, 0], det_es=e[:, 1], det_patient=np.array(list(det.keys())))


if __name__ == "__main__":
    main(sys.argv[1])
