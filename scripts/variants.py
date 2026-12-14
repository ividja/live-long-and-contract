"""Improvement experiments for the label-free cavity-shrinkage score on adult A4C val. Usage:
  python -m scripts.variants NAME [NAME ...]     (names defined in VARIANTS; per-video ES/ED tracked cavity ratio saved to data/cache/variants/NAME.npy)
Development half = even-indexed val videos (640), check half = odd-indexed (635). Ratios are computed for the development half only unless
the name ends in '@check'. No labels are used by any variant."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.models.warp import warp  # noqa: E402

BASE = dict(steps=100, lam=0.5, lam_inc=20.0, lam_fold=100.0)
VARIANTS = {
    "base_trk6s0": dict(tracker="trk6_s0", kw={}),
    "A1a_lcn": dict(tracker="trk6_s0", kw=dict(prep="lcn")),
    "A1b_grad": dict(tracker="trk6_s0", kw=dict(prep="grad")),
    "A2a_t2_1": dict(tracker="trk6_s0", kw=dict(lam_t2=1.0)),
    "A2b_t2_10": dict(tracker="trk6_s0", kw=dict(lam_t2=10.0)),
    "A3_trk6s1": dict(tracker="trk6_s1", kw={}),
    "A3_trk6s2": dict(tracker="trk6_s2", kw={}),
    "A4a_noinc": dict(tracker="trk6_s0", kw=dict(lam_inc=0.0)),
    "B3_seg2": dict(tracker="trk6_s0", seg="seg_b1big", kw=dict(lam_seg=2.0)),
    "B3_seg10": dict(tracker="trk6_s0", seg="seg_b1big", kw=dict(lam_seg=10.0)),
    "B3_seg10_noinc": dict(tracker="trk6_s0", seg="seg_b1big", kw=dict(lam_seg=10.0, lam_inc=0.0)),
    "A4b_fine": dict(tracker="trk6_s0", kw=dict(lam_inc=0.0, lam=0.2, ctrl=2, steps=150)),
}


def intensity_ratio(cyc, ed, roi_k=8):
    """Tracking-free cavity area ratio ES/ED: dark connected region (Otsu inside the ED-dilated ROI) containing the ED centroid, frame T vs 0."""
    roi = cv2.dilate(ed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * roi_k + 1, 2 * roi_k + 1))).astype(bool)
    ys, xs = np.nonzero(ed); cy, cx = int(ys.mean()), int(xs.mean()); out = []
    for t in (0, len(cyc) - 1):
        f = cv2.GaussianBlur(cyc[t].astype(np.float32), (0, 0), 1.5); v = f[roi]; lo, hi = np.percentile(v, 1), np.percentile(v, 99)
        u8 = np.clip((f - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8); thr, _ = cv2.threshold(u8[roi].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = ((u8 < thr) & roi).astype(np.uint8); n, lab = cv2.connectedComponents(dark)
        lbl = lab[cy, cx]
        if lbl == 0:  # centroid not dark: take the largest dark component
            lbl = 1 + int(np.argmax([(lab == k).sum() for k in range(1, n)])) if n > 1 else 0
        out.append(float((lab == lbl).sum()) if lbl > 0 else 1.0)
    return out[1] / max(out[0], 1.0)


def main(*names):
    va = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "VAL", 1300); bands = band_masks(va["ed"], 7)
    for name in names:
        half = "check" if name.endswith("@check") else "dev"; base = name.replace("@check", "")
        idx = np.arange(1 if half == "check" else 0, len(va["ef"]), 2); out = []
        if base == "A5_intensity":
            out = [intensity_ratio(va["cycle"][i].astype(np.float32), va["ed"][i]) for i in idx]
        else:
            v = VARIANTS[base]; cfg = yaml.safe_load(open(f"runs/{v['tracker']}/config.yaml"))
            model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); model.load_state_dict(torch.load(f"runs/{v['tracker']}/model.pt")); model.eval()
            segnet = None
            if v.get("seg"):
                b_, d_ = (int(q) for q in Path(f"runs/{v['seg']}/seg_cfg.txt").read_text().split()); segnet = SegUNet(base=b_, depth=d_).cuda()
                segnet.load_state_dict(torch.load(f"runs/{v['seg']}/model.pt")); segnet.eval()
            for i in idx:
                cyc = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()
                extra = {}
                if segnet is not None:
                    with torch.no_grad():
                        extra = dict(seg_pred=torch.sigmoid(segnet(std_frames(cyc[:, None]))), m0=torch.from_numpy(va["ed"][i].astype(np.float32))[None, None].cuda())
                with torch.no_grad():
                    D = chain_fields(predict_fields(model, cyc))
                D = refine(cyc, D, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), **{**BASE, **v["kw"]}, **extra)
                e = torch.from_numpy(va["ed"][i].astype(np.float32))[None, None].cuda()
                out.append(float(warp(e, D[-1:]).sum() / e.sum()))
        np.save(f"data/cache/variants/{name}.npy", np.array(out)); print(name, "done", len(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
