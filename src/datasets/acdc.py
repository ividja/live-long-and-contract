"""ACDC cine-MRI loader (Bernard et al., IEEE TMI 2018; CREATIS). Layout: root/{training,testing}/patientNNN/{Info.cfg, patientNNN_4d.nii.gz, patientNNN_frameXX[_gt].nii.gz};
100 training + 50 testing patients, 5 groups (NOR, MINF, DCM, HCM, RV; 20 / 10 per group), ED and ES masks (1 RV cavity, 2 myocardium, 3 LV cavity) for both splits.
We use mid-ventricular short-axis slices as 2D+t videos: in-plane resampled to 1.5 mm, 112 x 112 crop centred on the ED LV cavity of that slice, the ED -> ES frames
resampled to n_frames and z-scored per video (same layout as the EchoNet-Pediatric PSAX cache). EF is computed per patient from the 3D LV masks (evaluation labels).
Mid slices = the middle half (ranks 25%-75%) of the slices that contain LV cavity at ED."""
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np

from .common import MissingDataError, resample_time, zscore

PIX_MM = 1.5


def read_cfg(p):
    return {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in Path(p).read_text().splitlines() if ":" in l)}


def patients(root, split):
    d = Path(root) / {"TRAIN": "training", "TEST": "testing"}[split]
    if not d.exists():
        raise MissingDataError(f"ACDC folder missing: {d}")
    return sorted(p.name for p in d.glob("patient*"))


def _resample(a2d, zoom_xy, interp):
    """a2d (rows=Y, cols=X) -> 1.5 mm pixels."""
    fx, fy = zoom_xy[0] / PIX_MM, zoom_xy[1] / PIX_MM
    return cv2.resize(a2d, None, fx=fx, fy=fy, interpolation=interp)


def _crop(a, cy, cx, size=112):
    out = np.zeros((size, size), a.dtype); y0, x0 = int(round(cy)) - size // 2, int(round(cx)) - size // 2
    ys, xs = max(0, y0), max(0, x0); ye, xe = min(a.shape[0], y0 + size), min(a.shape[1], x0 + size)
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def load_patient(root, split, pid, n_frames=25, size=112):
    d = Path(root) / {"TRAIN": "training", "TEST": "testing"}[split] / pid; cfg = read_cfg(d / "Info.cfg"); ed, es = int(cfg["ED"]), int(cfg["ES"])
    vid = nib.load(str(d / f"{pid}_4d.nii.gz")); V = np.asarray(vid.dataobj).astype(np.float32); zoom = vid.header.get_zooms()[:2]  # (X,Y,Z,T)
    gt = lambda f: np.asarray(nib.load(str(d / f"{pid}_frame{f:02d}_gt.nii.gz")).dataobj)
    g0, g1 = gt(ed), gt(es); vox = float(np.prod(nib.load(str(d / f"{pid}_frame{ed:02d}_gt.nii.gz")).header.get_zooms())) / 1000.0
    edv, esv = (g0 == 3).sum() * vox, (g1 == 3).sum() * vox; ef = 100.0 * (edv - esv) / max(edv, 1e-6)
    zs = [z for z in range(g0.shape[2]) if (g0[:, :, z] == 3).any()]; L = len(zs) - 1
    pick = zs[int(round(0.25 * L)): int(round(0.75 * L)) + 1] or zs
    lo, hi = sorted((ed - 1, es - 1)); out = []
    for z in pick:
        m = lambda g, lab: _resample((g[:, :, z] == lab).T.astype(np.uint8), zoom, cv2.INTER_NEAREST).astype(bool)
        ed_c = m(g0, 3); ys, xs = np.nonzero(ed_c)
        if len(xs) < 20:
            continue
        cy, cx = ys.mean(), xs.mean()
        frames = np.stack([_crop(_resample(V[:, :, z, t].T, zoom, cv2.INTER_LINEAR), cy, cx, size) for t in range(lo, hi + 1)])
        cyc = zscore(resample_time(frames, n_frames)).astype(np.float32)
        c = lambda a: _crop(a.astype(np.uint8), cy, cx, size).astype(bool)
        out.append(dict(cycle=cyc, ed=c(ed_c), es=c(m(g1, 3)), edm=c(m(g0, 2)), esm=c(m(g1, 2)), zrel=(z - zs[0]) / max(L, 1)))
    return dict(slices=out, ef=ef, edv=edv, esv=esv, group=cfg["Group"], nframes=int(cfg["NbFrame"]))


def build_cache(root, split, out, n_frames=25):
    out = Path(out)
    if out.exists():
        return out
    keys = ("cycle", "ed", "es", "edm", "esm"); A = {k: [] for k in keys}; meta = {k: [] for k in ("ef", "group", "patient", "zrel", "edv")}
    for pid in patients(root, split):
        r = load_patient(root, split, pid, n_frames)
        for s in r["slices"]:
            for k in keys:
                A[k].append(s[k])
            meta["ef"].append(r["ef"]); meta["group"].append(r["group"]); meta["patient"].append(pid); meta["zrel"].append(s["zrel"]); meta["edv"].append(r["edv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cycle=np.stack(A["cycle"]).astype(np.float16), ed=np.stack(A["ed"]), es=np.stack(A["es"]), edm=np.stack(A["edm"]), esm=np.stack(A["esm"]),
                        **{k: np.array(v) for k, v in meta.items()})
    return out


CANVAS = 256


def _canvas(a, fill=0):
    """(H, W) -> (CANVAS, CANVAS), centred pad / crop."""
    H, W = a.shape; out = np.full((CANVAS, CANVAS), fill, a.dtype); y0, x0 = (CANVAS - H) // 2, (CANVAS - W) // 2
    sy, sx = max(0, -y0), max(0, -x0); dy, dx = max(0, y0), max(0, x0); h, w = min(H - sy, CANVAS - dy), min(W - sx, CANVAS - dx); out[dy:dy + h, dx:dx + w] = a[sy:sy + h, sx:sx + w]; return out


def canvas_images(root, split, pid, frames):
    """4-D cine -> float32 (Z, len(frames), CANVAS, CANVAS) at 1.5 mm (0-based frame indices)."""
    d = Path(root) / {"TRAIN": "training", "TEST": "testing"}[split] / pid; vid = nib.load(str(d / f"{pid}_4d.nii.gz")); V = np.asarray(vid.dataobj); zoom = vid.header.get_zooms()[:2]
    return np.stack([np.stack([_canvas(_resample(V[:, :, z, t].T.astype(np.float32), zoom, cv2.INTER_LINEAR)) for t in frames]) for z in range(V.shape[2])])


def canvas_gt(root, split, pid, frame1):
    """Ground truth of a 1-based frame -> bool (Z, 2, CANVAS, CANVAS): channels cavity (label 3) and myocardium (label 2)."""
    d = Path(root) / {"TRAIN": "training", "TEST": "testing"}[split] / pid; img = nib.load(str(d / f"{pid}_4d.nii.gz")); zoom = img.header.get_zooms()[:2]; g = np.asarray(nib.load(str(d / f"{pid}_frame{frame1:02d}_gt.nii.gz")).dataobj)
    f = lambda z, lab: _canvas(_resample((g[:, :, z] == lab).T.astype(np.uint8), zoom, cv2.INTER_NEAREST).astype(bool))
    return np.stack([np.stack([f(z, 3), f(z, 2)]) for z in range(g.shape[2])])
