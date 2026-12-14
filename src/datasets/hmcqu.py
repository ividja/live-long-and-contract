"""HMC-QU loader (Degerli et al.; Hamad Medical Corporation / Tampere / Qatar University; research use only). Layout (HMC-QU Dataset-Kaggle v1.0): HMC-QU/A4C/*.avi, A4C.xlsx (per recording: 6 wall-segment labels MI / non-MI, reference frame, end-of-cycle frame),
'LV Ground-truth Segmentation Masks'/Mask_{name}.mat (109 A4C recordings; 'predicted' (T,224,224), the LV WALL (myocardium) of every frame of the marked cycle, on the video stretched to 224 x 224).
Segment labels in file order: SEG3, SEG9, SEG14 (septal wall: basal -> apical) and SEG16, SEG12, SEG6 (lateral wall: apical -> basal) of the AHA 17-segment model, i.e. the contour of the LV in A4C.
Frames: stretched to 224 x 224 (the masks' frame), resized to 112 x 112. The ED cavity outline is derived from the wall mask (wall_to_cavity) where it exists."""
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
from scipy import ndimage as ndi

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}; SEG_COLS = ["SEG3", "SEG9", "SEG14", "SEG16", "SEG12", "SEG6"]


def read_xlsx_rows(path):
    z = zipfile.ZipFile(path); ss = ["".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]; rows = []
    for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter("{%s}row" % NS["m"]):
        row = {}
        for c in r.findall("m:c", NS):
            v = c.find("m:v", NS); val = None if v is None else v.text
            if c.get("t") == "s" and val is not None:
                val = ss[int(val)]
            row[re.match(r"[A-Z]+", c.get("r")).group()] = val
        rows.append(row)
    return rows


def a4c_table(root):
    """-> list of dict(name, labels (6 bool, True = MI), ref (0-based), end (0-based inclusive), has_mask)"""
    out = []
    for r in read_xlsx_rows(Path(root) / "A4C.xlsx")[2:]:
        if not r.get("A") or r.get("B") not in ("MI", "non-MI"):
            continue
        out.append(dict(name=r["A"], labels=np.array([r[c] == "MI" for c in "BCDEFG"]), ref=int(r["H"]) - 1, end=int(r["I"]) - 1, has_mask=r.get("J") == "ü"))
    return out


def read_video(path):
    cap = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return np.stack(fr)


def wall_to_cavity(wall):
    """LV wall mask (H,W) bool (a U-shaped band, apex up) -> LV cavity: close the base opening with a straight line between the lowest points of the two legs, fill, remove the wall."""
    w = wall.astype(bool); ys, xs = np.nonzero(w); mid = np.median(xs); l = xs < mid; r = ~l
    pl = (xs[l][ys[l].argmax()], ys[l].max()); pr = (xs[r][ys[r].argmax()], ys[r].max()); line = np.zeros(w.shape, np.uint8); cv2.line(line, pl, pr, 1, 3)
    filled = ndi.binary_fill_holes(w | line.astype(bool)); cav = filled & ~w & ~line.astype(bool); lab, n = ndi.label(cav)
    if n > 1:
        sizes = ndi.sum(cav, lab, range(1, n + 1)); cav = lab == (1 + int(np.argmax(sizes)))
    return cav


def load_mask(root, name):
    f = Path(root) / "LV Ground-truth Segmentation Masks" / f"Mask_{name}.mat"
    return (sio.loadmat(str(f))["predicted"] > 0.5) if f.exists() else None


def a2c_table(root):
    """A2C recordings: list of dict(name, path, labels (6 bool, True = MI), ref, end). Label order SEG4, SEG10, SEG15 (inferior wall, basal -> apical), SEG13, SEG7, SEG1 (anterior wall, apical -> basal) = the contour order, as in A4C. Names ending in '*' (30 recordings) are the files of HMC-QU-TAU/2CH_Extension."""
    root = Path(root); out = []
    for r in read_xlsx_rows(root / "A2C.xlsx")[2:]:
        if not r.get("A") or r.get("B") not in ("MI", "non-MI"):
            continue
        nm = r["A"].rstrip("*"); cands = [root / "HMC-QU" / "A2C" / f"{nm}.avi", root / "HMC-QU-TAU" / "2CH_Extension" / f"{nm}.avi"]; p = next((c for c in cands if c.exists()), None)
        if p is not None:
            out.append(dict(name=r["A"], path=str(p), labels=np.array([r[c] == "MI" for c in "BCDEFG"]), ref=int(r["H"]) - 1, end=int(r["I"]) - 1))
    return out


def read_video_ffmpeg(path):
    """Gray frames (T,h,w) uint8 decoded with the system ffmpeg at the video's own size (cv2 crashes on some A2C files; some A2C videos are not 636 x 422)."""
    import subprocess
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)], capture_output=True, check=True, text=True).stdout.strip(); w, h = (int(x) for x in pr.split("x"))
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, h, w)
