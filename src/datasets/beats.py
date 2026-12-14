import cv2
import numpy as np
from scipy.signal import find_peaks


def ed_similarity(video, f0, ed_mask, roi_k=10):
    """Similarity of every frame to the labelled ED frame f0 inside the ED-dilated region (correlation of lightly blurred pixels).
    Peaks where the heart returns to its ED shape, minima near end-systole. video (T,H,W) float."""
    roi = cv2.dilate(ed_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * roi_k + 1, 2 * roi_k + 1))).astype(bool)
    f = np.stack([cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)[roi] for x in video]); ref = f[f0] - f[f0].mean()
    f = f - f.mean(1, keepdims=True)
    return (f @ ref) / (np.linalg.norm(f, axis=1) * np.linalg.norm(ref) + 1e-8)


def detect_beats(video, f0, ed_mask, min_dist=15, prominence=0.03, min_len=5):
    """Label-free beat windows (ed_frame, es_frame) from the ED-similarity curve. The labelled ED frame f0 is always a beat start."""
    s = ed_similarity(video, f0, ed_mask); sm = np.convolve(s, np.ones(5) / 5, mode="same")
    pk, _ = find_peaks(sm, distance=min_dist, prominence=prominence); pk = [p for p in pk if abs(p - f0) >= min_dist]; pk = sorted(set(pk) | {int(f0)})
    out = []
    for a, b in zip(pk[:-1], pk[1:]):
        es = a + int(np.argmin(sm[a:b + 1]))
        if es - a >= min_len:
            out.append((int(a), int(es)))
    return out, s
