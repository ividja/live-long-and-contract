"""Turn a video (or a stack of frames) into the 25-frame ED->ES window the models expect: grey frames, padded to square, resized to 112 x 112,
resampled in time from ED to ES and z-scored over the window."""
import cv2
import numpy as np

from src.datasets.common import resample_time, zscore


def read_video(path):
    """(T,H,W) float32 grey frames from a video file (.avi, .mp4, ...) or a .npy array."""
    if str(path).endswith(".npy"):
        v = np.load(path).astype(np.float32); return v if v.ndim == 3 else v.mean(-1)
    cap = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not fr:
        raise ValueError(f"no frames read from {path}")
    return np.stack(fr).astype(np.float32)


def square112(frames):
    a = np.asarray(frames, np.float32); h, w = a.shape[-2:]; s = max(h, w); ph, pw = (s - h) // 2, (s - w) // 2
    a = np.pad(a, [(0, 0), (ph, s - h - ph), (pw, s - w - pw)]); return np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in a])


def window(frames112, ed, es, n_frames=25):
    """ED->ES window resampled to n_frames and z-scored."""
    if es <= ed:
        raise ValueError("ES frame must come after the ED frame")
    return zscore(resample_time(frames112[ed:es + 1], n_frames)).astype(np.float32)


def find_ed_es(frames112, area_fn):
    """ES = frame of the smallest predicted cavity, ED = frame of the largest cavity before it (U-Net area curve, smoothed over 3 frames).
    Automatic detection can fail on unusual videos; give the frames when they are known."""
    a = area_fn(zscore(frames112)); a = np.convolve(np.pad(a, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    es = int(np.argmin(a[1:])) + 1; ed = int(np.argmax(a[:es]))
    return ed, es
