import numpy as np

from inference.core import deficit_score, flow_area_ratio, wedges
from inference.preprocess import square112, window


def _contracting_disk(r0=30, r1=21, T=25, size=112):
    """Textured disk whose radius shrinks linearly from r0 to r1 (true area ratio (r1/r0)^2)."""
    rng = np.random.default_rng(0); tex = rng.normal(size=(size * 2, size * 2)); yy, xx = np.mgrid[:size, :size] - size / 2
    frames = []
    for t in range(T):
        r = r0 + (r1 - r0) * t / (T - 1); s = r / r0  # texture scales with the wall
        ys = np.clip((yy / s + size).astype(int), 0, 2 * size - 1); xs = np.clip((xx / s + size).astype(int), 0, 2 * size - 1)
        img = np.where(np.hypot(yy, xx) < r, 0.2 * tex[ys, xs], 1.0 + 0.3 * tex[ys, xs]); frames.append(img)
    return np.stack(frames).astype(np.float32), np.hypot(yy, xx) < r0


def test_flow_tracks_contraction():
    win, m = _contracting_disk(); ratio = flow_area_ratio(win, m)
    assert 0.35 < ratio < 0.75, ratio  # true ratio 0.49; flow under-estimates slightly
    assert deficit_score(win, m) < deficit_score(win[:1].repeat(25, 0), m)  # a still heart scores as more suspect


def test_preprocess_and_wedges():
    v = np.random.default_rng(1).normal(size=(30, 200, 150)).astype(np.float32); f = square112(v)
    assert f.shape == (30, 112, 112)
    w = window(f, 3, 20); assert w.shape == (25, 112, 112) and abs(w.mean()) < 1e-4
    m = np.zeros((112, 112), bool); m[30:90, 40:70] = True
    for view in ("a4c", "sax"):
        s = wedges(m, view); assert s.shape == (6, 112, 112) and s.sum() > 0.9 * m.sum()
