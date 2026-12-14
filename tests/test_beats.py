import numpy as np

from src.datasets.beats import detect_beats


def _video(period=30, n_beats=5, h=48):
    yy, xx = np.mgrid[:h, :h]; frames = []
    for t in range(period * n_beats):
        r = 12 - 5 * (1 - np.cos(2 * np.pi * t / period)) / 2  # radius oscillates: large at t = 0, period, ...
        frames.append(np.exp(-(((xx - 24) ** 2 + (yy - 24) ** 2) / (2 * r ** 2))) + 0.02 * np.random.default_rng(t).normal(size=(h, h)))
    return np.stack(frames).astype(np.float32)


def test_detect_beats_finds_each_period():
    v = _video(); ed = ((np.mgrid[:48, :48][0] - 24) ** 2 + (np.mgrid[:48, :48][1] - 24) ** 2) < 12 ** 2
    beats, s = detect_beats(v, 0, ed)
    assert s[0] > 0.99 and len(beats) >= 4
    for a, b in beats:
        assert abs(a % 30) <= 2 or abs(a % 30 - 30) <= 2   # starts near end-diastole (radius maximum)
        assert abs((b - a) - 15) <= 3                      # end-systole about half a period later
