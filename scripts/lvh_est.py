"""Frozen LVH wall estimators (chosen on the EchoNet-LVH TRAIN subset) shared by the figures: septum = steepest intensity drop after the bright peak, posterior wall = profile maximum."""
import numpy as np
from scipy import ndimage as ndi

TC = np.linspace(0, 3.0, 120)


def norm(p):
    p = ndi.gaussian_filter1d(p, 2, axis=-1); return (p - p.mean(-1, keepdims=True)) / (p.std(-1, keepdims=True) + 1e-6)


def e_steep(p):
    P = norm(p); g = np.gradient(P, axis=1); out = []
    for q, gg in zip(P, g):
        k = 6 + int(np.argmax(q[6:90])); out.append(TC[k + int(np.argmin(gg[k:100]))])
    return np.array(out)


def e_argmax(p, lo=.3, hi=2.5):
    P = norm(p); i0 = int(lo / 3 * 120); i1 = int(hi / 3 * 120); return TC[i0 + P[:, i0:i1].argmax(1)]
