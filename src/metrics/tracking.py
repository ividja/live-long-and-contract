import numpy as np
import torch
from scipy import ndimage

from src.losses.registration import jacobian_det


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def _surface(m):
    return m & ~ndimage.binary_erosion(m)


def hd95(a, b, spacing=1.0):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return np.nan
    sa, sb = _surface(a), _surface(b)
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def pct_negative_jacobian(disp):
    return float((jacobian_det(disp) <= 0).float().mean() * 100)


def area_drift(areas):
    """Max relative deviation of myocardial area from its ED value over the cycle. areas: (T,)."""
    areas = np.asarray(areas, float)
    return float(np.abs(areas - areas[0]).max() / areas[0])
