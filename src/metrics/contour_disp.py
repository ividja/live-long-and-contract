"""Displacement-field measures along the endocardial contour (no strain derivatives, no mask warping).
canonical_contour: the ED cavity outline as a smoothing cubic B-spline (scipy splprep), base chord removed, ordered from the LEFT basal end through the apex to the RIGHT basal end, resampled at n points with arc-length fraction s in [0, 1] (apex at s ~ 0.5) and outward normals.
forward_disp: forward displacement of the ED contour points at frame t from the ED-anchored backward field D_t (x_t(p) = x_ED(p + D_t(p)): the material point at ED position q is seen at p with p + D_t(p) = q), by fixed-point iteration.
profile: radial shortening (inward displacement / distance to the centroid) and normal inward displacement per contour point, and the area change from the boundary flux (divergence theorem): FAC = - (closed-contour integral of u.n ds) / A_ED, base chord included with zero displacement-difference ignored (open arc flux only, reported separately)."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import splev, splprep


def canonical_contour(mask, n=120, smooth=0.5, base_frac=0.88):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=len)[:, 0, :].astype(float); ys, xs = np.nonzero(mask); ymin, ymax = ys.min(), ys.max()
    keep = c[:, 1] < ymin + base_frac * (ymax - ymin); idx = np.nonzero(keep)[0]
    if len(idx) < 20:
        return None
    gaps = np.diff(np.concatenate([idx, [idx[0] + len(c)]])); start = int(np.argmax(gaps)) + 1  # the largest cyclic gap is the removed base chord; the arc starts right after it
    order = np.roll(idx, -(start % len(idx))); arc = c[order]
    if arc[0, 0] > arc[-1, 0]:
        arc = arc[::-1]
    arc = arc[np.concatenate([[True], np.any(np.diff(arc, axis=0) != 0, axis=1)])]; tck, _ = splprep([arc[:, 0], arc[:, 1]], s=smooth * len(arc), k=3); u = np.linspace(0, 1, n); x, y = splev(u, tck); dx, dy = splev(u, tck, der=1); pts = np.stack([x, y], 1); tan = np.stack([dx, dy], 1); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([tan[:, 1], -tan[:, 0]], 1); cen = np.array([xs.mean(), ys.mean()])
    if ((pts - cen) * nrm).sum(1).mean() < 0:
        nrm = -nrm
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); return dict(pts=pts, nrm=nrm, s=cum / cum[-1], ds=np.concatenate([seg, seg[-1:]]), cen=cen, area=float(mask.sum()))


def forward_disp(D, pts, iters=4):
    """D (2,H,W) numpy (dx, dy) backward field at one frame; pts (n,2) (x, y) ED positions -> (n,2) forward displacement."""
    p = pts.copy()
    for _ in range(iters):
        d = np.stack([ndi.map_coordinates(D[c], [p[:, 1], p[:, 0]], order=1, mode="nearest") for c in (0, 1)], 1); p = pts - d
    return p - pts


def profile(mask, D):
    ct = canonical_contour(mask)
    if ct is None:
        return None
    u = forward_disp(D, ct["pts"]); inw = ct["cen"][None] - ct["pts"]; r = np.linalg.norm(inw, axis=1) + 1e-6; inw = inw / r[:, None]
    return dict(s=ct["s"], radial=(u * inw).sum(1) / r, normal_in=-(u * ct["nrm"]).sum(1), flux_fac=float(-((u * ct["nrm"]).sum(1) * ct["ds"]).sum() / ct["area"]))
