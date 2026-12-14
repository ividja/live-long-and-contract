"""Mask-based regional shortening from the ED-trained segmenter (no tracker, no displacement field, no given outline). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.mask_profile [MODEL=adult_b48e40_c50]
For every cycle (adult normal TRAIN windows for the template; HMC-QU A4C and A2C cycles ED -> ED): the segmenter predicts the cavity in every frame; ED = frame 0, ES = the frame of minimal predicted area; the ED contour is the canonical B-spline contour (120 arc-length points, left base -> apex -> right base, src/metrics/contour_disp.py);
for each contour point the shortening along the ray from the ED centroid is 1 - r_ES / r_ED (r_ES = the farthest inside point of the ES mask on that ray, up to 1.3 r_ED). Output data/cache/maskprof_{adult_train|hmcqu_a4c|hmcqu_a2c}.npz (prof (n,120), fac (n,), es (n,), ed_area (n,), ok)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from src.metrics.contour_disp import canonical_contour  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "adult_b48e40_c50"; ck = torch.load(f"runs/segED_{tag}/model.pt"); net = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); net.load_state_dict(ck["state"]); net.eval()


@torch.no_grad()
def seg_cycle(frames):
    return (torch.sigmoid(net(torch.from_numpy(np.asarray(frames, np.float32))[:, None].cuda()))[:, 0] > 0.5).cpu().numpy()


def ray_len(mask, c, u, rmax):
    ts = np.arange(0, rmax, 0.5); xs = np.clip(np.round(c[0] + ts * u[0]).astype(int), 0, mask.shape[1] - 1); ys = np.clip(np.round(c[1] + ts * u[1]).astype(int), 0, mask.shape[0] - 1); ins = mask[ys, xs]
    return float(ts[np.nonzero(ins)[0].max()]) if ins.any() else 0.0


def profile_of(masks):
    a = masks.sum((1, 2)).astype(float); es = int(np.argmin(a)); m0, m1 = masks[0], masks[es]
    if m0.sum() < 50:
        return None
    ct = canonical_contour(m0)
    if ct is None:
        return None
    c = ct["cen"]; v = ct["pts"] - c; r0 = np.linalg.norm(v, axis=1) + 1e-6; u = v / r0[:, None]; r1 = np.array([ray_len(m1, c, u[k], 1.3 * r0[k]) for k in range(len(r0))]); return np.clip(1 - r1 / r0, -0.3, 1.0), 1 - a[es] / a[0], es, a[0]


def run(name, cycles):
    P, FAC, ES, A0, OK = [], [], [], [], []
    for cyc in cycles:
        r = profile_of(seg_cycle(cyc))
        if r is None:
            P.append(np.full(120, np.nan)); FAC.append(np.nan); ES.append(-1); A0.append(np.nan); OK.append(False)
        else:
            P.append(r[0]); FAC.append(r[1]); ES.append(r[2]); A0.append(r[3]); OK.append(True)
    np.savez(f"data/cache/maskprof_{name}.npz", prof=np.stack(P), fac=np.array(FAC), es=np.array(ES), ed_area=np.array(A0), ok=np.array(OK)); print("saved", name, int(np.sum(OK)), flush=True)


cyc, em, ef, _ = get("adult", "train"); assert (ef >= 50).all(); sub = np.random.default_rng(0).permutation(len(em))[:800]; run("adult_train", [cyc[i] for i in sub])
run("hmcqu_a4c", list(np.load("data/cache/hmcqu_a4c.npz", allow_pickle=True)["frames"])); run("hmcqu_a2c", list(np.load("data/cache/hmcqu_a2c.npz", allow_pickle=True)["frames"]))
