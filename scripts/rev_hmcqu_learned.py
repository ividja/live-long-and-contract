"""Review: other learned read-outs for regional localisation on HMC-QU A4C (zero-shot, adult source, same 160 windows, wedges and label order as the circuit in scripts.hmcqu_seeds).
(1) U-Net segmenter trained on adult human ED outlines (the seed's model), radial shortening ED->ES along the ED contour against a template of 800 normal adult training windows, arc-length sixths in label order (read-out of scripts.hmcqu_seg_eval).
(2) Same U-Net, wedge area change (predicted cavity inside each ED wedge, ES over ED; ES = frame of minimal predicted area).
(3) Normal-only 3D autoencoder (architecture and recipe of scripts.rev_ae, trained on 1,500 random adult normal training windows to fit in memory), reconstruction error inside each ED wedge.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_hmcqu_learned SEED  -> reports/rev_baselines/hmcqu_learned_s{SEED}.npz (unet_radial, unet_wedge, ae_wedge, L; all (160, 6), high = suspect)"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402
from src.metrics.contour_disp import canonical_contour  # noqa: E402

def load_model(tag):  # as scripts.seg_ed_matrix (importing it would run that script)
    ck = torch.load(f"runs/segED_{tag}/model.pt"); net = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda(); net.load_state_dict(ck["state"]); return net.eval()


SEED = int(sys.argv[1]); DEV = "cuda"; torch.manual_seed(SEED); np.random.seed(SEED)
seg = load_model("adult_b48e40_c50" if SEED == 0 else f"adult_b48e40_c50_seed{SEED}"); P6 = part("a4c")


@torch.no_grad()
def masks(frames):
    return (torch.sigmoid(seg(torch.from_numpy(np.asarray(frames, np.float32))[:, None].to(DEV)))[:, 0] > 0.5).cpu().numpy()


def radial_profile(ed, es):  # as scripts.hmcqu_seg_eval
    ct = canonical_contour(ed)
    if ct is None or es.sum() < 5:
        return None
    c = ct["cen"]; d = ct["pts"] - c; r_ed = np.linalg.norm(d, axis=1) + 1e-6; u = d / r_ed[:, None]; rr = np.arange(0, 70, 0.5); P = c[None, None] + u[:, None] * rr[None, :, None]; xi = np.clip(np.round(P[..., 0]).astype(int), 0, 111); yi = np.clip(np.round(P[..., 1]).astype(int), 0, 111); inside = es[yi, xi]; first_out = np.where(~inside, rr[None], 1e9).min(1); r_es = np.minimum(first_out, 70); return (r_ed - np.minimum(r_es, r_ed * 1.5)) / r_ed


def tmpl(P):
    X = P[np.isfinite(P).all(1)]; X = X / X.mean(1, keepdims=True); return gaussian_filter1d(np.median(X, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(X - np.median(X, 0)), 0), 2) + 1e-6


def sixths(P, mu, sd):
    Q = P / np.nanmean(P, 1, keepdims=True); z = (mu[None] - Q) / sd[None]; idx = np.minimum((np.linspace(0, 1, P.shape[1]) * 6).astype(int), 5); return np.stack([z[:, idx == j].mean(1) for j in range(6)], 1)


def blk(i, o, s):
    return nn.Sequential(nn.Conv3d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


def up(i, o):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False), nn.Conv3d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())


class AE(nn.Module):  # as scripts.rev_ae
    def __init__(s):
        super().__init__(); s.e = nn.Sequential(blk(1, 16, 2), blk(16, 32, 2), blk(32, 64, 2), blk(64, 64, (1, 2, 2)), nn.Conv3d(64, 16, 1))
        s.d = nn.Sequential(nn.Conv3d(16, 64, 1), nn.GELU(), nn.Upsample(scale_factor=(1, 2, 2), mode="trilinear", align_corners=False), nn.Conv3d(64, 64, 3, 1, 1), nn.GELU(), up(64, 32), up(32, 16), up(16, 16), nn.Conv3d(16, 1, 3, 1, 1))

    def forward(s, x):
        return s.d(s.e(x))


# adult normal training windows: radial template (800) and autoencoder training
cyc, em, ef, _ = get("adult", "train"); sub = np.random.default_rng(0).permutation(len(em))[:800]; Pa = []
for i in sub:
    m = masks(cyc[i]); a = m.sum((1, 2)); p = radial_profile(m[0], m[int(a.argmin())]) if a[0] > 30 else None; Pa.append(p if p is not None else np.full(120, np.nan))
mu, sd = tmpl(np.array(Pa)); print("template", int(np.isfinite(np.array(Pa)).all(1).sum()), flush=True)
prep = lambda c: torch.from_numpy(np.asarray(c, np.float32)[:24])[None]
tr_idx = np.random.default_rng(SEED).permutation(len(cyc))[:1500]; X = torch.stack([prep(cyc[i]).half() for i in tr_idx]); del cyc, em; import gc; gc.collect(); ae = AE().to(DEV); opt = torch.optim.AdamW(ae.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=3000)
for it in range(3000):
    b = X[torch.randint(0, len(X), (8,))].float().to(DEV); loss = ((ae(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
ae.eval(); del X; print("autoencoder trained", float(loss), flush=True)

# HMC-QU, wedge order -> label order as scripts.hmcqu_seeds
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
prof = np.full((n, 120), np.nan); UW = np.zeros((n, 6)); AW = np.zeros((n, 6))
for i in range(n):
    m = edm[i].astype(bool); wedge = P6(m, m.astype(np.float32))[0] > 0.5  # (6,H,W) ED cavity wedges
    pm = masks(win[i]); a = pm.sum((1, 2)).astype(float); es = int(a.argmin())
    p = radial_profile(pm[0], pm[es]) if a[0] > 30 else None; prof[i] = p if p is not None else np.nan
    UW[i] = [(pm[es] & w).sum() / max((pm[0] & w).sum(), 1) for w in wedge]  # high = little contraction
    with torch.no_grad():
        x = prep(win[i])[None].to(DEV); e = ((ae(x) - x) ** 2)[0, 0].mean(0).cpu().numpy()
    AW[i] = [e[w].mean() if w.any() else np.nan for w in wedge]
al = lambda s: np.take_along_axis(s, A, 1)
R = sixths(np.nan_to_num(prof, nan=np.nanmean(prof)), mu, sd)  # already in label order (septum left, base down)
np.savez(f"reports/rev_baselines/hmcqu_learned_s{SEED}.npz", unet_radial=R, unet_wedge=al(UW), ae_wedge=al(AW), L=L); print("done", SEED, flush=True)
