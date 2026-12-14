"""Per-video refinement (src/models/refine.refine) plus a label-free REGION term against the end-point under-contraction of the tracked cavity (tracked fractional area change is 40-50% below the human-mask value). Only the ED outline m0 is used, as everywhere in the pipeline; no ES information.
region_probs() builds the per-frame blood-pool probability from an intensity model fitted on the ED frame (cavity = eroded ED outline, wall = the wall-proxy band around it)."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from src.losses.registration import incompressibility, jacobian_det, ncc, smoothness
from src.models.refine import gaussian_blur, prep_frames
from src.models.warp import compose, warp


def region_probs(cyc, m0, band, sigma=2.0, roi_px=14):
    """cyc (T,H,W) tensor, m0 (H,W) bool ED cavity, band (H,W) wall-proxy band -> (prob (T,1,H,W) blood-pool posterior per frame, roi (1,1,H,W) pixels near the outline)."""
    f = gaussian_blur(cyc[:, None], sigma); cav = torch.from_numpy(ndi.binary_erosion(m0, iterations=3)).to(cyc.device); wall = torch.from_numpy(band > 0).to(cyc.device); f0 = f[0, 0]
    mu_c, sd_c = f0[cav].mean(), f0[cav].std() + 1e-3; mu_w, sd_w = f0[wall].mean(), f0[wall].std() + 1e-3
    lc = -0.5 * ((f - mu_c) / sd_c) ** 2 - torch.log(sd_c); lw = -0.5 * ((f - mu_w) / sd_w) ** 2 - torch.log(sd_w); prob = torch.sigmoid(lc - lw)
    roi = torch.from_numpy(ndi.binary_dilation(m0, iterations=roi_px)).to(cyc.device).float()[None, None]; return prob, roi


def refine_region(cyc, D_init, steps=100, lr=0.1, lam=0.5, win=9, ctrl=4, inc_mask=None, lam_inc=0.0, sigmas=(4.0, 2.0, 0.0), lam_fold=0.0, fold_floor=0.3, g_fn=None, lam_g=0.0, prep=None, lam_t2=0.0, seg_pred=None, m0=None, lam_seg=0.0, lam_region=0.0, region_roi=None, region_prob=None):
    """Per-video instance optimisation (label-free). cyc (T,H,W) frames, D_init (T,2,H,W) from chain_fields.
    Optimises a residual on a coarse control grid (H/ctrl x W/ctrl, bilinearly upsampled) added to D_init so that
    warp(x_0, D_t) matches x_t (local NCC) with smoothness (and optional incompressibility inside inc_mask).
    Returns refined fields (T,2,H,W)."""
    T, H, W = cyc.shape
    if lam_g > 0:  # Noether term: g of the warped ED frame should equal g of the ED frame (conservation along the tracked motion)
        with torch.no_grad():
            g_ref = g_fn(cyc[0:1, None])
        x0_sharp = cyc[0:1, None].expand(T - 1, -1, -1, -1)
    cyc_s = cyc if prep is None else prep_frames(cyc, prep)  # frames for the similarity term
    m0e = m0.expand(T - 1, -1, -1, -1) if lam_region > 0 else None
    delta = torch.zeros(T - 1, 2, H // ctrl, W // ctrl, device=cyc.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    for sg in sigmas:  # coarse to fine: blurred frames widen the basin of attraction; window grows with the blur
        x0 = gaussian_blur(cyc_s[0:1, None], sg).expand(T - 1, -1, -1, -1); xt = gaussian_blur(cyc_s[1:, None], sg)
        w = win + 2 * int(round(sg * 2))
        for _ in range(steps):
            D = D_init[1:] + F.interpolate(delta, size=(H, W), mode="bilinear", align_corners=True)
            loss = ncc(warp(x0, D), xt, win=w) + lam * smoothness(D)
            if lam_seg > 0:  # segmentation guidance: the warped ED outline should match the network's cavity prediction in every frame
                loss = loss + lam_seg * ((warp(m0.expand(T - 1, -1, -1, -1), D) - seg_pred[1:]) ** 2).mean()
            if lam_region > 0:  # label-free region term: the warped ED cavity should cover the pixels that look like blood pool in frame t (per-video intensity model from the ED frame)
                loss = loss + lam_region * (region_roi * (warp(m0e, D) - region_prob[1:]) ** 2).sum() / (region_roi.sum() * (T - 1))
            if lam_t2 > 0:  # temporal smoothness of the whole ED-anchored trajectory (second difference over frames, D_0 = 0)
                Dt = torch.cat([torch.zeros_like(D[0:1]), D]); loss = loss + lam_t2 * (Dt[2:] - 2 * Dt[1:-1] + Dt[:-2]).pow(2).mean()
            if lam_g > 0:
                loss = loss + lam_g * ((g_fn(warp(x0_sharp, D)) - g_ref) ** 2).mean()
            if lam_fold > 0:  # keep the map invertible: penalise Jacobian determinants below fold_floor everywhere
                loss = loss + lam_fold * torch.relu(fold_floor - jacobian_det(D)).pow(2).mean()
            if lam_inc > 0 and inc_mask is not None:
                loss = loss + lam_inc * incompressibility(D, inc_mask.expand(T - 1, -1, -1, -1))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        D = D_init[1:] + F.interpolate(delta, size=(H, W), mode="bilinear", align_corners=True)
    return torch.cat([torch.zeros_like(D[0:1]), D]).detach()
