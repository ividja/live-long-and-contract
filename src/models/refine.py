import torch
import torch.nn.functional as F

from src.losses.registration import incompressibility, jacobian_det, ncc, smoothness
from src.models.warp import compose, warp


def chain_fields(d):
    """Step fields d (T-1,2,H,W) -> composed ED-anchored fields (T,2,H,W) with zeros at t=0 (warp(x_0, D_t) ~ x_t)."""
    Ds = [torch.zeros_like(d[0:1]), d[0:1]]
    for t in range(1, len(d)):
        Ds.append(compose(d[t:t + 1], Ds[-1]))
    return torch.cat(Ds)


def gaussian_blur(x, sigma):
    """x (N,1,H,W) -> separable Gaussian blur (identity for sigma 0)."""
    if sigma <= 0:
        return x
    r = int(3 * sigma); k = torch.exp(-(torch.arange(-r, r + 1, device=x.device).float() ** 2) / (2 * sigma ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def prep_frames(cyc, mode):
    """Frames used for the similarity term only (warping/g use the original). mode: lcn = local contrast normalisation (window 15),
    grad = gradient magnitude of the sigma-2 smoothed frame."""
    x = cyc[:, None]
    if mode == "lcn":
        k = 15; m = F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False); v = F.avg_pool2d(x * x, k, 1, k // 2, count_include_pad=False) - m ** 2
        return ((x - m) / (v.clamp_min(1e-6).sqrt() + 0.1))[:, 0]
    if mode == "grad":
        xs = gaussian_blur(x, 2.0); gx = xs[..., :, 1:] - xs[..., :, :-1]; gy = xs[..., 1:, :] - xs[..., :-1, :]
        g = torch.sqrt(F.pad(gx, (0, 1)) ** 2 + F.pad(gy, (0, 0, 0, 1)) ** 2 + 1e-8)
        return ((g - g.mean((2, 3), keepdim=True)) / (g.std((2, 3), keepdim=True) + 1e-6))[:, 0]
    raise ValueError(mode)


def refine(cyc, D_init, steps=100, lr=0.1, lam=0.5, win=9, ctrl=4, inc_mask=None, lam_inc=0.0, sigmas=(4.0, 2.0, 0.0), lam_fold=0.0, fold_floor=0.3, g_fn=None, lam_g=0.0, prep=None, lam_t2=0.0, seg_pred=None, m0=None, lam_seg=0.0):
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
