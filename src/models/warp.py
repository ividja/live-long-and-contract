import torch
import torch.nn.functional as F


def identity_grid(h, w, device=None):
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([xs, ys], 0).float()  # (2,H,W), channel 0 = x, 1 = y


def warp(img, disp, mode="bilinear"):
    """Backward warp: out(p) = img(p + disp(p)). img (B,C,H,W), disp (B,2,H,W) in pixels, (dx, dy)."""
    b, _, h, w = img.shape
    pos = identity_grid(h, w, img.device)[None] + disp
    gx = 2 * pos[:, 0] / max(w - 1, 1) - 1
    gy = 2 * pos[:, 1] / max(h - 1, 1) - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode=mode, padding_mode="border", align_corners=True)


def compose(d_ab, d_bc):
    """Displacement of the composition for backward warps. If x_a(p)=x_b(p+d_ab(p)) and x_b(q)=x_c(q+d_bc(q)),
    then x_a(p)=x_c(p+d_ab(p)+d_bc(p+d_ab(p))). Returns that total displacement."""
    return d_ab + warp(d_bc, d_ab)
