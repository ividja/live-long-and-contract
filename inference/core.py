"""Inference for one heart: the training-free optical-flow deficit score, the Penrose-Noether circuit wedge scores and the deviation score.
All functions take a window of 25 frames from end-diastole (ED, frame 0) to end-systole (ES, last frame), 112 x 112 pixels, z-scored over the window,
and the ED outline of the left-ventricular cavity as a boolean mask. `preprocess.py` builds such a window from a video.
The computations follow the paper code (scripts/rev_optflow.py, scripts/seed_run.py, scripts/hmcqu_seeds.py, scripts/acdc_flag_seeds.py)."""
import cv2
import numpy as np
import torch

from src.losses.conservation import decorrelation, sensitivity_losses, variance_target
from src.metrics.segfeatures import ring_segments
from src.metrics.strain import segment_masks
from src.models.conservation import ConsHead
from src.models.local_noether import LocalHeads, sector_footprints
from src.models.refine import chain_fields
from src.models.unet import RegUNet, SegUNet
from src.models.warp import warp

N_WEDGES = 6


# ---------------------------------------------------------------- optical flow (no training)
def u8(win):
    lo, hi = np.percentile(win, [1, 99]); return (255 * np.clip((win - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


def flow_area_ratio(win, ed_mask, window_size=15):
    """Farneback optical flow carries the ED outline through the window; returns A_ES / A_ED (1 = no contraction)."""
    w = u8(np.asarray(win, np.float32)); H, W = ed_mask.shape; gy, gx = np.mgrid[0:H, 0:W].astype(np.float32); cur = ed_mask.astype(np.float32)
    for t in range(1, len(w)):
        fb = cv2.calcOpticalFlowFarneback(w[t], w[t - 1], None, 0.5, 3, window_size, 3, 5, 1.2, 0)  # flow from frame t back to t-1
        cur = cv2.remap(cur, gx + fb[..., 0], gy + fb[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(cur.sum() / ed_mask.sum())


def deficit_score(win, ed_mask):
    """Paper Eq. 1: s = -(1 - A_ES / A_ED); higher = less contraction = more suspect."""
    return -(1.0 - flow_area_ratio(win, ed_mask))


# ---------------------------------------------------------------- learned parts (trained on normal hearts)
class SharedCircuit(LocalHeads):
    """One Penrose-Noether circuit shared by all wedges."""

    def __init__(self, k=4):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = N_WEDGES; self.heads = torch.nn.ModuleList([ConsHead(k=k)])


def predict_fields(tracker, x):
    """x (T,H,W) -> step fields (T-1,2,H,W); field t maps frame t+1 back to frame t."""
    x = x[:, None]
    return tracker(torch.cat([x[1:], x[:-1]], 1))


def wedges(ed_mask, view):
    """ED cavity split into 6 wedges: apical four-chamber = 3 slabs along the long axis x 2 walls; short axis = 6 angular sectors."""
    w = ed_mask.astype(np.float32)
    return segment_masks(ed_mask, w, 3)[0] if view == "a4c" else ring_segments(ed_mask, w, N_WEDGES)[0]


def ring(ed_mask, k):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)); m = ed_mask.astype(np.uint8)
    return (cv2.dilate(m, ker).astype(bool) & ~ed_mask.astype(bool)).astype(np.float32)


@torch.no_grad()
def track(tracker, win, device="cpu"):
    """ED-anchored displacement fields D (T,2,H,W): warp(frame 0, D_t) ~ frame t."""
    x = torch.from_numpy(np.asarray(win, np.float32)).to(device); return x, chain_fields(predict_fields(tracker, x))


@torch.no_grad()
def circuit_inputs(x, D, ed_mask, view):
    sg = torch.from_numpy(wedges(ed_mask, view)).to(x.device); return x[None] * sector_footprints(sg, D)  # (6,T,H,W)


@torch.no_grad()
def circuit_breaks(circuit, X):
    """Break b_wt = ||q_wt - q_w0|| for each wedge w and frame t >= 1 (paper Eq. 4); returns (6, T-1)."""
    q = circuit(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()


@torch.no_grad()
def deviation_features(x, D, ed_mask, ring_width=7):
    """v = (a, delta): tracked area change a = 1 - A_ES/A_ED and the mean |div D| at ES in the ring of width k outside the ED outline."""
    e = torch.from_numpy(ed_mask.astype(np.float32))[None, None].to(x.device); T = len(D)
    A = warp(e.expand(T, -1, -1, -1), D)[:, 0]; t = int(torch.argmin(A.flatten(1).sum(1))); d = D[t]
    dx = torch.gradient(d[0], dim=(0, 1)); dy = torch.gradient(d[1], dim=(0, 1)); div = dx[1] + dy[0]
    rw = warp(torch.from_numpy(ring(ed_mask, ring_width)).to(x.device)[None, None], D[t:t + 1])[0, 0] > .5
    a = 1.0 - float(warp(e, D[-1:]).sum() / e.sum()); delta = float(div[rw].abs().mean()) if rw.sum() >= 10 else float("nan")
    return np.array([a, delta])


def train_circuit(X_normal, seed=0, steps=1500, device="cpu", margin=0.25):
    """Train one shared circuit on normal windows X_normal (n,6,T,H,W): conservation + variance + decorrelation + sensitivity/invariance losses (paper Eq. 3)."""
    torch.manual_seed(seed); h = SharedCircuit().to(device); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        X = X_normal[torch.randint(0, len(X_normal), (8,), generator=g)].to(device).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * N_WEDGES, q.shape[2], -1)
        cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s = int(torch.randint(0, N_WEDGES, (1,)).item()); fr = X[:, s].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=device)
        hinge, inv = sensitivity_losses(h.head_for(s), fr[sel], warp, torch.ones(q.shape[-1], device=device), margin)
        loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


# ---------------------------------------------------------------- released bundle
class Bundle:
    """Released models of one source dataset: tracker, U-Net trained on normal ED outlines, shared circuit, and statistics of the normal training hearts."""

    def __init__(self, path, device="cpu"):
        z = torch.load(path, map_location=device, weights_only=True); self.meta = z["meta"]; self.view = self.meta["view"]; self.device = device
        self.tracker = RegUNet(base=self.meta["tracker_base"], depth=self.meta["tracker_depth"]).to(device); self.tracker.load_state_dict(z["tracker"]); self.tracker.eval()
        self.unet = SegUNet(in_ch=1, base=self.meta["unet_base"], depth=self.meta["unet_depth"]).to(device); self.unet.load_state_dict(z["unet"]); self.unet.eval()
        self.circuit = SharedCircuit().to(device); self.circuit.load_state_dict(z["circuit"]); self.circuit.eval()
        self.stats = {k: v.cpu().numpy() for k, v in z["stats"].items()}

    @torch.no_grad()
    def outline(self, frame):
        """ED outline from the U-Net (largest connected component)."""
        p = torch.sigmoid(self.unet(torch.from_numpy(np.asarray(frame, np.float32))[None, None].to(self.device)))[0, 0].cpu().numpy() > 0.5
        n, lab, st, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8))
        return lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else p

    @torch.no_grad()
    def unet_area_curve(self, frames):
        x = torch.from_numpy(np.asarray(frames, np.float32))[:, None].to(self.device); return (torch.sigmoid(self.unet(x))[:, 0] > 0.5).sum((1, 2)).cpu().numpy().astype(float)

    def score(self, win, ed_mask=None):
        """All scores for one window. Returns a dict; z-scores are relative to the normal training hearts of the source dataset (high = suspect)."""
        S = self.stats; ed_mask = self.outline(win[0]) if ed_mask is None else ed_mask.astype(bool)
        if ed_mask.sum() < 50:
            raise ValueError("ED outline too small (< 50 pixels)")
        flow_a = 1.0 - flow_area_ratio(win, ed_mask)  # area change under optical flow
        x, D = track(self.tracker, win, self.device); b = circuit_breaks(self.circuit, circuit_inputs(x, D, ed_mask, self.view))
        wedge_z = -((b.max(1) - S["peak_mu"]) / S["peak_sd"])  # regional score: peak break below normal = suspect
        v = deviation_features(x, D, ed_mask); zv = (v - S["dev_mu"]) / S["dev_sd"]; dev = float(np.sqrt(zv @ np.linalg.inv(S["dev_cov"]) @ zv))
        return dict(deviation_features=v, ed_mask=ed_mask, wedges=wedges(ed_mask, self.view), area_change_flow=flow_a, deficit=-flow_a,
                    deficit_percentile_in_normals=float((S["flow_area_change"] < flow_a).mean() * 100), wedge_z=wedge_z,
                    wedge_z_relative=wedge_z - wedge_z.mean(), deviation=dev, deviation_threshold_95=float(S["dev_q95"][0]))

    def score_patient(self, wins, ed_masks):
        """Cine MRI: deviation score of a patient from several short-axis slices (features averaged over slices, as in the paper)."""
        S = self.stats; V = []
        for w, m in zip(wins, ed_masks):
            x, D = track(self.tracker, w, self.device); V.append(deviation_features(x, D, m.astype(bool)))
        v = np.nanmean(np.stack(V), 0); zv = (v - S["dev_mu"]) / S["dev_sd"]
        return dict(deviation=float(np.sqrt(zv @ np.linalg.inv(S["dev_cov"]) @ zv)), deviation_threshold_95=float(S["dev_q95"][0]), n_slices=len(V))
