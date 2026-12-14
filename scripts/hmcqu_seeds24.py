"""HMC-QU A4C, one seed (adult-source models of that seed: tracker, ED-trained segmenter, fast shared head), zero-shot. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.hmcqu_seeds SEED
24-WEDGE variant (12 slabs x 2 walls merged to the 6 labelled segments); outputs reports/hmcqu/seeds/s{SEED}_w24.npz (heads24, heads24_peak). Based on hmcqu_seeds.py: Outputs reports/hmcqu/seeds/s{SEED}.npz: heads6 / heads12 (n,6) per-segment scores in label order (septum left, base down), seg_ratio (n,) minimum-area fractional change of the segmenter, F (n,6,25,4) tracker segment trajectories (for the logistic-regression row), L (n,6) labels.
Heads: one shared head trained on 300 normal adult windows (1500 steps, seed = SEED) with 6 wedges (A4C 3 slabs x 2 walls) and with 12 wedges (6 slabs x 2 walls, merged to the 6 labelled segments by averaging adjacent slabs)."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402
from scripts.matrix_labelfree import part  # noqa: E402

SEED = int(sys.argv[1]); DEV = "cuda"; trk_name = "b32d4_edonly_s4000" if SEED == 0 else f"b32d4_edonly_s4000_seed{SEED}"; seg_tag = "adult_b48e40_c50" if SEED == 0 else f"adult_b48e40_c50_seed{SEED}"
cfg = yaml.safe_load(open(f"runs/{trk_name}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{trk_name}/model.pt")); trk.eval(); seg = load_model(seg_tag); P6 = part("a4c")


class Shared(LocalHeads):
    def __init__(self, n):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = n; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


@torch.no_grad()
def make_X(win, m, nl):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); sg = torch.from_numpy(segment_masks(m, m.astype(np.float32), nl)[0]).to(DEV); D = chain_fields(predict_fields(trk, x)); return (x[None] * sector_footprints(sg, D)).half(), D


def train_head(Xtr, n):
    torch.manual_seed(SEED); h = Shared(n).to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(SEED)
    for _ in range(1500):
        X = Xtr[torch.randint(0, len(Xtr), (4,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * n, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, n, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


@torch.no_grad()
def brk(h, X):
    q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()


cyc, ed, ef, _ = get("adult", "train"); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; heads = {}
for nl in (12,):
    Xtr = torch.stack([make_X(cyc[i], ed[i], nl)[0].cpu() for i in idx]); h = train_head(Xtr, 2 * nl); B = np.stack([brk(h, Xtr[i].to(DEV)) for i in range(200)]); Bp = B.max(-1); heads[nl] = (h, B.mean(0), B.std(0) + 1e-6, Bp.mean(0), Bp.std(0) + 1e-6); del Xtr
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]
A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
H6 = np.zeros((n, 6)); H12 = np.zeros((n, 6)); H6P = np.zeros((n, 6)); H12P = np.zeros((n, 6)); SR = np.zeros(n); FF = np.zeros((n, 6, 25, 4), np.float32)
for i in range(n):
    m = edm[i]
    for nl, out, outp in ((12, H12, H12P),):
        X, D = make_X(win[i], m, nl); h, mu, sd, mup, sdp = heads[nl]; b_ = brk(h, X); z = -((b_ - mu) / sd).mean(1); zp = -((b_.max(1) - mup) / sdp)  # beat-mean z (global / patient readout) and z of the PEAK break (regional readout)
        if nl == 6:
            pass
        if nl == 12:
            mrg = lambda v: np.concatenate([np.array_split(v[:12], 3)[k].mean(keepdims=True) for k in range(3)] + [np.array_split(v[12:], 3)[k].mean(keepdims=True) for k in range(3)])
            z, zp = mrg(z), mrg(zp)
        out[i] = z; outp[i] = zp
        if False:
            band = band_masks(m[None], 7)[0]; sg, U, V = P6(m, band); wedge = P6(m, m.astype(np.float32))[0]; FF[i] = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1)
    if False:
      with torch.no_grad():
        a = (torch.sigmoid(seg(torch.from_numpy(np.asarray(win[i], np.float32))[:, None].cuda()))[:, 0] > .5).sum((1, 2)).cpu().numpy().astype(float)
    pass
al = lambda s: np.take_along_axis(s, A, 1); Path("reports/hmcqu/seeds").mkdir(parents=True, exist_ok=True)
np.savez(f"reports/hmcqu/seeds/s{SEED}_w24.npz", heads24=al(H12), heads24_peak=al(H12P), L=L); print("done", SEED)
