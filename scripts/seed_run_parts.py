"""Reusable pieces of scripts.seed_run (tracker/segmenter loading, shared head, wedge partition) without running its main body. Trackers and segmenters must already exist."""
import torch
import numpy as np
import yaml

from scripts.seg_ed_matrix import load_model
from scripts.train_baseline import band_masks, predict_fields  # noqa: F401
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target
from src.metrics.segfeatures import ring_segments
from src.metrics.strain import segment_masks
from src.models.conservation import ConsHead
from src.models.local_noether import LocalHeads
from src.models.unet import RegUNet
from src.models.warp import warp

DEV = "cuda"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]
BASE = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; SEGTAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}


def load_models(SEED, src, variant=""):
    trk_name = BASE[src] if SEED == 0 else f"{BASE[src]}_seed{SEED}"; seg_tag = SEGTAG[src] if SEED == 0 else f"{SEGTAG[src]}_seed{SEED}"
    if variant == "bp":  # trained on BiomedParse ED outlines (TPN_ED_FROM_BP=1)
        trk_name = f"{BASE[src]}_bp_seed{SEED}"; seg_tag = f"{SEGTAG[src]}_bp_seed{SEED}"
    cfg = yaml.safe_load(open(f"runs/{trk_name}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{trk_name}/model.pt")); trk.eval(); return trk, load_model(seg_tag)


def wedges(m, family):
    w = m.astype(np.float32); return segment_masks(m, w, 3)[0] if family == "a4c" else ring_segments(m, w, 6)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


def train_head(Xtr, SEED):
    torch.manual_seed(SEED); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(SEED)
    for _ in range(1500):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


@torch.no_grad()
def brk(h, X):
    q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()
