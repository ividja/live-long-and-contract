"""Inputs for the Boolean (Turing) distillation of the shared head of ONE SEED: Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.turing_seed_extract SEED SRC
Seed tracker (runs/{BASE}[_seed{S}]), one fast shared head (300 normal windows, 1500 steps, 6 wedges, seed = SEED; saved to runs/v2seedhead_{SRC}_s{SEED}.pt) as the floating teacher. Per window: Q (1,6,25,4) the head's per-frame quantities, C (1,6,25,64,2,2) its pooled last-convolution features (input of the hybrid read-out), F (6,25,4) segment trajectories, ef, group. TARGET sets: train (up to 1,000 normal windows of SRC) and the five test sets. Output data/cache/th_{SRC}_{TARGET}_rv2s{SEED}.npz (read by scripts.turing_y_train with TH_REFINE=v2s{SEED}, HEADSONLY=1, NTEACH=1)."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

SEED, src = int(sys.argv[1]), sys.argv[2]; DEV = "cuda"; BASE = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}[src]; name = BASE if SEED == 0 else f"{BASE}_seed{SEED}"
cfg = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval(); fam = FAMILY[src]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


wedges = lambda m, family: segment_masks(m, m.astype(np.float32), 3)[0] if family == "a4c" else part("sax")(m, m.astype(np.float32))[0]


@torch.no_grad()
def mk(w, m, family):
    x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(wedges(m, family)).to(DEV); return (x[None] * sector_footprints(sgm, D)).half(), D, x


hp = Path(f"runs/v2seedhead_{src}_s{SEED}.pt")
if hp.exists():
    h = Shared().to(DEV); h.load_state_dict(torch.load(hp)); h.eval()
else:
    cyc, ed, ef0, _ = get(src, "train"); assert (ef0 >= 50).all(); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; Xtr = torch.stack([mk(cyc[i], ed[i], fam)[0].cpu() for i in idx]); torch.manual_seed(SEED); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(SEED)
    for _ in range(1500):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sl = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    h.eval(); torch.save(h.state_dict(), hp); del Xtr
for tgt in ["train", "adult", "ped_a4c", "camus", "ped_psax", "acdc"]:
    out = f"data/cache/th_{src}_{tgt}_rv2s{SEED}.npz"
    if os.path.exists(out):
        continue
    if tgt == "train":
        cy, em, ef_, grp = get(src, "train"); idx = np.sort(np.random.default_rng(1).permutation(len(em))[:1000]); tf = fam
    else:
        cy, em, ef_, grp = get(tgt, "test"); idx = np.arange(len(em)); tf = FAMILY[tgt]
    Pp = part(tf); Fe, Q, C, ef, G = [], [], [], [], []
    for n, i in enumerate(idx):
        m = em[i]
        if m.sum() < 50:
            Fe.append(np.full((6, 25, 4), np.nan, np.float32)); Q.append(np.full((1, 6, 25, 4), np.nan, np.float32)); C.append(np.zeros((1, 6, 25, 64, 2, 2), np.float16)); ef.append(float(ef_[i])); G.append(grp[i]); continue
        X, D, x = mk(cy[i], m, tf); band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            sg, U, V = Pp(m, band); wedge = Pp(m, m.astype(np.float32))[0]; Fe.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); mf = X.float()
            Q.append(h(mf[None])[0].cpu().numpy()[None]); C.append(Fn.adaptive_avg_pool2d(h.heads[0].f[:9](mf.reshape(-1, 1, *mf.shape[-2:])), 2).reshape(6, 25, 64, 2, 2).half().cpu().numpy()[None])
        ef.append(float(ef_[i])); G.append(grp[i])
    np.savez(out, F=np.stack(Fe), Q=np.stack(Q).astype(np.float32), C=np.stack(C), ef=np.array(ef), group=np.array(G)); print("saved", out, flush=True)
