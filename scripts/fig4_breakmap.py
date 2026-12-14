"""Qualitative figure over five seeds: wedge deficit = mean over the 5 seeds of the shared head's wedge score (each seed: its own tracker and its own fast shared head, 6 wedges), relative to the recording's mean; titles give the within-recording AUROC as mean (sd over seeds). Outlines: tracker and segmenter of seed 0. Recordings drawn with the same fixed seed as before. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.paper_qualitative5"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"; RED, GOLD, BLUE, GREEN, NAVY = "#c8202f", "#e09a00", "#1f4e9e", "#046a38", "#1c2b4a"; CM = LinearSegmentedColormap.from_list("pt", ["#ffffff", "#f4c9c4", "#e0525c", "#c8202f", "#7d1018"]); rng = np.random.default_rng(3)
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; cent = f["cent"][ok]; n = len(L); A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]; sel = list(rng.choice(mi, 4, replace=False)); _ctl = rng.choice(ctl, 2, replace=False)  # the two no-infarct recordings are drawn (keeps the random stream, so the EchoNet examples stay the same) but no longer shown
cy, em, ef, _ = get("adult", "test"); okw = em.sum((1, 2)) > 50; pick = list(rng.choice(np.where(okw & (ef >= 58) & (ef <= 70))[0], 2, replace=False)) + list(rng.choice(np.where(okw & (ef < 30))[0], 2, replace=False))
items = [("h", r, win[r], edm[r]) for r in sel] + [("e", i, cy[i], em[i]) for i in pick]
cyc, ed, _, _ = get("adult", "train"); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; P = lambda m: segment_masks(m, m.astype(np.float32), 3)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


"""Temporal break-deficit map (wedges x time, as in the scheme figure) from the SAVED heads of Fig. 4 (runs/fig4_heads_s*.pt; no training): per seed, the break b_wt = ||q_wt - q_w0|| of every wedge and frame for the 4 HMC-QU infarct recordings, z-scored per wedge and frame against the 200 adult reference windows (deficit = -z), segments in label order (septum left, base down).
Output reports/hmcqu/fig4_breakmap.npz (Z: (4 recordings, 5 seeds, 6 segments, 24 frames)). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.fig4_breakmap"""
Z = []; ZE = []
for seed in range(5):
    name = "b32d4_edonly_s4000" if seed == 0 else f"b32d4_edonly_s4000_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()
    h = Shared().to(DEV); h.load_state_dict(torch.load(f"runs/fig4_heads_s{seed}.pt")); h.eval()

    @torch.no_grad()
    def mk(w, m):
        x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(P(m)).to(DEV); return (x[None] * sector_footprints(sgm, D)).half()

    @torch.no_grad()
    def brk(X):
        q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()  # (6 wedges, 24 frames)
    B = np.stack([brk(mk(cyc[i], ed[i])) for i in idx[:200]]); mu, sd = B.mean(0), B.std(0) + 1e-6
    Z.append(np.stack([np.take_along_axis(-((brk(mk(win[r], edm[r])) - mu) / sd), A[r][:, None], 0) for r in sel]))  # label order
    ZE.append(np.stack([-((brk(mk(cy[i], em[i])) - mu) / sd) for i in pick]))  # EchoNet test examples, wedge order as in the image overlay
    print("seed", seed, "done", flush=True)
Z = np.stack(Z).transpose(1, 0, 2, 3)  # (recordings, seeds, 6, 24)
ZE = np.stack(ZE).transpose(1, 0, 2, 3); np.savez("reports/hmcqu/fig4_breakmap.npz", Z=Z, ZE=ZE, sel=np.array(sel), lab=np.stack([L[r] for r in sel])); print("written")
