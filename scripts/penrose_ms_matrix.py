"""Multi-scale Penrose heads over the 25 source x target TEST cells. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.penrose_ms_matrix SOURCE
Per source: ONE shared Noether head (3 seeds) trained on 300 NORMAL training windows with the source v2 tracker (chained fields; recipe of scripts.penrose_heads: 1500 steps, batch 8, same losses) at three replication scales: 6, 12, 24 wedges of the ED cavity (A4C: n_long = 3, 6, 12 slabs x 2 walls; short axis: 6 / 12 / 24 angular sectors). Head score of a window = -mean z of the break over wedges and time vs the head's reference on 200 training windows. Each target window is processed with the target's own partition family and the SOURCE tracker (as scripts.v2_hc_eval). Output reports/phase3/v2hc_ms/{SOURCE}_{TARGET}.npz: H (3 scales, 3 seeds, n windows), ef, group."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import ring_segments  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"; src = sys.argv[1]; trk = tracker_v2(src); NLS = (3, 6, 12); SEEDS = (0, 1, 2)


def wedges(m, nl, family):
    w = m.astype(np.float32)
    return segment_masks(m, w, nl)[0] if family == "a4c" else ring_segments(m, w, 2 * nl)[0]


class Shared(LocalHeads):
    def __init__(self, nseg):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = nseg; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


@torch.no_grad()
def make_X(win, m, nl, family):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); seg = torch.from_numpy(wedges(m, nl, family)).to(DEV); D = chain_fields(predict_fields(trk, x)); return (x[None] * sector_footprints(seg, D)).half()


def train(nseg, Xtr, seed, steps=1500):
    torch.manual_seed(seed); h = Shared(nseg).to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * nseg, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, nseg, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


@torch.no_grad()
def brk(h, X):
    q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()


cyc, ed, ef, _ = get(src, "train"); assert (ef >= 50).all(); fam = FAMILY[src]; rng = np.random.default_rng(0); idx = [i for i in rng.permutation(len(ed)) if ed[i].sum() >= 50][:300]
TARGETS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; data = {t: get(t, "test") for t in TARGETS}; out = {t: np.full((3, 3, len(data[t][1])), np.nan, np.float32) for t in TARGETS}
for li, nl in enumerate(NLS):
    Xtr = torch.stack([make_X(cyc[i], ed[i], nl, fam).cpu() for i in idx]); nseg = Xtr.shape[1]; heads = [train(nseg, Xtr, s) for s in SEEDS]; refs = []
    for h in heads:
        B = np.stack([brk(h, Xtr[i].to(DEV)) for i in range(min(200, len(Xtr)))]); refs.append((B.mean(0), B.std(0) + 1e-6))
    del Xtr; torch.cuda.empty_cache(); print(src, "scale", 2 * nl, "wedges trained", flush=True)
    for t in TARGETS:
        cy, em, _, _ = data[t]; tf = FAMILY[t]
        for i in range(len(em)):
            if em[i].sum() < 50:
                continue
            X = make_X(cy[i], em[i], nl, tf)
            for si, (h, (mu, sd)) in enumerate(zip(heads, refs)):
                out[t][li, si, i] = -((brk(h, X) - mu) / sd).mean()
        print(src, "scale", 2 * nl, "target", t, "done", flush=True)
Path("reports/phase3/v2hc_ms").mkdir(parents=True, exist_ok=True)
for t in TARGETS:
    np.savez(f"reports/phase3/v2hc_ms/{src}_{t}.npz", H=out[t], ef=data[t][2], group=np.asarray(data[t][3]).astype(str))
print("done", src)
