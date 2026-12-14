"""One seed of the whole label-free pipeline for one SOURCE (independent tracker, ED-trained segmenter and shared head), scored on the TEST split of all five targets. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.seed_run SEED SOURCE
Seed 0 reuses the trained tracker and segmenter of the main results (the head is retrained with seed 0, single head); seeds >= 1 train a new tracker (configs derived from the seed-1 configs; seed 1 tracker reused), a new segmenter (scripts.seg_ed with env SEED, 40 epochs, base 48, CONTRACT 0.5) and one new fast shared head (300 normal windows, 1500 steps, seed = SEED, 6 wedges).
Output reports/phase3/seeds/s{SEED}_{SOURCE}_{TARGET}.npz: fac (tracked area ratio), segf (segmenter min-area fractional change), heads (z of head score), dice (gate Dice on the target's first 300 train windows), ef, group."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import ring_segments  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

SEED, src = int(sys.argv[1]), sys.argv[2]; DEV = "cuda"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]
BASE = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; SEGTAG = {"adult": "adult_b48e40_c50", **{s: f"{s}_v2" for s in DS[1:]}}
Path("logs").mkdir(exist_ok=True); Path("runs").mkdir(exist_ok=True)
trk_name = BASE[src] if SEED == 0 else f"{BASE[src]}_seed{SEED}"; seg_tag = SEGTAG[src] if SEED == 0 else f"{SEGTAG[src]}_seed{SEED}"
if not Path(f"runs/{trk_name}/model.pt").exists():
    cfg = yaml.safe_load(open(f"configs/tk_{BASE[src]}_seed1.yaml")); cfg["seed"] = SEED; cfg["name"] = trk_name; yaml.safe_dump(cfg, open(f"configs/tk_{trk_name}.yaml", "w")); subprocess.run([sys.executable, "scripts/train_tracker.py", f"configs/tk_{trk_name}.yaml"], check=True, stdout=open(f"logs/seed_trk_{trk_name}.log", "w"), stderr=subprocess.STDOUT)
if not Path(f"runs/segED_{seg_tag}/model.pt").exists():
    env = dict(os.environ, SEED=str(SEED), CONTRACT="0.5"); subprocess.run([sys.executable, "scripts/seg_ed.py", src, "48", "40", f"_v2_seed{SEED}" if src != "adult" else f"_b48e40_c50_seed{SEED}"], check=True, env=env, stdout=open(f"logs/seed_seg_{seg_tag}.log", "w"), stderr=subprocess.STDOUT)
    if not Path(f"runs/segED_{seg_tag}/model.pt").exists():  # tag naming differs
        raise SystemExit("segmenter tag mismatch: " + seg_tag)
cfg = yaml.safe_load(open(f"runs/{trk_name}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{trk_name}/model.pt")); trk.eval(); seg = load_model(seg_tag)


def wedges(m, family):
    w = m.astype(np.float32); return segment_masks(m, w, 3)[0] if family == "a4c" else ring_segments(m, w, 6)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


@torch.no_grad()
def make_X(win, m, family):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); sg = torch.from_numpy(wedges(m, family)).to(DEV); D = chain_fields(predict_fields(trk, x)); return (x[None] * sector_footprints(sg, D)).half(), D


def train_head(Xtr):
    torch.manual_seed(SEED); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(SEED)
    for _ in range(1500):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


@torch.no_grad()
def brk(h, X):
    q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()


cyc, ed, ef, _ = get(src, "train"); assert (ef >= 50).all(); fam = FAMILY[src]; idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]
Xtr = torch.stack([make_X(cyc[i], ed[i], fam)[0].cpu() for i in idx]); head = train_head(Xtr); B = np.stack([brk(head, Xtr[i].to(DEV)) for i in range(min(200, len(Xtr)))]); mu, sd = B.mean(0), B.std(0) + 1e-6; del Xtr
Path("reports/phase3/seeds").mkdir(parents=True, exist_ok=True)
for tgt in os.environ.get("TARGETS", ",".join(DS)).split(","):
    cy_t, em_t, _, _ = get(tgt, "train"); n = min(300, len(cy_t)); x0 = torch.from_numpy(np.asarray(cy_t[:n, 0], np.float32))[:, None]; dd = []
    with torch.no_grad():
        for i in range(0, n, 64):
            pe = (torch.sigmoid(seg(x0[i:i + 64].cuda()))[:, 0] > 0.5).cpu().numpy(); h_ = np.asarray(em_t[:n][i:i + 64]).astype(bool); dd.append(2 * (pe & h_).sum((1, 2)) / (pe.sum((1, 2)) + h_.sum((1, 2)) + 1e-6))
    dice = float(np.mean(np.concatenate(dd))); cy, em, efv, grp = get(tgt, "test"); tf = FAMILY[tgt]; n = len(cy); fac = np.full(n, np.nan); segf = np.full(n, np.nan); hz = np.full(n, np.nan)
    for i in range(n):
        if em[i].sum() < 50:
            continue
        X, D = make_X(cy[i], em[i], tf); e = torch.from_numpy(em[i].astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            fac[i] = float(warp(e, D[-1:]).sum() / e.sum()); a = (torch.sigmoid(seg(torch.from_numpy(np.asarray(cy[i], np.float32))[:, None].cuda()))[:, 0] > .5).sum((1, 2)).cpu().numpy().astype(float)
        segf[i] = 1 - a.min() / a[0] if a[0] > 20 else np.nan; hz[i] = -((brk(head, X) - mu) / sd).mean()
    np.savez(f"reports/phase3/seeds/s{SEED}_{src}_{tgt}.npz", fac=fac, segf=segf, heads=hz, dice=dice, ef=efv, group=np.asarray(grp).astype(str)); print(SEED, src, tgt, "dice", round(dice, 3), flush=True)
print("done", SEED, src)
