"""Five-seed versions of the ablation variants, one (seed, source, variant): TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.seed_variants SEED SOURCE VARIANT
VARIANT circ    : Penrose trajectory autoencoders (3 circuits, scripts.improve_s3_tpn) trained on the segment-feature trajectories (6 x 25 x 4) of up to 800 normal training windows of the seed's tracker; score = oriented learned quantity averaged over the 3 circuits.
VARIANT long    : the shared head with the longer recipe (3,000 steps, 600 normal windows, seed = SEED, 6 wedges).
VARIANT esaware : tracker trained with the incompressibility region placed with the human ES mask (pen_ed_only false; the earlier, ES-aware version), seed = SEED, 4000 steps, no refinement; score = tracked area ratio.
Output reports/phase3/seeds/v{VARIANT}{SEED}_{SOURCE}_{TARGET}.npz (score, ef, group)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import circ_score, train_circuits  # noqa: E402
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

SEED, src, VAR = int(sys.argv[1]), sys.argv[2], sys.argv[3]; DEV = "cuda"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]
BASE = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}[src]; name = BASE if SEED == 0 else f"{BASE}_seed{SEED}"
if VAR == "esaware":
    name = f"{BASE}_esaware_s{SEED}"
    if not Path(f"runs/{name}/model.pt").exists():
        cfg = yaml.safe_load(open(f"configs/tk_{BASE}_seed1.yaml")); cfg["seed"] = SEED; cfg["name"] = name; cfg["pen_ed_only"] = False; yaml.safe_dump(cfg, open(f"configs/tk_{name}.yaml", "w")); subprocess.run([sys.executable, "scripts/train_tracker.py", f"configs/tk_{name}.yaml"], check=True, stdout=open(f"logs/var_trk_{name}.log", "w"), stderr=subprocess.STDOUT)
cfg = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()
fam = FAMILY[src]; Pf = part(fam)


def wedges(m, family, nl=3):
    w = m.astype(np.float32); return segment_masks(m, w, nl)[0]


@torch.no_grad()
def feats(win, m, family):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); band = band_masks(m[None], 7)[0]; sg, U, V = Pf(m, band) if family == fam else part(family)(m, band); wedge = (Pf if family == fam else part(family))(m, m.astype(np.float32))[0]
    e = torch.from_numpy(m.astype(np.float32))[None, None].to(DEV); return np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32), float(warp(e, D[-1:]).sum() / e.sum()), D, x


cyc, ed, ef, key = get(src, "train"); assert (ef >= 50).all(); rng = np.random.default_rng(SEED)
if VAR == "circ":
    sub = [i for i in rng.permutation(len(ed))[:800] if ed[i].sum() >= 50]; Fs, Cs, Ks = [], [], []
    for i in sub:
        F, r, _, _ = feats(cyc[i], ed[i], fam); Fs.append(F); Cs.append(r); Ks.append(key[i])
    circuits = train_circuits(np.stack(Fs), np.array(Cs), np.array(Ks))
elif VAR == "long":
    class Shared(LocalHeads):
        def __init__(self):
            torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])
    idx = [i for i in rng.permutation(len(ed)) if ed[i].sum() >= 50][:600]

    @torch.no_grad()
    def mkX(win, m, family):
        x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); D = chain_fields(predict_fields(trk, x)); sgm = torch.from_numpy(wedges(m, family)).to(DEV); return (x[None] * sector_footprints(sgm, D)).half()
    wf = lambda m, family: (segment_masks(m, m.astype(np.float32), 3)[0] if family == "a4c" else part("sax")(m, m.astype(np.float32))[0])
    wedges = wf
    Xtr = torch.stack([mkX(cyc[i], ed[i], fam).cpu() for i in idx]); torch.manual_seed(SEED); h = Shared().to(DEV); opt = torch.optim.Adam(h.parameters(), 3e-4); g = torch.Generator().manual_seed(SEED)
    for _ in range(3000):
        X = Xtr[torch.randint(0, len(Xtr), (8,), generator=g)].to(DEV).float(); q = h(X); B = X.shape[0]; qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = int(torch.randint(0, 6, (1,)).item()); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sl = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sl], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    h.eval()

    @torch.no_grad()
    def brk(X):
        q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()
    Bk = np.stack([brk(Xtr[i].to(DEV)) for i in range(min(200, len(Xtr)))]); mu, sd = Bk.mean(0), Bk.std(0) + 1e-6; del Xtr
Path("reports/phase3/seeds").mkdir(parents=True, exist_ok=True)
for tgt in DS:
    cy, em, efv, grp = get(tgt, "test"); tf = FAMILY[tgt]; n = len(cy); sc = np.full(n, np.nan)
    for i in range(n):
        if em[i].sum() < 50:
            continue
        if VAR == "circ":
            F, _, _, _ = feats(cy[i], em[i], tf); sc[i] = circ_score(circuits, F[None])[0]
        elif VAR == "long":
            sc[i] = -((brk(mkX(cy[i], em[i], tf)) - mu) / sd).mean()
        else:
            _, r, _, _ = feats(cy[i], em[i], tf); sc[i] = r
    np.savez(f"reports/phase3/seeds/v{VAR}{SEED}_{src}_{tgt}.npz", score=sc, ef=efv, group=np.asarray(grp).astype(str)); print(SEED, src, VAR, tgt, flush=True)
print("done", SEED, src, VAR)
