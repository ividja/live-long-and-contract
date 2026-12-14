"""Review experiment: tracker WITHOUT the incompressibility prior (lambda_inc = 0), everything else as in the main run.
The tracker is retrained per source and seed with lambda_inc = 0, the shared circuit is retrained on it, the segmenter and gate of the main run are reused (they do not depend on the tracker), and the cells are scored on the TEST split of every target with the human ED outline.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_noinc SEED SOURCE
Output reports/rev_noinc/s{SEED}_{SRC}_{TGT}.npz (fac, heads, segf, dice, ef, group: same keys as reports/phase3/seeds)"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SEED, src = int(sys.argv[1]), sys.argv[2]; DEV = "cuda"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; OUT = Path("reports/rev_noinc"); OUT.mkdir(parents=True, exist_ok=True)
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.seed_run_parts import BASE, brk, train_head, wedges  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.models.local_noether import sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

TG = [t for t in DS if not (OUT / f"s{SEED}_{src}_{t}.npz").exists()]
if not TG:
    raise SystemExit("all cells done")
name = f"{BASE[src]}_noinc_seed{SEED}"
if not Path(f"runs/{name}/model.pt").exists():
    cfg = yaml.safe_load(open(f"configs/tk_{BASE[src]}_seed1.yaml")); cfg["seed"] = SEED; cfg["name"] = name; cfg["lambda_inc"] = 0; yaml.safe_dump(cfg, open(f"configs/tk_{name}.yaml", "w"))
    subprocess.run([sys.executable, "scripts/train_tracker.py", f"configs/tk_{name}.yaml"], check=True, stdout=open(f"logs/rev_noinc_trk_{name}.log", "w"), stderr=subprocess.STDOUT)
c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval()


@torch.no_grad()
def chain(win):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); return x, chain_fields(predict_fields(trk, x))


@torch.no_grad()
def feat(x, D, m, family):
    sg = torch.from_numpy(wedges(m, family)).to(DEV); return (x[None] * sector_footprints(sg, D)).half()


cyc, ed, ef, _ = get(src, "train"); fam = FAMILY[src]; idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]
Xtr = torch.stack([feat(*chain(cyc[i]), ed[i], fam).cpu() for i in idx]); head = train_head(Xtr, SEED); B = np.stack([brk(head, Xtr[i].to(DEV)) for i in range(min(200, len(Xtr)))]); mu, sd = B.mean(0), B.std(0) + 1e-6; del Xtr
for tgt in TG:
    cy, em, efv, grp = get(tgt, "test"); tf = FAMILY[tgt]; n = len(cy); M = np.load(f"reports/phase3/seeds/s{SEED}_{src}_{tgt}.npz", allow_pickle=True); fac = np.full(n, np.nan); hz = np.full(n, np.nan)
    for i in range(n):
        if em[i].sum() < 50:
            continue
        x, D = chain(cy[i]); e = torch.from_numpy(em[i].astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            fac[i] = float(warp(e, D[-1:]).sum() / e.sum())
        hz[i] = -((brk(head, feat(x, D, em[i], tf)) - mu) / sd).mean()
    np.savez(OUT / f"s{SEED}_{src}_{tgt}.npz", fac=fac, heads=hz, segf=M["segf"], dice=M["dice"], ef=efv, group=np.asarray(grp).astype(str)); print(SEED, src, tgt, "done", flush=True)
