"""Whole pipeline without human outlines: tracker, segmenter and shared head are TRAINED on BiomedParse ED outlines of the normal source videos (TPN_ED_FROM_BP=1, data/cache/bp_train_masks.npz), the gate is calibrated with BiomedParse outlines on 300 target training frames, and the test windows get the BiomedParse outline. Sources/targets: all five datasets; one seed.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.outline_bp_e2e SEED SOURCE      Output reports/outline_table_bp/s{SEED}_{SRC}_{TGT}.npz"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

os.environ["TPN_ED_FROM_BP"] = "1"; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SEED, src = int(sys.argv[1]), sys.argv[2]; DEV = "cuda"; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; OUT = Path("reports/outline_table_bp"); OUT.mkdir(parents=True, exist_ok=True)
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.seed_run_parts import BASE, SEGTAG, brk, load_models, train_head, wedges  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.models.local_noether import sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

trk_name = f"{BASE[src]}_bp_seed{SEED}"; seg_tag = f"{SEGTAG[src]}_bp_seed{SEED}"
if not Path(f"runs/{trk_name}/model.pt").exists():
    cfg = yaml.safe_load(open(f"configs/tk_{BASE[src]}_seed1.yaml")); cfg["seed"] = SEED; cfg["name"] = trk_name; yaml.safe_dump(cfg, open(f"configs/tk_{trk_name}.yaml", "w")); subprocess.run([sys.executable, "scripts/train_tracker.py", f"configs/tk_{trk_name}.yaml"], check=True, stdout=open(f"logs/bp_trk_{trk_name}.log", "w"), stderr=subprocess.STDOUT)
if not Path(f"runs/segED_{seg_tag}/model.pt").exists():
    env = dict(os.environ, SEED=str(SEED), CONTRACT="0.5"); suffix = f"_b48e40_c50_bp_seed{SEED}" if src == "adult" else f"_v2_bp_seed{SEED}"; subprocess.run([sys.executable, "scripts/seg_ed.py", src, "48", "40", suffix], check=True, env=env, stdout=open(f"logs/bp_seg_{seg_tag}.log", "w"), stderr=subprocess.STDOUT)
trk, seg = load_models(SEED, src, "bp")


@torch.no_grad()
def chain(win):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); return x, chain_fields(predict_fields(trk, x))


@torch.no_grad()
def feat(x, D, m, family):
    sg = torch.from_numpy(wedges(m, family)).to(DEV); return (x[None] * sector_footprints(sg, D)).half()


TG = [t for t in DS if not (OUT / f"s{SEED}_{src}_{t}.npz").exists()]
if not TG:
    raise SystemExit("all cells done")
cyc, ed, ef, _ = get(src, "train"); fam = FAMILY[src]; idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]; print("train videos with BiomedParse outline", len(ed), flush=True)
Xtr = torch.stack([feat(*chain(cyc[i]), ed[i], fam).cpu() for i in idx]); head = train_head(Xtr, SEED); B = np.stack([brk(head, Xtr[i].to(DEV)) for i in range(min(200, len(Xtr)))]); mu, sd = B.mean(0), B.std(0) + 1e-6; del Xtr
for tgt in TG:
    cy_t, em_t, _, _ = get(tgt, "train")
    if len(cy_t) < 20:  # no BiomedParse training outlines for this target yet (masks are added by scripts.bp_train_masks2): leave the cell for the full run
        print("skip", tgt, "no gate frames", flush=True); continue
    n = min(300, len(cy_t)); x0 = torch.from_numpy(np.asarray(cy_t[:n, 0], np.float32))[:, None]; dd = []
    with torch.no_grad():
        for i in range(0, n, 64):
            pe = (torch.sigmoid(seg(x0[i:i + 64].cuda()))[:, 0] > 0.5).cpu().numpy(); h_ = np.asarray(em_t[:n][i:i + 64]).astype(bool); dd.append(2 * (pe & h_).sum((1, 2)) / (pe.sum((1, 2)) + h_.sum((1, 2)) + 1e-6))
    gdice = float(np.mean(np.concatenate(dd))); gate = float(gdice >= 0.85)
    cy, em, efv, grp = get(tgt, "test"); tf = FAMILY[tgt]; n = len(cy); bpm = np.load(f"reports/outline_backends/masks_bp_{tgt}.npz")["masks"]; R = {k: np.full(n, np.nan) for k in ("fac_bp", "h_bp", "segf", "dice_bp")}
    for i in range(n):
        if em[i].sum() < 50:
            continue
        x, D = chain(cy[i]); g = em[i].astype(bool); m = bpm[i].astype(bool)
        with torch.no_grad():
            sm = torch.sigmoid(seg(x[:, None])[:, 0]) > .5; a = sm.sum((1, 2)).cpu().numpy().astype(float)
        R["segf"][i] = 1 - a.min() / a[0] if a[0] > 20 else np.nan; R["dice_bp"][i] = 2 * (m & g).sum() / (m.sum() + g.sum() + 1e-6)
        if m.sum() < 50:
            continue
        try:
            e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); R["fac_bp"][i] = float(warp(e, D[-1:]).sum() / e.sum()); R["h_bp"][i] = -((brk(head, feat(x, D, m, tf)) - mu) / sd).mean()
        except Exception as ex:
            print("fail", i, repr(ex)[:80])
    np.savez(OUT / f"s{SEED}_{src}_{tgt}.npz", gate=gate, gate_dice=gdice, ef=efv, group=np.asarray(grp).astype(str), **R); print(SEED, src, tgt, "gate dice", round(gdice, 3), "done", flush=True)
