"""Full method (tracker + gated segmenter + shared head) with three sources of the ED outline at test time: the human outline, the ED outline from the source-trained segmenter (first frame of the window, threshold 0.5), and BiomedParse v2 (zero-shot, prompt "left ventricle").
Everything else is as in scripts.seed_run (same trackers, segmenters, gate and head recipe per seed; the gate is calibrated on 300 target training frames with the human outline, as in the main tables). Test split, sources/targets: adult, ped_a4c.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.outline_table export | run SEED SOURCE | table
Output reports/outline_table/s{SEED}_{SRC}_{TGT}.npz, outline_table.csv"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]; OUT = Path("reports/outline_table"); OUT.mkdir(parents=True, exist_ok=True); BP = Path("external")
from scripts.matrix_ours import FAMILY, get  # noqa: E402


def u8(f):
    lo, hi = np.percentile(f, [1, 99]); return (255 * np.clip((f - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


if sys.argv[1] == "export":
    for t in DS:
        if (BP / f"frames_{t}.npz").exists():
            continue
        cy, em, ef, _ = get(t, "test"); np.savez(BP / f"frames_{t}.npz", frames=np.stack([u8(c[0]) for c in cy])); print(t, cy.shape)
    raise SystemExit
if sys.argv[1] == "run":
    SEED, src = int(sys.argv[2]), sys.argv[3]; DEV = "cuda"
    from scripts.seed_run_parts import BASE, SEGTAG, Shared, brk, load_models, train_head, wedges  # noqa: E402
    from src.models.local_noether import sector_footprints  # noqa: E402
    from src.models.refine import chain_fields  # noqa: E402
    from src.models.warp import warp  # noqa: E402
    from scripts.train_baseline import predict_fields  # noqa: E402
    TG = [t for t in DS if not (OUT / f"s{SEED}_{src}_{t}.npz").exists()]
    if not TG:
        raise SystemExit("all cells done")
    trk, seg = load_models(SEED, src); cyc, ed, ef, _ = get(src, "train"); fam = FAMILY[src]; idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]

    @torch.no_grad()
    def chain(win):
        x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); return x, chain_fields(predict_fields(trk, x))

    @torch.no_grad()
    def feat(x, D, m, family):
        sg = torch.from_numpy(wedges(m, family)).to(DEV); return (x[None] * sector_footprints(sg, D)).half()
    Xtr = torch.stack([feat(*chain(cyc[i]), ed[i], fam).cpu() for i in idx]); head = train_head(Xtr, SEED); B = np.stack([brk(head, Xtr[i].to(DEV)) for i in range(min(200, len(Xtr)))]); mu, sd = B.mean(0), B.std(0) + 1e-6; del Xtr
    for tgt in TG:
        cy, em, efv, grp = get(tgt, "test"); tf = FAMILY[tgt]; n = len(cy); gate = float(np.load(f"reports/phase3/seeds/s{SEED}_{src}_{tgt}.npz", allow_pickle=True)["dice"] >= 0.85); bpm = np.load(f"reports/outline_backends/masks_bp_{tgt}.npz")["masks"]
        R = {k: np.full(n, np.nan) for k in ("fac_given", "fac_seg", "fac_bp", "h_given", "h_seg", "h_bp", "dice_seg", "dice_bp", "segf")}
        for i in range(n):
            if em[i].sum() < 50:
                continue
            x, D = chain(cy[i]); g = em[i].astype(bool)
            with torch.no_grad():
                sm = torch.sigmoid(seg(x[:, None])[:, 0]) > .5; a = sm.sum((1, 2)).cpu().numpy().astype(float); m_seg = sm[0].cpu().numpy()
            R["segf"][i] = 1 - a.min() / a[0] if a[0] > 20 else np.nan
            for key, m in (("given", g), ("seg", m_seg), ("bp", bpm[i].astype(bool))):
                if key != "given":
                    R["dice_" + key][i] = 2 * (m & g).sum() / (m.sum() + g.sum() + 1e-6)
                if m.sum() < 50:
                    continue
                try:
                    e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); R["fac_" + key][i] = float(warp(e, D[-1:]).sum() / e.sum()); R["h_" + key][i] = -((brk(head, feat(x, D, m, tf)) - mu) / sd).mean()
                except Exception as ex:  # degenerate outline for the wedge partition
                    print("fail", key, i, repr(ex)[:80])
        np.savez(OUT / f"s{SEED}_{src}_{tgt}.npz", gate=gate, ef=efv, group=np.asarray(grp).astype(str), **R); print(SEED, src, tgt, "done", flush=True)
