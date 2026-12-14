"""Synthetic wall-motion lesions on normal PSAX val hearts (Phase 4 localisation test, run here for the local heads). Usage:
  python -m scripts.make_lesions N_VIDEOS [SEED] [OUT.npz] [EXCLUDE.npz]
For each source normal heart (EF>=55) and each severity alpha in {0.5 (hypokinetic), 0.0 (akinetic), -0.5 (dyskinetic)}, one random ring sector
is made to follow alpha x its tracked motion: x'_t = (1-f_t) x_t + f_t * x_0(p + alpha D_t(p)), f_t = the sector's tracked footprint (blurred).
The tracker (psaxR_B_s0 + per-video refinement, same settings as everywhere else) is then re-run on the modified video.
Saves data/cache/lesions_psax.npz: cycles, fields, true sector, alpha, source index. The tracker never saw lesions; none are used in training."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import ring_segments  # noqa: E402
from src.models.local_noether import sector_footprints  # noqa: E402
from src.models.refine import chain_fields, gaussian_blur, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def main(n_videos, seed="0", out="data/cache/lesions_psax.npz", exclude="", split="VAL", n_cache="500", fields="data/cache/fields_psax_val.npz"):
    n_videos = int(n_videos); rng = np.random.default_rng(int(seed))
    cfg = yaml.safe_load(open("runs/psaxR_B_s0/config.yaml"))
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/psaxR_B_s0/model.pt")); model.eval()
    va = load({"dataset": "ped_psax", "data_seed": 0, "data_root": cfg["data_root"]}, split, int(n_cache))
    fl = dict(np.load(fields)); bands = band_masks(va["ed"], 7)
    src = np.nonzero(va["ef"] >= 55)[0]
    if exclude:  # source hearts already used by an earlier lesion set
        src = np.setdiff1d(src, np.load(exclude)["source"])
    src = rng.permutation(src)[:n_videos]
    cycles, fields, sector, alpha, source = [], [], [], [], []
    for i in src:
        x = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda(); D = torch.from_numpy(fl["fields"][i].astype(np.float32)).cuda()
        seg = torch.from_numpy(ring_segments(va["ed"][i], bands[i])[0]).cuda()
        foot = sector_footprints(seg, D)  # (S,T,H,W)
        for a in (0.5, 0.0, -0.5):
            s = int(rng.integers(6)); f = gaussian_blur(foot[s][:, None], 2.0).clamp(0, 1)  # (T,1,H,W)
            repl = warp(x[0:1, None].expand(len(x), -1, -1, -1).contiguous(), a * D)  # x_0(p + alpha D_t(p))
            xm = (1 - f) * x[:, None] + f * repl; xm = xm[:, 0]
            xm[0] = x[0]
            with torch.no_grad():
                D1 = chain_fields(predict_fields(model, xm))
            D1 = refine(xm, D1, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
            cycles.append(xm.cpu().numpy().astype(np.float16)); fields.append(D1.cpu().numpy().astype(np.float16)); sector.append(s); alpha.append(a); source.append(int(i))
    np.savez(out, cycles=np.stack(cycles), fields=np.stack(fields), sector=np.array(sector), alpha=np.array(alpha), source=np.array(source))
    print("lesions", len(sector))


if __name__ == "__main__":
    main(*sys.argv[1:8])
