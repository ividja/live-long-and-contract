"""Artifact-free synthetic lesions (idea 3, reports/improve2/PREREG_5IDEAS.md). Usage: python -m scripts.make_field_lesions lesions|refs
lesions: for EVERY lesion of data/cache/lesions_psax.npz (same normal val heart, sector and alpha) the whole video is re-rendered from the heart's ED frame and a tracked field whose displacement inside the lesion sector's
footprint is scaled by alpha: x'_t = x_0(p + D'_t(p)), D' = D (1 - f_t (1 - alpha)); every frame, lesioned or not, comes out of the same warping, so there is no blended region to find. The tracker is re-run on the re-rendered video
(psaxR_B_s0 + refinement, as everywhere). -> data/cache/lesions_psax_fieldlevel.npz (cycles, fields, sector, alpha, source)
refs:    the 500 reference normals re-rendered the same way (alpha = 1) and re-tracked -> data/cache/refnormals_psax_rendered.npz (cycles, fields, idx)."""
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


def render_track(model, x, D, band):
    xr = warp(x[0:1, None].expand(len(x), -1, -1, -1).contiguous(), D)[:, 0]; xr[0] = x[0]
    with torch.no_grad():
        D1 = chain_fields(predict_fields(model, xr))
    D1 = refine(xr, D1, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
    return xr, D1


def main(mode):
    cfg = yaml.safe_load(open("runs/psaxR_B_s0/config.yaml")); model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/psaxR_B_s0/model.pt")); model.eval()
    if mode == "lesions":
        va = load({"dataset": "ped_psax", "data_seed": 0, "data_root": cfg["data_root"]}, "VAL", 500); fl = dict(np.load("data/cache/fields_psax_val.npz")); ls = dict(np.load("data/cache/lesions_psax.npz")); bands = band_masks(va["ed"], 7); C, F = [], []
        for k in range(len(ls["source"])):
            i = int(ls["source"][k]); s = int(ls["sector"][k]); a = float(ls["alpha"][k]); x = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda(); D = torch.from_numpy(fl["fields"][i].astype(np.float32)).cuda()
            seg = torch.from_numpy(ring_segments(va["ed"][i], bands[i])[0]).cuda(); f = gaussian_blur(sector_footprints(seg, D)[s][:, None], 2.0).clamp(0, 1)  # (T,1,H,W)
            xr, D1 = render_track(model, x, D * (1 - f * (1 - a)), bands[i]); C.append(xr.cpu().numpy().astype(np.float16)); F.append(D1.cpu().numpy().astype(np.float16))
            if k % 60 == 0:
                print(k, len(ls["source"]), flush=True)
        np.savez("data/cache/lesions_psax_fieldlevel.npz", cycles=np.stack(C), fields=np.stack(F), sector=ls["sector"], alpha=ls["alpha"], source=ls["source"])
    else:
        tr = load({"dataset": "ped_psax", "data_seed": 0, "data_root": cfg["data_root"]}, "TRAIN", 3100); fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); bands = band_masks(tr["ed"], 7); C, F = [], []
        for k, i in enumerate(fr["idx"]):
            x = torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda(); D = torch.from_numpy(fr["fields"][k].astype(np.float32)).cuda(); xr, D1 = render_track(model, x, D, bands[i])
            C.append(xr.cpu().numpy().astype(np.float16)); F.append(D1.cpu().numpy().astype(np.float16))
            if k % 100 == 0:
                print(k, len(fr["idx"]), flush=True)
        np.savez("data/cache/refnormals_psax_rendered.npz", cycles=np.stack(C), fields=np.stack(F), idx=fr["idx"])


if __name__ == "__main__":
    main(sys.argv[1])
