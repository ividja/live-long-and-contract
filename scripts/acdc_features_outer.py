"""ACDC: OUR parts on the OUTER field (follow-up to reports/improve2/PREREG_ROUND7.md; exploratory, specified before running). Usage: python -m scripts.acdc_features_outer train   (test: TPN_ALLOW_TEST=1)
Same zero-shot tracker + refinement as scripts/acdc_features.py (fields cached to data/cache/acdc_fields_{split}.npz). The outer ring r1 (7-20 px from the ED cavity; includes the septum side and the RV) is split into 6 angular sectors;
frozen PSAX ring heads (ln_shared_s0-2) read frame x tracked sector footprint -> dq summaries (12); sector features (log det J, strain along/across) per sector -> trajectories (6,25,4 with the sector area change) for a Penrose circuit
trained later on the training patients only. Output data/cache/acdc_outer_{split}.npz"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.metrics.segfeatures import ring_segments, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

TAG = os.environ.get("TPN_ACDC_TAG", "")  # "" = human masks (development setting), "_auto" = automatic outliner


def main(split):
    if split == "test":
        assert os.environ.get("TPN_ALLOW_TEST") == "1", "ACDC test split: frozen one-shot only"
    z = dict(np.load(f"data/cache/acdc{TAG}_{split}_sax.npz")); n = len(z["ef"]); trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/psaxR_B_s0/model.pt")); trk.eval(); heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/ln_shared_s{s}/model.pt")); h.eval(); heads.append(h)
    H, TR, FL = [], [], []
    for i in range(n):
        x = torch.from_numpy(z["cycle"][i].astype(np.float32)).cuda(); m = z["ed"][i]; band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach(); Dn = D.cpu().numpy(); FL.append(Dn.astype(np.float16))
        dd = ndi.distance_transform_edt(~m); r1 = ((dd > 7) & (dd <= 20)).astype(np.float32); seg, U, V = ring_segments(m, r1); cyc = z["cycle"][i].astype(np.float32)
        Q = np.mean([qtraj(h, cyc, seg, Dn) for h in heads], 0); dq = Q[:, -1] - Q[:, 0]; H.append(list(dq.mean(0)) + list(np.abs(dq).mean(0)) + list(dq.std(0)))
        sf = np.asarray(segment_features(D, seg, U, V)); foot = sector_footprints(torch.from_numpy(seg).cuda(), D); area = (foot.sum((2, 3)) / foot[:, 0].sum((1, 2)).clamp_min(1)[:, None]).cpu().numpy()[..., None]; TR.append(np.concatenate([sf, area], -1).astype(np.float32))
        if i % 100 == 0:
            print(i, n, flush=True)
    np.savez(f"data/cache/acdc_outer{TAG}_{split}.npz", heads=np.array(H, np.float32), traj=np.stack(TR), patient=z["patient"], group=z["group"]); np.savez(f"data/cache/acdc_fields{TAG}_{split}.npz", fields=np.stack(FL)); print("saved")


if __name__ == "__main__":
    main(sys.argv[1])
