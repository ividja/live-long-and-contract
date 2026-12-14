"""ACDC per-slice features for the group-classification test (reports/improve2/PREREG_ROUND7.md). Usage: python -m scripts.acdc_features train      (test split only with TPN_ALLOW_TEST=1: python -m scripts.acdc_features test)
Zero-shot tracker (no ACDC labels): pediatric short-axis tracker psaxR_B_s0 + per-video refinement (ED-cavity ring penalty), mid-ventricular slices, human ED masks for footprints (development setting).
Blocks: geom (tracked cavity and wall area ratios, per-sector cavity/wall ratios), strain (per-sector log det J / strain along / across, summarised), heads (frozen PSAX ring heads ln_shared_s0-2: change of q per sector, summarised),
outer (rings 7-20 / 20-45 / >45 px from the ED cavity: area ratio, |D|, dx, dy, curl, std|D|), traj (per-sector trajectories (6,25,4) for the Penrose circuit, trained later on training patients only). Output data/cache/acdc_feats_{split}.npz"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, ring_segments, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

TAG = os.environ.get("TPN_ACDC_TAG", "")  # "" = human masks (development setting), "_auto" = automatic outliner


def stats(v):  # (6,) across sectors -> mean, std, min, max
    return [float(np.mean(v)), float(np.std(v)), float(np.min(v)), float(np.max(v))]


def ring_feats(D, m, fan):
    dd = ndi.distance_transform_edt(~m); dx_y, dx_x = np.gradient(D[0]); dy_y, dy_x = np.gradient(D[1]); J = (1 + dx_x) * (1 + dy_y) - dx_y * dx_x * 0 - dx_y * dy_x; curl = dy_x - dx_y; mag = np.hypot(D[0], D[1]); out = []
    for lo, hi in ((7, 20), (20, 45), (45, 1e9)):
        r = (dd > lo) & (dd <= hi) & fan; out += [J[r].mean(), mag[r].mean(), D[0][r].mean(), D[1][r].mean(), curl[r].mean(), mag[r].std()] if r.sum() > 20 else [1, 0, 0, 0, 0, 0]
    return out


def main(split):
    if split == "test":
        assert os.environ.get("TPN_ALLOW_TEST") == "1", "ACDC test split: frozen one-shot only"
    z = dict(np.load(f"data/cache/acdc{TAG}_{split}_sax.npz")); n = len(z["ef"]); trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/psaxR_B_s0/model.pt")); trk.eval(); heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/ln_shared_s{s}/model.pt")); h.eval(); heads.append(h)
    F, traj = [], []; names = None
    for i in range(n):
        x = torch.from_numpy(z["cycle"][i].astype(np.float32)).cuda(); m, mm = z["ed"][i], z["edm"][i]; band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach(); Dn = D.cpu().numpy(); fan = z["cycle"][i].astype(np.float32).std(0) > 1e-3
        e = lambda mask: torch.from_numpy(mask.astype(np.float32))[None, None].cuda(); ratio = lambda mask: float(warp(e(mask), D[-1:]).sum() / max(float(mask.sum()), 1.0))
        wedge, U, V = ring_segments(m, m.astype(np.float32)); wall, Uw, Vw = ring_segments(m, mm.astype(np.float32)); cav_s = np.array([ratio(wedge[s] > 0) for s in range(6)]); wall_s = np.array([ratio(wall[s] > 0) for s in range(6)])
        geom = [ratio(m), ratio(mm)] + stats(cav_s) + stats(wall_s)
        sf = np.asarray(segment_features(D, wall, Uw, Vw)); strain = [v for c in range(3) for v in stats(sf[:, -1, c])]
        Q = np.mean([qtraj(h, z["cycle"][i].astype(np.float32), wall, Dn) for h in heads], 0); dq = Q[:, -1] - Q[:, 0]; hf = list(dq.mean(0)) + list(np.abs(dq).mean(0)) + list(dq.std(0))
        outer = ring_feats(Dn[-1], m, fan); F.append(geom + strain + hf + outer); wc = np.asarray(cavity_wedge_features(D, wedge)); traj.append(np.concatenate([sf, wc], -1).astype(np.float32))
        if names is None:
            names = ["geom_cav_ratio", "geom_wall_ratio"] + [f"geom_cav_{s}" for s in ("mean", "std", "min", "max")] + [f"geom_wall_{s}" for s in ("mean", "std", "min", "max")] + [f"strain_c{c}_{s}" for c in range(3) for s in ("mean", "std", "min", "max")] \
                + [f"heads_dq_mean{k}" for k in range(4)] + [f"heads_dqabs{k}" for k in range(4)] + [f"heads_dqstd{k}" for k in range(4)] + [f"outer_r{r}_{s}" for r in (1, 2, 3) for s in ("J", "mag", "dx", "dy", "curl", "magstd")]
        if i % 100 == 0:
            print(i, n, flush=True)
    np.savez(f"data/cache/acdc_feats{TAG}_{split}.npz", X=np.array(F, np.float32), traj=np.stack(traj), names=np.array(names), patient=z["patient"], group=z["group"], ef=z["ef"], zrel=z["zrel"]); print("saved", np.array(F).shape)


if __name__ == "__main__":
    main(sys.argv[1])
