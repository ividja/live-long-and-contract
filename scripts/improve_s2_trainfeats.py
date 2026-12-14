"""Features of the 2,500 cached adult TRAIN cycles (labelled ED->ES windows, human ED outline) from a direct ED-anchored tracker, for training readouts / heads / circuits.
Usage: python -m scripts.improve_s2_trainfeats TRACKER   -> data/cache/s2train_TRACKER.npz: feats (N,6,25,4), cav (N,25) tracked cavity-area ratio per frame, ef, key."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

trk = sys.argv[1]; cfgp = Path(f"runs/{trk}/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); model = RegUNet(base=bb, depth=dd).cuda(); model.load_state_dict(torch.load(f"runs/{trk}/model.pt")); model.eval()
tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500); bands = band_masks(tr["ed"], 7); F, C = [], []
for i in range(len(tr["ef"])):
    x = torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda(); D = direct_fields(model, x); m = tr["ed"][i]; sg, U, V = a4c_segments(m, bands[i]); wedge = a4c_segments(m, m.astype(np.float32))[0]
    F.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda().expand(len(D), -1, -1, -1)
    C.append((warp(e, D).sum((1, 2, 3)) / e[0].sum()).cpu().numpy())
np.savez(f"data/cache/s2train_{trk}.npz", feats=np.stack(F), cav=np.stack(C), ef=tr["ef"], key=tr["names"]); print("done", np.stack(F).shape, float(np.abs(np.stack(F)).max()))
