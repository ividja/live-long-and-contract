"""Cache refined ED-anchored displacement fields (float16) for later local-head scoring. Usage:
  python -m scripts.cache_fields TRACKER DATASET SPLIT N TAG NORMALS_ONLY MAX_VIDEOS
Refinement settings as in p2_features (100 steps/level, smoothness 0.5, ED-only wall ring penalty 20, fold penalty 100)."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402


def main(run, dataset, split, n, tag, normals_only, max_videos):
    cfg = yaml.safe_load(open(f"runs/{run}/config.yaml"))
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); model.load_state_dict(torch.load(f"runs/{run}/model.pt")); model.eval()
    data = load({"dataset": dataset, "data_seed": 0, "data_root": cfg["data_root"]}, split, int(n))
    idx = np.nonzero(data["ef"] >= 50)[0] if int(normals_only) else np.arange(len(data["ef"]))
    idx = idx[:int(max_videos)]; bands = band_masks(data["ed"], cfg["band_k"]); out = []
    for i in idx:
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(model, cyc))
        D = refine(cyc, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
        out.append(D.cpu().numpy().astype(np.float16))
    np.savez(f"data/cache/fields_{tag}.npz", fields=np.stack(out), idx=idx, ef=data["ef"][idx])
    print(tag, np.stack(out).shape)


if __name__ == "__main__":
    main(*sys.argv[1:8])
