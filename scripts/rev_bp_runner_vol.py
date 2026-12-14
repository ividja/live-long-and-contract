"""BiomedParse v2 on every frame of each window, one call per window: the T frames of a window are passed as the slices of one volume (prompt "left ventricle"); saves the predicted LV area of every frame.
Usage: cd external/BiomedParse && PYTHONPATH=. ../bp/bin/python ../../scripts/rev_bp_runner_vol.py ALLFRAMES.npz OUT.npz"""
import sys
import numpy as np
import torch
from pathlib import Path

EXT = Path(__file__).resolve().parents[1] / "external"  # BiomedParse repository, environment and checkpoint
import torch.nn.functional as F
import hydra
from hydra import compose
from hydra.core.global_hydra import GlobalHydra
from utils import process_input, process_output
from inference import postprocess, merge_multiclass_masks

z = np.load(sys.argv[1]); T = int(z["T"]); frames = z["frames"].reshape(-1, T, *z["frames"].shape[1:]); prompt = "left ventricle"
GlobalHydra.instance().clear(); hydra.initialize_config_dir(config_dir=str(EXT / "BiomedParse/configs/model"), job_name="allframes")
model = hydra.utils.instantiate(compose(config_name="biomedparse_3D"), _convert_="object"); model.load_pretrained(str(EXT / "biomedparse_v2.ckpt")); model = model.cuda().eval()
areas = np.zeros((len(frames), T), np.int32)
for k, vol in enumerate(frames):
    imgs, pad_width, padded_size, valid_axis = process_input(vol, 512)
    with torch.no_grad():
        o = model({"image": imgs.cuda().int().unsqueeze(0), "text": [prompt]}, mode="eval", slice_batch_size=5)
    mp = F.interpolate(o["predictions"]["pred_gmasks"], size=(512, 512), mode="bicubic", align_corners=False, antialias=True)
    mp = postprocess(mp, o["predictions"]["object_existence"]); mp = merge_multiclass_masks(mp, [1]); mp = process_output(mp, pad_width, padded_size, valid_axis)
    m = np.asarray(mp.cpu() if hasattr(mp, "cpu") else mp) > 0; areas[k] = m.reshape(T, -1).sum(1)
    if k % 50 == 0: print(k, areas[k][:5], flush=True)
np.savez(sys.argv[2], areas=areas)
