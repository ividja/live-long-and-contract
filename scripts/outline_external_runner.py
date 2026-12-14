"""Run BiomedParse v2 (isolated env external/bp) on the exported ED frames; the prompt names the structure only, the given outline is never used.
Usage: cd external/BiomedParse && ../bp/bin/python scripts/outline_external_runner.py FRAMES.npz OUT.npz PROMPT"""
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

frames = np.load(sys.argv[1])["frames"]; prompt = sys.argv[3] if len(sys.argv) > 3 else "left ventricle"
GlobalHydra.instance().clear(); hydra.initialize_config_dir(config_dir=str(EXT / "BiomedParse/configs/model"), job_name="outline")
model = hydra.utils.instantiate(compose(config_name="biomedparse_3D"), _convert_="object"); model.load_pretrained(str(EXT / "biomedparse_v2.ckpt")); model = model.cuda().eval()
out = []; ex = []
for k, fr in enumerate(frames):
    vol = np.repeat(fr[None], 3, 0)  # one frame, repeated as a 3-slice stack (single-frame input)
    imgs, pad_width, padded_size, valid_axis = process_input(vol, 512)
    with torch.no_grad():
        o = model({"image": imgs.cuda().int().unsqueeze(0), "text": [prompt]}, mode="eval", slice_batch_size=3)
    mp = F.interpolate(o["predictions"]["pred_gmasks"], size=(512, 512), mode="bicubic", align_corners=False, antialias=True)
    mp = postprocess(mp, o["predictions"]["object_existence"]); mp = merge_multiclass_masks(mp, [1]); mp = process_output(mp, pad_width, padded_size, valid_axis)
    m = (np.asarray(mp.cpu() if hasattr(mp, "cpu") else mp)[1] > 0); out.append(m); ex.append(float(o["predictions"]["object_existence"].sigmoid().mean()))
    if k % 50 == 0: print(k, m.sum(), flush=True)
np.savez(sys.argv[2], masks=np.stack(out), existence=np.array(ex))
