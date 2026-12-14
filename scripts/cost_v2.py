"""Inference cost of method v2 per video (25 frames x 112 x 112): tracker (b32d4, 24 frame pairs), ED-trained segmenter (base 48, depth 4; all 25 frames, or only 2 frames), Noether heads (3, floating), plus parameters and latency (shared GPU, indicative). Run: python -m scripts.cost_v2 -> reports/phase3/cost_v2.json"""
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402


def meas(fn, reps=5):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    ts = []
    with torch.no_grad():
        for _ in range(reps):
            torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t)
    return fc.get_total_flops() / 2e9, sorted(ts)[len(ts) // 2] * 1e3


cfg = yaml.safe_load(open("runs/b32d4_edonly_s4000/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda().eval(); ck = torch.load("runs/segED_adult_b48e40_c50/model.pt"); seg = SegUNet(in_ch=1, base=ck["base"], depth=ck["depth"]).cuda().eval(); heads = LocalHeads("shared", 6, 4).cuda().eval()
x = torch.randn(25, 1, 112, 112).cuda(); pairs = torch.randn(24, 2, 112, 112).cuda(); hx = torch.randn(1, 6, 25, 112, 112).cuda(); res = {}
res["tracker (24 pairs)"] = meas(lambda: trk(pairs)); res["segmenter, 25 frames"] = meas(lambda: seg(x)); res["segmenter, ED + ES frames only"] = meas(lambda: seg(x[:2])); g, t = meas(lambda: heads(hx)); res["Noether heads (3, floating)"] = (3 * g, 3 * t)
P = lambda m: sum(p.numel() for p in m.parameters()) / 1e6; res["params_M"] = dict(tracker=round(P(trk), 3), segmenter=round(P(seg), 3), heads_3=round(3 * P(heads), 3)); res = {k: ([round(v[0], 3), round(v[1], 1)] if isinstance(v, tuple) else v) for k, v in res.items()}; print(json.dumps(res, indent=1)); json.dump(res, open("reports/phase3/cost_v2.json", "w"), indent=1)
