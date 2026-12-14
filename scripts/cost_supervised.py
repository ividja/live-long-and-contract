"""Inference cost of the supervised baseline (R(2+1)D-18, 25 frames x 112 x 112, batch 1). Run in the isolated venv: python -I scripts/cost_supervised.py"""
import time

import torch
import torchvision
from torch.utils.flop_counter import FlopCounterMode

m = torchvision.models.video.r2plus1d_18(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 1); m = m.cuda().eval(); x = torch.randn(1, 3, 25, 112, 112).cuda()
with torch.no_grad(), FlopCounterMode(display=False) as fc:
    m(x)
fl = fc.get_total_flops(); ts = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for i in range(30):
        torch.cuda.synchronize(); t = time.time(); m(x); torch.cuda.synchronize(); ts.append(time.time() - t)
print(f"supervised params {sum(p.numel() for p in m.parameters())/1e6:.2f}M  GMACs/video {fl/2e9:.1f}  latency_ms median {sorted(ts[5:])[len(ts[5:])//2]*1e3:.1f}  (fp16, shared GPU)")
