"""Inference cost of our label-free pipeline per video (25 frames, 112 x 112): tracker, per-video refinement (100 optimiser steps incl. backward), 3 Noether heads, 3 Penrose circuits; plus the Boolean operation counts. Run: TPN_ALLOW_TEST=1 python -m scripts.cost_ours"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part, refined, tracker_of  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

z = np.load("data/cache/camus_test_4ch.npz", allow_pickle=True); cyc, m = z["cycle"][0].astype(np.float32), z["ed"][0]; print("window", cyc.shape)
trk = tracker_of("adult"); x = torch.from_numpy(cyc).cuda()


def measure(fn, reps=5):
    with FlopCounterMode(display=False) as fc:
        fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t)
    return fc.get_total_flops() / 2e9, sorted(ts)[len(ts) // 2] * 1e3


with torch.no_grad():
    g_trk, t_trk = measure(lambda: chain_fields(predict_fields(trk, x)))
g_ref, t_ref = measure(lambda: refined(trk, cyc, m)); g_ref -= g_trk; t_ref = max(t_ref - t_trk, 0)
heads = LocalHeads("shared", 6, 4).cuda().eval(); xs = torch.randn(1, 6, 25, 112, 112).cuda()
with torch.no_grad():
    g_h, t_h = measure(lambda: heads(xs)); g_h *= 3; t_h *= 3
    ck = torch.load("runs/lf_adult_circ.pt", weights_only=False); sdict = ck["circuits"][0][0]; c = make_model("shared", 6, f=4).cuda().eval(); c.load_state_dict(sdict); F = torch.randn(1, 6, 25, 4).cuda(); g_c, t_c = measure(lambda: c(F)); g_c *= 3; t_c *= 3
ph = sum(p.numel() for p in heads.parameters()); pt = sum(p.numel() for p in trk.parameters()); pc = sum(p.numel() for p in c.parameters())
print(f"tracker params {pt/1e6:.3f}M, heads params {ph/1e3:.1f}k (x3 heads), circuit params {pc/1e3:.1f}k (x3)")
print(f"GMACs/video: tracker {g_trk:.2f}  refinement(100 steps, fwd+bwd) {g_ref:.2f}  heads(3) {g_h:.2f}  circuits(3) {g_c:.4f}  total {g_trk+g_ref+g_h+g_c:.2f}")
print(f"latency ms: tracker {t_trk:.0f} refinement {t_ref:.0f} heads {t_h:.0f} circuits {t_c:.0f} total {t_trk+t_ref+t_h+t_c:.0f}")
# conv-stack-only MACs of one head (the hybrid keeps these floating): total heads minus the final Linear (64 x 4 per segment-frame)
lin = 64 * 4 * 6 * 25 * 3 / 1e9; print(f"hybrid head: floating conv stack {g_h-lin:.3f} GMACs, replaced Linear read-out {lin*1e3:.2f} MMACs")
N, tk, SF = 4096, 6, 6 * 25
print(f"Boolean heads read-out: NAND evals {N*tk*SF*3/1e6:.2f}M (x2 switch reads), thermometer comparators {2048*SF*3/1e6:.2f}M per video")
print(f"Boolean circuits (pure): NAND evals {256*4*25*6*3/1e6:.2f}M, comparators {32*25*6*3/1e3:.1f}k per video; float circuits {g_c*1e3:.2f} MMACs")
