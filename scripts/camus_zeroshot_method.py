"""Our FROZEN EchoNet-trained method (tracker trk6_s0, segmentation net seg_b1big, cavity heads lna_shared_cavity_s0-2, circuits circ_adultW_shared_s0-2, reference
multibeat_ref) run zero-shot on CAMUS A4C (450 TRAIN+VAL patients; TEST split untouched). Same window recipe as scripts/test_auto.py, single ED->ES window.
Scores with the PREDICTED ED outline (seg_b1big, largest component) and the HUMAN ED outline. Output: reports/camus/zeroshot_method.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_cv import load_all, seg_masks, window  # noqa: E402
from scripts.multibeat_eval import circuit_scores  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402

D = load_all(); ref = np.load("data/cache/multibeat_ref.npz"); mu, sd = ref["brk"].mean(0), ref["brk"].std(0) + 1e-6
trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/trk6_s0/model.pt")); trk.eval()
b, d = (int(v) for v in Path("runs/seg_b1big/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b, depth=d).cuda(); seg.load_state_dict(torch.load("runs/seg_b1big/model.pt")); seg.eval()
heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lna_shared_cavity_s{s}/model.pt")); h.eval(); heads.append(h)
pm = seg_masks(seg, D["cycle"]); out = dict(name=D["names"], ef=D["ef"], quality=D["quality"])
for tag in ("pred", "hum"):
    feats, hs, cav = [], [], []
    for i in range(len(D["ef"])):
        mask = pm[i, 0] if tag == "pred" else D["ed"][i]
        if mask.sum() < 200:
            feats.append(np.zeros((6, 25, 4), np.float32)); hs.append(np.nan); cav.append(np.nan); continue
        Fe, brk, c = window(trk, heads, D["cycle"][i], mask); feats.append(Fe); cav.append(c); hs.append(np.mean([-((brk[s] - mu[s]) / sd[s]).mean() for s in range(3)]))
        if i % 50 == 0:
            print(tag, i, flush=True)
    circ = circuit_scores(np.stack(feats)); circ[np.isnan(hs)] = np.nan
    out[f"heads_{tag}"], out[f"circuits_{tag}"], out[f"cavity_ratio_{tag}"] = np.array(hs), circ, np.array(cav)
pd.DataFrame(out).to_csv("reports/camus/zeroshot_method.csv", index=False); print("done")
