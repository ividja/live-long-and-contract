"""Step B: SAM (ViT-B, natural-image training, no echo labels) refines the motion-gated outlines of the training cycles at ED and ES, prompts taken from
the gated outline exactly as in scripts/sam_outline.py. Run in the isolated environment:
  python -I scripts/sam_refine_masks.py CHECKPOINT N   -> data/cache/sam_train_N.npz (ed, es)"""
import sys
from pathlib import Path

import numpy as np
from segment_anything import SamPredictor, sam_model_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sam_outline import sam_mask  # noqa: E402

if __name__ == "__main__":
    ck, n = sys.argv[1], int(sys.argv[2]); z = np.load("data/cache/echonet_TRAIN_2500_s0.npz", allow_pickle=True); cyc = z["cycle"]; g = dict(np.load(f"data/cache/gated_train_{n}.npz"))  # arrays loaded once
    sam = sam_model_registry["vit_b"](checkpoint=ck).cuda(); pred = SamPredictor(sam); ed, es = [], []
    for i in range(n):
        out = []
        for t, key in ((0, "ed"), (-1, "es")):
            prior = g[key][i]
            out.append(sam_mask(pred, cyc[i][t].astype(np.float32), prior)[1] if prior.sum() >= 150 else prior)
        ed.append(out[0]); es.append(out[1])
        if i % 250 == 0:
            print(i, n, flush=True)
    np.savez(f"data/cache/sam_train_{n}.npz", ed=np.stack(ed), es=np.stack(es)); print("saved", n)
