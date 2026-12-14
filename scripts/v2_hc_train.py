"""Noether heads and Penrose circuits retrained on the v2 tracker (ED-outline-only penalty region, chained fields, no refinement). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.v2_hc_train SOURCE [HEAD_STEPS=3000]
Same label-free recipes as scripts.matrix_labelfree (heads: conservation / sensitivity losses on frames x tracked wedge footprints, 3 seeds; circuits: autoencoders of the 6 x 25 x 4 segment feature trajectories, 3 circuits oriented by the tracked cavity shrinkage; reference statistics of the head break from 500 windows), NORMAL hearts only, but with the v2 tracker runs/{TRACKER[SOURCE]} and chained fields instead of the old tracker + 100-step refinement.
Output runs/v2_{SOURCE}_heads_s{0,1,2}/model.pt and runs/v2_{SOURCE}_circ.pt (same format as runs/lf_{SOURCE}_circ.pt: circuits, mu, sd)."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import train_circuits  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_labelfree import part, train_heads  # noqa: E402
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.metrics.segfeatures import cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402
from scripts.train_baseline import band_masks  # noqa: E402

TRACKER = {"adult": "b32d4_edonly_s4000", "ped_a4c": "tk32_ped_a4c", "camus": "tk32_camus", "ped_psax": "tk32_ped_psax", "acdc": "tk32_acdc"}; src = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in TRACKER else "adult"; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 3000; fam = FAMILY[src]; P = part(fam)


def tracker_v2(s):
    cfg = yaml.safe_load(open(f"runs/{TRACKER[s]}/config.yaml")); m = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); m.load_state_dict(torch.load(f"runs/{TRACKER[s]}/model.pt")); return m.eval()


def window_chain(trk, heads, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).cuda(); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(trk, x))
    sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)
    Q = [qtraj(h, cyc.astype(np.float32), wedge, D.cpu().numpy()) for h in heads]; brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in Q]); return F, brk, float(warp(e, D[-1:]).sum() / e.sum())


if __name__ == "__main__":
    trk = tracker_v2(src); cyc, ed, ef, key = get(src, "train"); assert (ef >= 50).all(), "non-normal heart in the label-free training set"; heads = []
    for s in range(3):
        p = Path(f"runs/v2_{src}_heads_s{s}/model.pt")
        if not p.exists():
            h = train_heads(trk, cyc, ed, fam, s, steps=STEPS); p.parent.mkdir(parents=True, exist_ok=True); torch.save(h.state_dict(), p)
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(p)); heads.append(h.eval())
    sub = np.random.default_rng(0).permutation(len(ed))[:800]; Fs, Bs, Cs, Ks = [], [], [], []
    for i in sub:
        if ed[i].sum() < 50:
            continue
        F, brk, r = window_chain(trk, heads, cyc[i], ed[i]); Fs.append(F); Bs.append(brk); Cs.append(r); Ks.append(key[i])
    Fs, Bs, Cs = np.stack(Fs), np.stack(Bs), np.array(Cs); circuits = train_circuits(Fs, Cs, np.array(Ks)); ref = np.random.default_rng(0).permutation(len(Bs))[:500]; mu, sd = Bs[ref].mean(0), Bs[ref].std(0) + 1e-6
    torch.save(dict(circuits=[(m.state_dict(), std, qmu, qsd, w, sign) for m, std, qmu, qsd, w, sign in circuits], mu=mu, sd=sd), f"runs/v2_{src}_circ.pt"); print("trained", src, len(Fs), flush=True)
