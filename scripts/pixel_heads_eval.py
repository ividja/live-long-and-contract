"""DEV evaluation of PIXEL-WISE heads (fully convolutional map, regions formed afterwards) on the artifact-free synthetic PSAX lesions (field-level lesions, re-rendered reference normals = setting (b) of scripts/field_lesion_eval.py).
Usage: python -m scripts.pixel_heads_eval N_EVAL RUN_PATTERN   e.g.  python -m scripts.pixel_heads_eval 6 "runs/pixel24_s{}"  (evaluation partition N_EVAL, any multiple of 6)
The fine sectors (N, angular, sector 0 starts at 0 like the 6 coarse ones) are grouped into the 6 lesion sectors afterwards (N/6 fine sectors per coarse one): mean z-score and 'upper' (mean of the larger half of the group).
Reports top-1 (chance 1/6) and lesion-vs-other-sectors AUROC pooled and per severity. Never touches HMC-QU or any test split. Output reports/improve2/pixel_heads_dev.csv (appended)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import CFG  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.metrics.segfeatures import ring_segments  # noqa: E402
from src.models.local_noether import sector_footprints  # noqa: E402
from src.models.pixel_noether import PixelHead, region_quantities  # noqa: E402

N, pat = int(sys.argv[1]), sys.argv[2]; G = N // 6
va, tr = load(CFG, "VAL", 500), load(CFG, "TRAIN", 3100); fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); rr = dict(np.load("data/cache/refnormals_psax_rendered.npz"))
bl = dict(np.load("data/cache/lesions_psax.npz")); fl = dict(np.load("data/cache/lesions_psax_fieldlevel.npz")); ri = fr["idx"]; true_s, alpha = bl["sector"], bl["alpha"]; n = len(true_s)


@torch.no_grad()
def qtraj(head, cyc, seg, D):
    x = torch.from_numpy(np.asarray(cyc, dtype=np.float32)).cuda(); foot = sector_footprints(torch.from_numpy(seg).cuda(), torch.from_numpy(np.asarray(D, dtype=np.float32)).cuda())
    return region_quantities(head(x[:, None]), foot).cpu().numpy()  # (S,T,K)


def segs(data, idx):
    bands = band_masks(data["ed"][idx], 7)
    return [ring_segments(data["ed"][i], bands[k], n=N)[0] for k, i in enumerate(idx)]


segs_r, segs_l = segs(tr, ri), segs(va, bl["source"])
brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1).mean(2)  # (videos, N)


def group(sc, how):  # sc (videos, N) -> (videos, 6)
    g = sc.reshape(len(sc), 6, G)
    return g.mean(2) if how == "mean" else np.sort(g, 2)[:, :, G // 2:].mean(2)


hit = lambda sc: (sc.argmax(1) == true_s).astype(float)
auc = lambda sc: np.array([(sc[i, true_s[i]] > np.delete(sc[i], true_s[i])).mean() + 0.5 * (sc[i, true_s[i]] == np.delete(sc[i], true_s[i])).mean() for i in range(n)])
res = {"mean": [], "upper": []}
for seed in range(3):
    heads = PixelHead(4).cuda(); heads.load_state_dict(torch.load(pat.format(seed) + "/model.pt")); heads.eval()
    Qr = np.stack([qtraj(heads, rr["cycles"][k], segs_r[k], rr["fields"][k]) for k in range(len(ri))]); Br = brk(Qr); mu, sd = Br.mean(0), Br.std(0) + 1e-6
    Ql = np.stack([qtraj(heads, fl["cycles"][k], segs_l[k], fl["fields"][k]) for k in range(n)]); z = -((brk(Ql) - mu) / sd)
    for how in res:
        res[how].append(group(z, how))
rows = []
for how, S in res.items():
    sc = np.mean(S, 0); h, a = hit(sc), auc(sc)
    rows.append(dict(N=N, agg=how, severity="pooled", top1=float(h.mean()), top1_seed_sd=float(np.std([hit(group_s).mean() for group_s in S])), auc=float(a.mean()), auc_seed_sd=float(np.std([auc(s).mean() for s in S]))))
    for al in (0.5, 0.0, -0.5):
        m = alpha == al; rows.append(dict(N=N, agg=how, severity=f"alpha={al}", top1=float(h[m].mean()), auc=float(a[m].mean())))
df = pd.DataFrame(rows); pd.set_option("display.width", 200); print(df.to_string(index=False))
out = Path("reports/improve2/pixel_heads_dev.csv"); df.to_csv(out, mode="a", header=not out.exists(), index=False)
