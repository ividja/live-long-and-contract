"""Idea 3 evaluation: least-change rule (existing shared heads ln_shared_s0-2) on (a) the original BLENDED lesions with real reference normals (reproduces the dev numbers), (b) FIELD-LEVEL lesions with RE-RENDERED reference normals
(artifact-free comparison), (c) field-level lesions with real reference normals (shows the cost of a rendering mismatch). Pooled and per-severity top-1 (chance 1/6) and lesion-vs-others AUC. Output reports/improve2/idea3_field_lesions.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import CFG, qtraj, setup  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402

va, tr = load(CFG, "VAL", 500), load(CFG, "TRAIN", 3100); fr = dict(np.load("data/cache/fields_psax_refnormals.npz")); rr = dict(np.load("data/cache/refnormals_psax_rendered.npz"))
bl = dict(np.load("data/cache/lesions_psax.npz")); fl = dict(np.load("data/cache/lesions_psax_fieldlevel.npz")); ri = fr["idx"]; segs_r = setup(tr, ri); segs_l = setup(va, bl["source"]); true_s, alpha = bl["sector"], bl["alpha"]; n = len(true_s)
assert (fl["sector"] == true_s).all()
hit = lambda sc: (sc.argmax(1) == true_s).astype(float)
auc = lambda sc: np.array([(sc[i, true_s[i]] > np.delete(sc[i], true_s[i])).mean() + 0.5 * (sc[i, true_s[i]] == np.delete(sc[i], true_s[i])).mean() for i in range(n)])
brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1).mean(2)
setups = {"(a) blended lesions, real reference": (bl["cycles"], bl["fields"], None), "(b) field-level lesions, re-rendered reference": (fl["cycles"], fl["fields"], rr), "(c) field-level lesions, real reference": (fl["cycles"], fl["fields"], None)}
res = {k: [] for k in setups}
for seed in range(3):
    heads = LocalHeads("shared", 6, 4).cuda(); heads.load_state_dict(torch.load(f"runs/ln_shared_s{seed}/model.pt")); heads.eval()
    Q_real = np.stack([qtraj(heads, tr["cycle"][i], segs_r[k][0], fr["fields"][k]) for k, i in enumerate(ri)]); Q_rend = np.stack([qtraj(heads, rr["cycles"][k], segs_r[k][0], rr["fields"][k]) for k in range(len(ri))])
    for name, (cyc, fld, ref) in setups.items():
        Ql = np.stack([qtraj(heads, cyc[k], segs_l[k][0], fld[k]) for k in range(n)]); B = brk(Q_rend if ref is not None else Q_real); mu, sd = B.mean(0), B.std(0) + 1e-6; res[name].append(-((brk(Ql) - mu) / sd))
rows = []
for name, sc_seeds in res.items():
    sc = np.mean(sc_seeds, 0); h, a = hit(sc), auc(sc); rows.append(dict(setup=name, severity="pooled", top1=float(h.mean()), top1_seed_sd=float(np.std([hit(s).mean() for s in sc_seeds])), auc=float(a.mean())))
    for al in (0.5, 0.0, -0.5):
        m = alpha == al; rows.append(dict(setup=name, severity=f"alpha={al}", top1=float(h[m].mean()), auc=float(a[m].mean())))
df = pd.DataFrame(rows); df.to_csv("reports/improve2/idea3_field_lesions.csv", index=False); pd.set_option("display.width", 200); print(df.to_string(index=False))
