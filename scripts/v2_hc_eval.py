"""Per-window scores of the v2 Noether heads and Penrose circuits (retrained on the v2 tracker, scripts.v2_hc_train). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.v2_hc_eval SOURCE [val|test]
For every target (test) or adult VAL (val, SOURCE adult): chained v2-tracker fields, the target's human ED outline and segment partition, heads score (minus the mean z of the break vs the source's normal reference), circuit score (oriented principal-axis score, 3 circuits averaged), tracked fractional area change.
Output reports/phase3/v2hc/{SOURCE}_{TARGET|adultVAL}.npz (heads, circ, fac, ef, group) and the single-component AUROCs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s3_tpn import circ_score  # noqa: E402
from scripts.matrix_ours import FAMILY, ROOT, get  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from scripts.v2_hc_train import part, tracker_v2, window_chain  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

src = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"; trk = tracker_v2(src); heads = []
for s in range(3):
    h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_{src}_heads_s{s}/model.pt")); heads.append(h.eval())
ck = torch.load(f"runs/v2_{src}_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]; circuits = []
for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
    m = make_model("shared", 6, f=4).cuda(); m.load_state_dict(sdict); circuits.append((m.eval(), std, qmu, qsd, w, sign))
Path("reports/phase3/v2hc").mkdir(parents=True, exist_ok=True); import scripts.v2_hc_train as T  # noqa: E402
for tgt in (["adultVAL"] if split == "val" else ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]):
    if tgt == "adultVAL":
        d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef, grp, fam = d["cycle"], d["ed"], d["ef"].astype(float), np.arange(len(d["ef"])).astype(str), "a4c"
    else:
        cy, em, ef, grp = get(tgt, "test"); fam = FAMILY[tgt]
    T.P = part(fam); n = len(em); Fs = np.zeros((n, 6, 25, 4), np.float32); H = np.full(n, np.nan); R = np.full(n, np.nan)
    for i in range(n):
        if em[i].sum() < 50:
            continue
        F, brk, r = window_chain(trk, heads, cy[i], em[i]); Fs[i] = F; R[i] = r; H[i] = np.mean([-((brk[s] - mu[s]) / sd[s]).mean() for s in range(3)])
    C = circ_score(circuits, Fs); C[np.isnan(H)] = np.nan; np.savez(f"reports/phase3/v2hc/{src}_{tgt}.npz", heads=H, circ=C, fac=R, ef=ef, group=np.asarray(grp).astype(str)); out = {"source": src, "target": tgt}
    for nm, s_ in (("heads", H), ("circuits", C), ("area", -(1 - R))):
        ok = ~np.isnan(s_); df = pd.DataFrame(dict(s=s_[ok], ef=ef[ok], g=np.asarray(grp)[ok]))
        if tgt == "acdc":
            df = df.groupby("g").mean()
        k = (df.ef < 40) | (df.ef >= 50); out[nm] = round(float(roc_auc_score(df.ef[k] < 40, df.s[k])), 3)
    print(out, flush=True)
