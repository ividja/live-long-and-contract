"""Pack the released models of one source dataset (CAMUS or ACDC, seed 0) into one file for inference/ and the model hub:
the learned tracker and the U-Net trained on normal ED outlines of the main run, a shared Penrose-Noether circuit trained here on the same normal training windows
(recipe of scripts/seed_run.py: 300 windows, 1,500 steps, seed 0; the paper runs did not save the circuit), and statistics of the normal training hearts
(circuit peak break per wedge, optical-flow area change, deviation-score Gaussian). No image or outline of any heart is stored.
Then scores the bundle on the official test split of the same dataset (and, for CAMUS, zero-shot on HMC-QU) for the model card.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.export_release_models camus|acdc  -> release_models/{ds}/llc_{ds}.pt, metrics.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score as AU

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.core import Bundle, circuit_breaks, circuit_inputs, deviation_features, flow_area_ratio, track, train_circuit  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402

ds = sys.argv[1]; assert ds in ("camus", "acdc"); DEV = "cuda" if torch.cuda.is_available() else "cpu"; view = "a4c" if ds == "camus" else "sax"
OUT = Path(f"release_models/{ds}"); OUT.mkdir(parents=True, exist_ok=True)
f = OUT / f"llc_{ds}.pt"
if not f.exists():  # train and pack once; later runs only re-check the saved bundle
    cfg = yaml.safe_load(open(f"runs/tk32_{ds}/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).to(DEV); trk.load_state_dict(torch.load(f"runs/tk32_{ds}/model.pt", map_location=DEV)); trk.eval()
    ck = torch.load(f"runs/segED_{ds}_v2/model.pt", map_location=DEV)

    # normal training windows of the source (TPN_NORMALS_ONLY=1)
    cyc, ed, ef, pat = get(ds, "train"); assert (ef >= 50).all(), "run with TPN_NORMALS_ONLY=1"
    ok = [i for i in range(len(ed)) if ed[i].sum() >= 50]; idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:300]
    feats = {i: track(trk, cyc[i], DEV) for i in ok}
    Xtr = torch.stack([circuit_inputs(*feats[i], ed[i].astype(bool), view).half().cpu() for i in idx]); circ = train_circuit(Xtr, seed=0, device=DEV)
    B = np.stack([circuit_breaks(circ, Xtr[j].to(DEV)) for j in range(min(200, len(Xtr)))]); Bp = B.max(-1)
    V = np.stack([deviation_features(*feats[i], ed[i].astype(bool)) for i in ok])
    if view == "sax":  # cine MRI: features averaged over the slices of a patient, as in the paper
        V = pd.DataFrame(V).assign(p=np.asarray(pat)[ok]).groupby("p").mean().values
    V = V[np.isfinite(V).all(1)]
    mu, sd = V.mean(0), V.std(0) + 1e-9; C = np.cov(((V - mu) / sd).T) * 0.7 + 0.3 * np.eye(2); Z = (V - mu) / sd; dn = np.sqrt(np.einsum("ij,ij->i", Z @ np.linalg.inv(C), Z))
    FA = np.array([1 - flow_area_ratio(cyc[i], ed[i].astype(bool)) for i in ok])
    stats = dict(peak_mu=Bp.mean(0), peak_sd=Bp.std(0) + 1e-6, dev_mu=mu, dev_sd=sd, dev_cov=C, dev_q95=np.array([np.percentile(dn, 95)]), flow_area_change=np.sort(FA))
    meta = dict(name=f"live-long-and-contract-{ds}", source=ds, view=view, seed=0, n_normal_windows=len(ok), n_circuit_windows=len(idx), tracker_base=cfg["base"], tracker_depth=cfg["depth"],
                unet_base=ck["base"], unet_depth=ck["depth"], ring_width=7, deviation_level="patient (slices averaged)" if view == "sax" else "window", window_frames=25, size=112, license="CC BY-NC-SA 4.0 (inherits the training-data licence)")
    torch.save(dict(meta=meta, tracker=trk.state_dict(), unet=ck["state"], circuit=circ.state_dict(), stats={k: torch.tensor(np.asarray(v, np.float64)) for k, v in stats.items()}), f)
    print("saved", f, round(f.stat().st_size / 1e6, 1), "MB", flush=True)


# check the saved bundle on the official test split of the same dataset (human ED outline, as in the paper)
bd = Bundle(f, DEV); cy, em, efv, grp = get(ds, "test"); rows = []
for i in range(len(cy)):
    if em[i].sum() < 50:
        continue
    s = bd.score(cy[i], em[i].astype(bool)); rows.append(dict(ef=float(efv[i]), g=str(grp[i]), flow=s["deficit"], circuit=float(s["wedge_z"].mean()), dev=s["deviation"]))
df = pd.DataFrame(rows)
if ds == "acdc":  # per patient (slices averaged), as in the paper
    df = df.groupby("g").mean(numeric_only=True)
k = (df.ef < 40) | (df.ef >= 50); m = {"test_auroc_EF<40_vs_>=50": {c: round(float(AU(df.ef[k] < 40, df[c][k])), 3) for c in ("flow", "circuit", "dev")}, "n_test": int(k.sum())}
if ds == "acdc":  # deviation score per diagnostic group against normal patients
    z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); keep = [e.sum() >= 50 for e in em]  # get() returns patient ids as group; diagnostic groups from the cache
    pats = np.asarray(grp)[keep]; dg = np.asarray(z["group"]).astype(str)[keep]; P = []
    for pid in np.unique(pats):
        sel = [i for i in range(len(cy)) if em[i].sum() >= 50 and grp[i] == pid]; P.append(dict(g=dg[pats == pid][0], dev=bd.score_patient([cy[i] for i in sel], [em[i].astype(bool) for i in sel])["deviation"]))
    P = pd.DataFrame(P)
    m["test_auroc_deviation_vs_NOR"] = {gr: round(float(AU(P.g[P.g.isin([gr, "NOR"])] == gr, P.dev[P.g.isin([gr, "NOR"])])), 3) for gr in ("HCM", "DCM", "MINF", "RV")}
if ds == "camus":  # zero-shot regional localisation on HMC-QU (same windows, wedges and label order as the paper)
    W = np.load("data/cache/hmcqu_windows.npz"); fq = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); L = fq["labels"][fq["ok"]]; cent = fq["cent"][fq["ok"]]; n = len(L); A = np.zeros((n, 6), int)
    for r in range(n):
        cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
        if len(right) != 3 or len(left) != 3:
            right, left = np.arange(3, 6), np.arange(0, 3)
        y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
    R = np.take_along_axis(np.stack([bd.score(W["win"][i], W["ed"][i].astype(bool))["wedge_z"] for i in range(n)]), A, 1)
    m["hmcqu_regional_auroc_zero_shot"] = round(float(AU(L.ravel(), (R - R.mean(1, keepdims=True)).ravel())), 3)
json.dump(dict(meta=bd.meta, metrics=m), open(OUT / "metrics.json", "w"), indent=1); print(json.dumps(m, indent=1))
