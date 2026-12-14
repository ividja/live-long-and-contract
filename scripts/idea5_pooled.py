"""Idea 5: heads + circuits trained on POOLED data (EchoNet adult 2,500 + EchoNet-Pediatric A4C 2,100 TRAIN videos) vs EchoNet-only (same code, 2,500 videos), both scored zero-shot on the 450 CAMUS TRAIN+VAL patients with the
frozen tracker trk6_s0 / segmentation net seg_b1big windows cached by scripts/camus_datasize.py (predicted outline, 302 patients for EF<40 vs >=50). Pediatric TRAIN fields/features: trk6_s0 chain + refinement, human ED outline.
Usage: python -m scripts.idea5_pooled prep | run. Output reports/improve2/idea5_pooled.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_cv import load_all, train_heads  # noqa: E402
from scripts.camus_datasize import CACHE, brk_of  # noqa: E402
from scripts.improve_s3_tpn import circ_score, train_circuits  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

PED = "data/cache/idea5_ped_a4c_train.npz"


def prep():
    if os.path.exists(PED):
        return
    cfg = {"dataset": "ped_a4c", "data_seed": 0, "data_root": ""}; tr = load(cfg, "TRAIN", 2100); trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/trk6_s0/model.pt")); trk.eval(); bands = band_masks(tr["ed"], 7); Fs, Ds, cav = [], [], []
    for i in range(len(tr["ef"])):
        x = torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(bands[i])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0); m = tr["ed"][i]; sg, U, V = a4c_segments(m, bands[i]); wedge = a4c_segments(m, m.astype(np.float32))[0]
        Fs.append(np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32)); Ds.append(D.cpu().numpy().astype(np.float16)); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); cav.append(float(warp(e, D[-1:]).sum() / e.sum()))
        if i % 200 == 0:
            print(i, len(tr["ef"]), flush=True)
    np.savez(PED, cycle=tr["cycle"], ed=tr["ed"], fields=np.stack(Ds), feats=np.stack(Fs), cav=np.array(cav), key=tr["patient"] if "patient" in tr else tr["names"])


def arm(name, cyc, ed, fields, feats, key, cav_last, C, ef, rng):
    tracker = RegUNet(base=16, depth=3).cuda(); tracker.load_state_dict(torch.load("runs/trk6_s0/model.pt")); tracker.eval()
    heads = [train_heads(tracker, cyc, ed, s) for s in range(3)]; sub = np.random.default_rng(0).permutation(len(cyc))[:500]
    BA = np.stack([brk_of(heads, cyc[i].astype(np.float32), ed[i], fields[i].astype(np.float32)) for i in sub]); mu, sd = BA.mean(0), BA.std(0) + 1e-6; circuits = train_circuits(feats, cav_last, key)
    cyc_c = load_all()["cycle"]; hs = np.array([np.mean([-((brk_of(heads, cyc_c[i].astype(np.float32), C["mask"][i], C["D"][i].astype(np.float32))[s] - mu[s]) / sd[s]).mean() for s in range(3)]) for i in range(len(ef))]); cs = circ_score(circuits, C["F"])
    z = lambda a: (a - a.mean()) / a.std(); keep = (ef < 40) | (ef >= 50); y = ef < 40; ii = np.nonzero(keep)[0]; row = dict(training=name)
    for nm, s in (("heads", hs), ("circuits", cs), ("fused", z(hs) + z(cs))):
        bs = [roc_auc_score(y[j], s[j]) for j in (rng.choice(ii, len(ii)) for _ in range(500)) if y[j].min() != y[j].max()]; row[nm] = round(roc_auc_score(y[keep], s[keep]), 3); row[nm + "_lo"] = round(np.percentile(bs, 2.5), 3); row[nm + "_hi"] = round(np.percentile(bs, 97.5), 3)
    np.save(f"data/cache/idea5_{name}_fused.npy", z(hs) + z(cs)); return row


def run():
    P = dict(np.load(PED, allow_pickle=True)); E = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500); FL = dict(np.load("data/cache/fields_adult_train.npz")); FE = dict(np.load("data/cache/feats_adultW_train.npz", allow_pickle=True))
    C = dict(np.load(CACHE, allow_pickle=True)); ef = C["ef"]; rng = np.random.default_rng(0); rows = []
    rows.append(arm("echonet_only", E["cycle"], E["ed"], FL["fields"], FE["feats"], FE["key"], FE["cav"][:, -1], C, ef, rng))
    pooled = lambda a, b: np.concatenate([a, b])
    rows.append(arm("pooled_adult_ped", pooled(E["cycle"], P["cycle"]), pooled(E["ed"], P["ed"]), pooled(FL["fields"], P["fields"]), pooled(FE["feats"], P["feats"]), pooled(FE["key"].astype(str), np.array(P["key"]).astype(str)),
                    pooled(FE["cav"][:, -1], P["cav"]), C, ef, rng))
    df = pd.DataFrame(rows); df.to_csv("reports/improve2/idea5_pooled.csv", index=False); print(df.to_string(index=False))


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]]()
