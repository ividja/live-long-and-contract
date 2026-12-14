"""Is the weaker CAMUS-trained result a training-set-size effect? Heads + circuits + reference statistics are retrained on random EchoNet-Dynamic TRAIN subsets of n videos
(tracker trk6_s0 and segmentation net seg_b1big stay FROZEN, so only the learned parts' training size changes) and scored on CAMUS (450 TRAIN+VAL patients, predicted ED outline,
test split untouched). Usage: python -m scripts.camus_datasize cache | run N SUBSET_SEED ...   Output: reports/camus/datasize.csv (appended per arm)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_cv import load_all, seg_masks, train_heads  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.p2_circuits import DEV, STEPS, Std, patient_split, train  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

CACHE = "data/cache/camus_zs_windows.npz"; OUTCSV = "reports/camus/datasize.csv"


def cache_camus():
    if os.path.exists(CACHE):
        return
    D = load_all(); trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/trk6_s0/model.pt")); trk.eval()
    b, d = (int(v) for v in Path("runs/seg_b1big/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b, depth=d).cuda(); seg.load_state_dict(torch.load("runs/seg_b1big/model.pt")); seg.eval()
    pm = seg_masks(seg, D["cycle"])[:, 0]; Ds, Fs, cav = [], [], []
    for i in range(len(pm)):
        mask = pm[i]; band = band_masks(mask[None], 7)[0]; x = torch.from_numpy(D["cycle"][i].astype(np.float32)).cuda()
        with torch.no_grad():
            Dd = chain_fields(predict_fields(trk, x))
        Dd = refine(x, Dd, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
        sg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]
        Fs.append(np.concatenate([segment_features(Dd, sg, U, V), cavity_wedge_features(Dd, wedge)], -1).astype(np.float32)); Ds.append(Dd.cpu().numpy().astype(np.float16))
        e = torch.from_numpy(mask.astype(np.float32))[None, None].cuda(); cav.append(float(warp(e, Dd[-1:]).sum() / e.sum()))
    np.savez(CACHE, D=np.stack(Ds), F=np.stack(Fs), cav=np.array(cav), mask=pm, ef=D["ef"], quality=D["quality"], names=D["names"]); print("camus windows cached")


def brk_of(heads, cyc, mask, Dn):
    wedge = a4c_segments(mask, mask.astype(np.float32))[0]; out = []
    for h in heads:
        Q = qtraj(h, cyc, wedge, Dn); out.append(np.linalg.norm(Q[:, 1:] - Q[:, :1], axis=-1))
    return np.stack(out)


def run_arm(n, sub_seed, tr, FL, FE):
    perm = np.random.default_rng(sub_seed).permutation(len(tr["cycle"]))[:n]; perm = np.sort(perm); tracker = RegUNet(base=16, depth=3).to(DEV); tracker.load_state_dict(torch.load("runs/trk6_s0/model.pt")); tracker.eval()
    heads = [train_heads(tracker, tr["cycle"][perm], tr["ed"][perm], s) for s in range(3)]
    BA = np.stack([brk_of(heads, tr["cycle"][i].astype(np.float32), tr["ed"][i], FL["fields"][i].astype(np.float32)) for i in perm]); mu, sd = BA.mean(0), BA.std(0) + 1e-6
    keys = FE["key"][perm]; fe = FE["feats"][perm]; cl = FE["cav"][perm][:, -1]; circuits = []
    for seed in range(3):
        fit, inner = patient_split(keys, np.arange(n), 0.2, np.random.default_rng(seed + 100)); std = Std(fe[fit]); T_ = lambda a: torch.from_numpy(std(a)).float().to(DEV)
        torch.manual_seed(seed); m = make_model("shared", 6, f=4).to(DEV); train(m, T_(fe[fit]), T_(fe[inner]), STEPS)
        with torch.no_grad():
            qf = m(T_(fe[fit]))[1].cpu().numpy()
        qmu = qf.mean(0, keepdims=True); qsd = qf.std((0, 1)) + 1e-6; zf = (qf - qmu) / qsd; pooled = zf.reshape(-1, zf.shape[-1]); w = np.linalg.svd(pooled - pooled.mean(0), full_matrices=False)[2][0]
        circuits.append((m, std, qmu, qsd, w, np.sign(np.corrcoef((zf @ w).mean(1), 1 - cl[fit])[0, 1])))
    C = dict(np.load(CACHE, allow_pickle=True)); cyc = load_all()["cycle"]; hs, cs = [], []
    for i in range(len(C["ef"])):
        brk = brk_of(heads, cyc[i].astype(np.float32), C["mask"][i], C["D"][i].astype(np.float32)); hs.append(np.mean([-((brk[s] - mu[s]) / sd[s]).mean() for s in range(3)])); r = []
        for m, std, qmu, qsd, w, sign in circuits:
            with torch.no_grad():
                q = m(torch.from_numpy(std(C["F"][i][None])).float().to(DEV))[1].cpu().numpy()
            r.append(-float(sign) * (((q - qmu) / qsd) @ w).mean(1)[0])
        cs.append(np.mean(r))
    return np.array(hs), np.array(cs), C["ef"], C["cav"]


def main(args):
    if args[0] == "cache":
        return cache_camus()
    tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500); FL = dict(np.load("data/cache/fields_adult_train.npz")); FE = dict(np.load("data/cache/feats_adultW_train.npz", allow_pickle=True))
    z = lambda a: (a - a.mean()) / a.std(); rng = np.random.default_rng(0)
    for n, ss in zip(args[1::2], args[2::2]):
        n, ss = int(n), int(ss); h, c, ef, cav = run_arm(n, ss, tr, FL, FE); keep = (ef < 40) | (ef >= 50); y = ef < 40; ii = np.nonzero(keep)[0]; row = dict(n_train=n, subset_seed=ss)
        for nm, s in (("heads", h), ("circuits", c), ("fused", z(h) + z(c)), ("tracker_only", cav)):
            bs = [roc_auc_score(y[j], s[j]) for j in (rng.choice(ii, len(ii)) for _ in range(500)) if y[j].min() != y[j].max()]
            row[nm] = round(roc_auc_score(y[keep], s[keep]), 3); row[nm + "_lo"] = round(np.percentile(bs, 2.5), 3); row[nm + "_hi"] = round(np.percentile(bs, 97.5), 3)
        pd.DataFrame([row]).to_csv(OUTCSV, mode="a", header=not os.path.exists(OUTCSV), index=False); print(row, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
