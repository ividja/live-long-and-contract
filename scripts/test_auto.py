"""One-shot evaluation of the FULLY AUTOMATIC multi-beat TPN pipeline (reports/phase4/PREREGISTRATION_ADULT.md). Usage:
  python -m scripts.test_auto extract SPLIT TAG SHARD NSHARDS [MAXV]   SPLIT: TEST (needs TPN_ALLOW_TEST=1) | VALCACHE (dry run on the cached val videos, dev half)
  python -m scripts.test_auto score TAG NSHARDS OUT_PREFIX
Nothing human is used at test time: segmentation network -> area curve -> beats -> per-beat tracker + refinement -> cavity heads and circuits -> median over beats."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.multibeat_auto import auto_beats, largest_component  # noqa: E402
from scripts.multibeat_eval import circuit_scores  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from scripts.train_local_adult import region_masks  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

ROOT = "data/EchoNet/raw/EchoNet-Dynamic"


def video_list(split, maxv):
    if split == "TEST":
        assert os.environ.get("TPN_ALLOW_TEST") == "1", "the adult TEST split is opened only for the pre-registered one-shot run"
        fl = pd.read_csv(f"{ROOT}/FileList.csv"); fl = fl[fl.Split == "TEST"]; return list(fl.FileName), fl.EF.values.astype(float)
    va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); idx = np.arange(0, len(va["ef"]), 2)[:maxv]; return [str(va["names"][i]) for i in idx], va["ef"][idx].astype(float)


def extract(split, tag, shard, nshards, maxv=10 ** 9):
    shard, nshards = int(shard), int(nshards); names, ef = video_list(split, int(maxv)); sel = np.arange(shard, len(names), nshards)
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trk6_s0/model.pt")); model.eval()
    b_, d_ = (int(v) for v in Path("runs/seg_b1big/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load("runs/seg_b1big/model.pt")); seg.eval()
    heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lna_shared_cavity_s{s}/model.pt")); h.eval(); heads.append(h)
    W = dict(video=[], feats=[], brk=[], cavr=[]); nb = []
    for k in sel:
        vid = echonet.read_video(f"{ROOT}/Videos/{names[k]}.avi"); masks, beats = auto_beats(seg, vid); used = 0
        for a, e in beats:
            mask = largest_component(masks[a])
            if mask.sum() < 200:
                continue
            cyc = zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32); band = band_masks(mask[None], 7)[0]; x = torch.from_numpy(cyc).cuda()
            with torch.no_grad():
                D = chain_fields(predict_fields(model, x))
            D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)
            sg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]
            F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1); Dn = D.cpu().numpy(); reg = region_masks(mask, band, "cavity"); b = []
            for h in heads:
                Q = qtraj(h, cyc, reg, Dn); b.append(np.linalg.norm(Q[:, 1:] - Q[:, :1], axis=-1))
            e_ = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
            W["video"].append(int(k)); W["feats"].append(F.astype(np.float16)); W["brk"].append(np.stack(b)); W["cavr"].append(float(warp(e_, D[-1:]).sum() / e_.sum())); used += 1
        nb.append(used)
        if len(nb) % 50 == 0:
            print(len(nb), len(sel), flush=True)
    np.savez(f"data/cache/auto_{tag}_shard{shard}.npz", video=np.array(W["video"]), feats=np.stack(W["feats"]) if W["feats"] else np.zeros((0, 6, 25, 4), np.float16),
             brk=np.stack(W["brk"]) if W["brk"] else np.zeros((0, 3, 6, 24)), cavr=np.array(W["cavr"]), sel=sel, n_beats=np.array(nb), names=np.array(names), ef=ef)
    print(tag, "shard", shard, "videos", len(sel), "windows", len(W["video"]), "no-beat videos", int((np.array(nb) == 0).sum()))


def boot(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); v = []
    for _ in range(n):
        i = rng.choice(idx, len(idx))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def score(tag, nshards, prefix):
    S = [dict(np.load(f"data/cache/auto_{tag}_shard{k}.npz")) for k in range(int(nshards))]
    names, ef = S[0]["names"], S[0]["ef"]; vid = np.concatenate([s["video"] for s in S]); feats = np.concatenate([s["feats"] for s in S]); brk = np.concatenate([s["brk"] for s in S]); cavr = np.concatenate([s["cavr"] for s in S])
    n_beats = {int(k): int(n) for s in S for k, n in zip(s["sel"], s["n_beats"])}
    ref = dict(np.load("data/cache/multibeat_ref.npz")); mu, sd = ref["brk"].mean(0), ref["brk"].std(0) + 1e-6
    head = np.mean([-((brk[:, s] - mu[s]) / sd[s]).mean((1, 2)) for s in range(3)], 0); circ = circuit_scores(feats)
    agg = lambda w: np.array([np.median(w[vid == v]) if (vid == v).any() else np.nan for v in range(len(names))])
    sc = {"cavity heads": agg(head), "circuits": agg(circ), "tracked cavity ratio (tracker only)": agg(cavr)}
    z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); sc["heads + circuits fused"] = z(sc["cavity heads"]) + z(sc["circuits"])
    nobeat = int(np.isnan(sc["cavity heads"]).sum()); print(f"videos {len(names)}, windows {len(vid)}, videos with no beat found {nobeat}", flush=True)
    defs = {"EF<40 vs >=50 (primary)": lambda e: ((e < 40) | (e >= 50), e < 40), "DISCOVR definition (abn: EF<45 or >75)": lambda e: (np.ones(len(e), bool), (e < 45) | (e > 75)), "EF<50 vs >=50 (HFrEF)": lambda e: (np.ones(len(e), bool), e < 50)}
    rows = []; ok0 = ~np.isnan(sc["cavity heads"])
    for dn, f in defs.items():
        for n, v in sc.items():
            keep, y = f(ef); ok = ok0 & keep; a = roc_auc_score(y[ok], v[ok]); lo, hi = boot(y[ok], v[ok]); rows.append(dict(definition=dn, score=n, auroc=a, lo=lo, hi=hi, n=int(ok.sum()), n_abnormal=int(y[ok].sum())))
        keep, y = f(ef); ok = ok0 & keep; rng = np.random.default_rng(0); idx = np.nonzero(ok)[0]; d = []
        for _ in range(2000):
            i = rng.choice(idx, len(idx))
            if y[i].min() != y[i].max():
                d.append(roc_auc_score(y[i], sc["heads + circuits fused"][i]) - roc_auc_score(y[i], sc["tracked cavity ratio (tracker only)"][i]))
        rows.append(dict(definition=dn, score="PAIRED: fused minus tracker-only cavity ratio", auroc=float(np.mean(d)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), n=int(ok.sum()), n_abnormal=int(y[ok].sum())))
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_results.csv", index=False); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60); print(df.round(3).to_string(index=False))
    np.savez(f"{prefix}_scores.npz", names=names, ef=ef, **{k: v for k, v in sc.items()})
    with open(f"{prefix}_hashes.txt", "w") as f:
        for p in ["scripts/test_auto.py", "scripts/multibeat_auto.py", "scripts/multibeat_eval.py", "runs/seg_b1big/model.pt", "runs/trk6_s0/model.pt", "data/cache/multibeat_ref.npz"] + [f"runs/{r}/model.pt" for r in [f"lna_shared_cavity_s{s}" for s in range(3)] + [f"circ_adultW_shared_s{s}" for s in range(3)]]:
            f.write(f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]}  {p}\n")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(*sys.argv[2:])
    else:
        score(*sys.argv[2:5])
