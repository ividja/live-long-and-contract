"""EchoNet-Pediatric A4C official TEST folds 8-9, one run per frozen configuration (reports/camus/TEST_FREEZE.md). Needs TPN_ALLOW_TEST=1.
Usage: python -m scripts.ped_a4c_test names | run | report
names:  list of test videos for the supervised baseline (data/cache/ped_a4c_test_names.npz)
run:    adult-trained frozen pipeline zero-shot (predicted seg_b1big and human ED outline) + seg_n100 ratio baseline -> reports/phase4/ped_a4c_test_scores.csv
report: AUROC tables with patient-cluster bootstrap CIs, merged with the supervised baseline (reports/phase4/supervised_echonet_ped_a4c_test_predictions.csv) -> reports/phase4/ped_a4c_test_results.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_cv import seg_masks, window  # noqa: E402
from scripts.camus_test import load_seg  # noqa: E402
from scripts.multibeat_eval import circuit_scores  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.datasets import echonet_pediatric as ped  # noqa: E402
from src.datasets.ped_cache import ROOT, build_cache  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402

CACHE = "data/cache/ped_a4c_test_all.npz"


def cache():
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
    return np.load(build_cache("A4C", "TEST", 100000, 0, CACHE))


def names():
    cache(); z = np.load(CACHE); np.savez("data/cache/ped_a4c_test_names.npz", names=z["names"], ef=z["ef"], patient=z["patient"]); print("test videos", len(z["names"]))


def run():
    z = cache(); T = {k: z[k] for k in ("cycle", "ed", "es", "ef", "names", "patient")}; n = len(T["ef"]); out = pd.DataFrame(dict(name=T["names"], patient=T["patient"], ef=T["ef"])); s100 = load_seg("seg_n100"); ratio = []
    with torch.no_grad():
        for c in T["cycle"]:
            m = (torch.sigmoid(s100(std_frames(torch.from_numpy(c[[0, -1]].astype(np.float32)).cuda()[:, None]))) > 0.5)[:, 0].cpu().numpy(); ratio.append(m[1].sum() / max(m[0].sum(), 1.0))
    out["seg_ratio_n100"] = ratio
    trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load("runs/trk6_s0/model.pt")); trk.eval(); pm = seg_masks(load_seg("seg_b1big"), T["cycle"])[:, 0]
    ref = np.load("data/cache/multibeat_ref.npz"); mu, sd = ref["brk"].mean(0), ref["brk"].std(0) + 1e-6; heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/lna_shared_cavity_s{s}/model.pt")); h.eval(); heads.append(h)
    for tag in ("pred", "hum"):
        feats, hs, cav = [], [], []
        for i in range(n):
            mask = pm[i] if tag == "pred" else T["ed"][i]
            if mask.sum() < 200:
                feats.append(np.zeros((6, 25, 4), np.float32)); hs.append(np.nan); cav.append(np.nan); continue
            Fe, brk, c = window(trk, heads, T["cycle"][i], mask); feats.append(Fe); cav.append(c); hs.append(np.mean([-((brk[s] - mu[s]) / sd[s]).mean() for s in range(3)]))
            if i % 100 == 0:
                print(tag, i, n, flush=True)
        circ = circuit_scores(np.stack(feats)); circ[np.isnan(hs)] = np.nan; out[f"heads_{tag}"], out[f"circuits_{tag}"], out[f"cavity_ratio_{tag}"] = hs, circ, cav
    out.to_csv("reports/phase4/ped_a4c_test_scores.csv", index=False); print("done")


def report():
    s = pd.read_csv("reports/phase4/ped_a4c_test_scores.csv"); sup = pd.read_csv("reports/phase4/supervised_echonet_ped_a4c_test_predictions.csv"); assert (s.name.values == sup.name.values).all()
    ef = s.ef.values; pat = s.patient.values; z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); fill = lambda a: np.where(np.isnan(a), np.nanmedian(a), a); S = {}
    S["[baseline] Supervised EchoNet-Dynamic model (adult checkpoint), zero-shot"] = -sup.ef_pred.values; S["[baseline] Segmentation area ratio only (EchoNet-trained, 100 outlines)"] = s.seg_ratio_n100.values
    for tag, nm in (("pred", "predicted outline (automatic)"), ("hum", "human ED outline")):
        h, c, r = (fill(s[f"{k}_{tag}"].values) for k in ("heads", "circuits", "cavity_ratio")); S[f"[tracker only] cavity ratio, {nm}"] = r
        S[f"[ours, adult-trained zero-shot] cavity heads, {nm}"] = h; S[f"[ours, adult-trained zero-shot] circuits, {nm}"] = c; S[f"[ours, adult-trained zero-shot] heads + circuits fused, {nm}"] = z(h) + z(c)
    defs = {"EF<40 vs >=50": ((ef < 40) | (ef >= 50), ef < 40), "DISCOVR def (EF<45 or >75)": (np.ones(len(ef), bool), (ef < 45) | (ef > 75)), "EF<50 vs >=50": (np.ones(len(ef), bool), ef < 50)}
    rng = np.random.default_rng(0); up = np.unique(pat); rows = []
    for dn, (keep, y) in defs.items():
        for nm, sc in S.items():
            sc2 = np.maximum(45 - sup.ef_pred.values, sup.ef_pred.values - 75) if (dn.startswith("DISCOVR") and nm.startswith("[baseline] Supervised")) else sc; bs = []
            for _ in range(1000):
                pp = rng.choice(up, len(up)); j = np.concatenate([np.nonzero((pat == p) & keep)[0] for p in pp])
                if len(j) and y[j].min() != y[j].max():
                    bs.append(roc_auc_score(y[j], sc2[j]))
            rows.append(dict(definition=dn, score=nm, auroc=round(roc_auc_score(y[keep], sc2[keep]), 3), lo=round(np.percentile(bs, 2.5), 3), hi=round(np.percentile(bs, 97.5), 3), n=int(keep.sum()), n_abnormal=int(y[keep].sum())))
    df = pd.DataFrame(rows); df.to_csv("reports/phase4/ped_a4c_test_results.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); print(df.to_string(index=False))


if __name__ == "__main__":
    {"names": names, "run": run, "report": report}[sys.argv[1]]()
