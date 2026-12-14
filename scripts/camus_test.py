"""CAMUS official TEST split (50 patients), one run per frozen configuration (reports/camus/TEST_FREEZE.md). Needs TPN_ALLOW_TEST=1.
Usage: python -m scripts.camus_test run | report
run:    baselines + frozen EchoNet-trained method (zero-shot) + CAMUS-trained method (one fit on the 450 TRAIN+VAL patients) -> reports/camus/test_scores.csv, data/cache/camus_cv/test.npz
report: AUROC tables with patient-bootstrap CIs, merged with the supervised baseline (reports/camus/supervised_echonet_test.csv) -> reports/camus/test_results.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.camus_cv import OUT, load_all, run_fold, seg_masks, window  # noqa: E402
from scripts.multibeat_eval import circuit_scores  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402


def load_seg(name):
    b, d = (int(v) for v in Path(f"runs/{name}/seg_cfg.txt").read_text().split()); n = SegUNet(base=b, depth=d).cuda(); n.load_state_dict(torch.load(f"runs/{name}/model.pt")); return n.eval()


def run():
    assert os.environ.get("TPN_ALLOW_TEST") == "1"
    z = np.load("data/cache/camus_test_4ch.npz"); T = {k: z[k] for k in ("cycle", "ed", "es", "ef", "quality", "names")}; n = len(T["ef"]); out = pd.DataFrame(dict(name=T["names"], ef=T["ef"], quality=T["quality"]))
    s100 = load_seg("seg_n100")
    with torch.no_grad():
        ratio = []
        for c in T["cycle"]:
            from scripts.train_seg import std_frames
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
        circ = circuit_scores(np.stack(feats)); circ[np.isnan(hs)] = np.nan; out[f"heads_et_{tag}"], out[f"circuits_et_{tag}"], out[f"cavity_ratio_et_{tag}"] = hs, circ, cav
    out.to_csv("reports/camus/test_scores.csv", index=False); print("frozen EchoNet-trained arm done", flush=True)
    D = load_all(); D = {k: np.concatenate([D[k], T[k]]) for k in D}; run_fold(99, D, A=np.arange(450), E=np.arange(450, 450 + n), out=OUT / "test.npz")


def report():
    s = pd.read_csv("reports/camus/test_scores.csv"); sup = pd.read_csv("reports/camus/supervised_echonet_test.csv"); assert (s.name.values == sup.name.values).all(); ct = dict(np.load(OUT / "test.npz"))
    ef = s.ef.values; z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); fill = lambda a: np.where(np.isnan(a), np.nanmedian(a), a); S = {}
    S["[baseline] Supervised EchoNet-Dynamic model, zero-shot"] = -sup.ef_pred.values; S["[baseline] Segmentation area ratio only (EchoNet-trained, 100 outlines)"] = s.seg_ratio_n100.values
    for tag, nm in (("pred", "predicted outline (automatic)"), ("hum", "human ED outline")):
        h, c, r = (fill(s[f"{k}_et_{tag}"].values) for k in ("heads", "circuits", "cavity_ratio")); S[f"[tracker only] cavity ratio, EchoNet-trained, {nm}"] = r
        S[f"[ours, EchoNet-trained zero-shot] cavity heads, {nm}"] = h; S[f"[ours, EchoNet-trained zero-shot] circuits, {nm}"] = c; S[f"[ours, EchoNet-trained zero-shot] heads + circuits fused, {nm}"] = z(h) + z(c)
        h, c, r = (fill(ct[f"{k}_{tag}"]) for k in ("heads", "circuits", "cavity_ratio")); S[f"[tracker only] cavity ratio, CAMUS-trained, {nm}"] = r
        S[f"[ours, CAMUS-trained] cavity heads, {nm}"] = h; S[f"[ours, CAMUS-trained] circuits, {nm}"] = c; S[f"[ours, CAMUS-trained] heads + circuits fused, {nm}"] = z(h) + z(c)
    defs = {"EF<40 vs >=50": ((ef < 40) | (ef >= 50), ef < 40), "DISCOVR def (EF<45 or >75)": (np.ones(len(ef), bool), (ef < 45) | (ef > 75)), "EF<50 vs >=50": (np.ones(len(ef), bool), ef < 50)}
    rng = np.random.default_rng(0); rows = []
    for dn, (keep, y) in defs.items():
        ii = np.nonzero(keep)[0]
        for nm, sc in S.items():
            sc2 = sc.copy()
            if dn.startswith("DISCOVR") and nm.startswith("[baseline] Supervised"):
                sc2 = np.maximum(45 - sup.ef_pred.values, sup.ef_pred.values - 75)  # supervised: distance of predicted EF outside 45-75 (two-sided)
            bs = [roc_auc_score(y[j], sc2[j]) for j in (rng.choice(ii, len(ii)) for _ in range(2000)) if y[j].min() != y[j].max()]
            rows.append(dict(definition=dn, score=nm, auroc=round(roc_auc_score(y[keep], sc2[keep]), 3), lo=round(np.percentile(bs, 2.5), 3), hi=round(np.percentile(bs, 97.5), 3), n=int(keep.sum()), n_abnormal=int(y[keep].sum())))
    df = pd.DataFrame(rows); df.to_csv("reports/camus/test_results.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); print(df.to_string(index=False))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
