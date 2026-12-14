"""Multi-beat TPN scoring (see scripts/multibeat.py). Usage: python -m scripts.multibeat_eval OUT_PREFIX
Per window: cavity-head score a = -mean z of the break magnitude vs reference windows (least change = abnormal; 3 seeds averaged);
circuit learned-quantity score = -sign * mean_s (z_q . w) with the saved circuits (3 seeds averaged); tracked global cavity ratio.
Per video: median over its beat windows (multi-beat) vs the labelled-ED window only (single beat). Fixed equal-weight fusion. Halves dev/check."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402


def auroc(ef, s):
    keep = (ef < 40) | (ef >= 50)
    return float(roc_auc_score(ef[keep] < 40, s[keep]))


def circuit_scores(feats):
    out = []
    for seed in range(3):
        cdir = os.environ.get("TPN_CIRC", "circ_adultW_shared")  # circuit set (default: the frozen one)
        P = np.load(f"runs/{cdir}_s{seed}/params.npz"); m = make_model("shared", 6, f=4).cuda(); m.load_state_dict(torch.load(f"runs/{cdir}_s{seed}/model.pt")); m.eval()
        x = torch.from_numpy((feats.astype(np.float32) - P["std_mu"]) / P["std_sd"]).cuda()
        with torch.no_grad():
            q = m(x)[1].cpu().numpy()
        z = (q - P["q_mu"]) / P["q_sd"]; out.append(-float(P["sign"]) * (z @ P["w"]).mean(1))
    return np.mean(out, 0)


def main(prefix, tag="val"):
    cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}; va = load(cfg, "VAL", 1300); ef = va["ef"]
    ref = dict(np.load(f"data/cache/{os.environ.get('TPN_REF', 'multibeat_ref')}.npz")); mu, sd = ref["brk"].mean(0), ref["brk"].std(0) + 1e-6  # ref brk (Nr,3,S,24) -> (3,S,24) over reference windows
    rows, per_video = [], {}
    for half in os.environ.get("TPN_HALVES", "dev,check").split(","):
        W = dict(np.load(f"data/cache/multibeat_{tag}_{half}.npz")); vid = W["video"]
        head = np.mean([-((W["brk"][:, s] - mu[s]) / sd[s]).mean((1, 2)) for s in range(3)], 0); circ = circuit_scores(W["feats"]); cav = W["cavr"]
        order = {v: i for i, v in enumerate(W["idx"])}
        def agg(w, how):
            res = np.full(len(W["idx"]), np.nan)
            for v in W["idx"]:
                m = (vid == v) & (W["is_label"] if how == "single" else np.ones(len(vid), bool))
                if m.any():
                    res[order[v]] = np.median(w[m]) if how != "single" else w[m][0]
            return res
        ef_h = ef[W["idx"]]; sc = {}
        for name, w in (("cavity heads", head), ("circuits", circ), ("tracked cavity ratio", cav)):
            for how in ("single", "multi"):
                if how == "single" and not W["is_label"].any():
                    sc[(name, how)] = np.full(len(W["idx"]), np.nan); continue
                sc[(name, how)] = agg(w, how)
        z = lambda a: (a - np.nanmean(a)) / np.nanstd(a)
        for how in ("single", "multi"):
            sc[("heads + circuits fused", how)] = z(sc[("cavity heads", how)]) + z(sc[("circuits", how)])
            sc[("heads + circuits + cavity ratio", how)] = z(sc[("cavity heads", how)]) + z(sc[("circuits", how)]) + z(sc[("tracked cavity ratio", how)])
        np.savez(f'data/cache/variants/multibeat_scores_{tag}_{half}.npz', idx=W['idx'], **{f'{n}|{h}': v for (n, h), v in sc.items()})
        for (name, how), v in sc.items():
            ok = ~np.isnan(v)
            if ok.sum() < 50:
                continue
            rows.append(dict(half=half, score=name, beats=how, auroc=auroc(ef_h[ok], v[ok]), n=int(ok.sum())))
        print(half, "videos", len(W["idx"]), "windows", len(vid), "median beats", float(np.median(W["n_beats"])), "labelled ES re-found", float(W["matched"].mean()), flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_results.csv", index=False)
    pd.set_option("display.width", 200); print(df.pivot_table(index=["score", "beats"], columns="half", values="auroc").round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
