"""Phase 1 interpretation of the learned conserved quantities. Usage: python -m scripts.p1_interpret RUN_NAME
Writes runs/RUN/interpret.yaml and reports/phase1/interpret_RUN.png (g_k over the cycle, EF>=50 vs EF<40)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, pen_masks, predict_fields  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


def corr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else float("nan")


@torch.no_grad()
def collect(model, head, data, band_k, masked=False):
    bands = band_masks(data["ed"], band_k); G, CAV, BAND = [], [], []
    wall = pen_masks(data["ed"], data["es"], band_k) if masked else None
    for i in range(len(data["cycle"])):
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()
        d = predict_fields(model, cyc); D = d[0:1]; Ds = [D]
        for t in range(1, len(d)):
            D = compose(d[t:t + 1], D); Ds.append(D)
        ed = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].cuda(); b0 = torch.from_numpy(bands[i])[None, None].cuda()
        CAV.append([float(ed.sum())] + [float(warp(ed, x).sum()) for x in Ds]); BAND.append([float(b0.sum())] + [float(warp(b0, x).sum()) for x in Ds])
        G.append(head(cyc[:, None] * (torch.from_numpy(wall[i]).cuda()[None, None] if masked else 1)).cpu().numpy())
    return np.stack(G), np.array(CAV), np.array(BAND)  # (N,T,K), (N,T), (N,T)


def main(name, n_videos=1275):
    cfg = yaml.safe_load(open(f"runs/{name}/config.yaml"))
    ck = torch.load(f"runs/{name}/model.pt")
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); model.load_state_dict(ck["model"]); model.eval()
    head = ConsHead(k=cfg["k"]).cuda(); head.load_state_dict(ck["head"]); head.eval()
    va = load(cfg, "VAL", 1300); va = {k: v[:int(n_videos)] for k, v in va.items()}; ef = va["ef"]
    G, CAV, BAND = collect(model, head, va, cfg["band_k"], cfg.get("g_masked", False))
    N, T, K = G.shape
    within = G.var(1).mean(0); between = G.mean(1).var(0)
    inten = np.array([va["cycle"][i].astype(np.float32)[0][va["ed"][i]].mean() for i in range(N)])
    gc = np.cov(G.reshape(-1, K).T) if K > 1 else np.array([[1.0]]); ev_ = np.clip(np.linalg.eigvalsh(np.atleast_2d(gc)), 0, None)
    res = {"effective_rank": float(ev_.sum() ** 2 / (ev_ ** 2).sum()), "between_fraction": (between / (between + within)).tolist(), "between_std": np.sqrt(between).tolist(), "within_std": np.sqrt(within).tolist(), "k": []}
    for k in range(K):
        gm, g = G[:, :, k].mean(1), G[:, :, k]
        c = lambda A: (A - A.mean(1, keepdims=True))
        r = {"between_corr": {"ed_cavity_area": corr(gm, CAV[:, 0]), "ed_band_area": corr(gm, BAND[:, 0]), "ed_cavity_plus_band": corr(gm, CAV[:, 0] + BAND[:, 0]),
                              "ed_cavity_intensity": corr(gm, inten)},
             "within_corr": {"cavity_area": corr(c(g), c(CAV)), "band_area": corr(c(g), c(BAND)), "cavity_plus_band": corr(c(g), c(CAV + BAND))},
             "eval_only": {"corr_mean_g_vs_EF": corr(gm, ef), "corr_dg_ES_ED_vs_EF": corr(g[:, -1] - g[:, 0], ef)}}
        res["k"].append(r)
    yaml.safe_dump(res, open(f"runs/{name}/interpret.yaml", "w"))
    out = Path("reports/phase1"); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, K, figsize=(3 * K, 2.8), sharex=True)
    for k in range(K):
        for m, col, lab in [(ef >= 50, "#4C78A8", "EF>=50"), (ef < 40, "#E08A2E", "EF<40")]:
            mu, sd = G[m, :, k].mean(0), G[m, :, k].std(0); ax[k].plot(mu, c=col, label=lab); ax[k].fill_between(range(T), mu - sd, mu + sd, color=col, alpha=.2)
        ax[k].set_title(f"g{k}  (between {res['between_fraction'][k]:.2f})", fontsize=9); ax[k].set_xlabel("frame (ED->ES)")
    ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(out / f"interpret_{name}.png", dpi=140)
    print(name, "eff rank", round(res["effective_rank"], 2), "between fraction", np.round(res["between_fraction"], 2))
    for k, r in enumerate(res["k"]):
        print(k, {a: {b: round(v, 2) for b, v in d.items()} for a, d in r.items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
