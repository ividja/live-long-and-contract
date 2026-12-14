"""Weak regional supervision with the Noether-head and Penrose-circuit latents in the read-out. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.hmcqu_weaksup2 extract|eval
extract: for HMC-QU A4C (the cached ED->ES windows) and A2C (windows rebuilt from the cycles: ES = frame of minimal tracked area) the v2 adult pipeline (v2 tracker, chained fields; heads and circuits retrained on it, zero-shot): per segment (our wedge segments, later put in label order by the septum-left / base-down geometry):
 Hz = the mean z of each of the 3 Noether heads' break (6,3); Cq = the latent q of each of the 3 Penrose circuits (6,12); F = the tracker's segment feature trajectories (6,25,4) -> data/cache/hmcqu_v2feats_{a4c,a2c}.npz.
eval: pooled logistic read-outs over (recording, segment) trained with m = 5..80 labelled recordings (same subsets / folds / 3 repeats as scripts.hmcqu_fewshot_prep), out-of-fold: contour-displacement features (the 4 template z-scores + 2 global amplitudes per arc sixth, as scripts.hmcqu_weaksup) alone and with + heads, + circuits, + both, + tracker features, plus heads only, circuits only, all, against fine-tuned EchoNet (existing CSVs).
Metrics: regional-only / pooled segment / patient AUROC, mean +- sd over repeats. Output reports/hmcqu/weaksup2.json, reports/figures/fig16_weak_supervision_latents.png|pdf"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
mode = sys.argv[1] if len(sys.argv) > 1 else "eval"; auc = lambda y, s: float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else np.nan

if mode == "extract":
    import scripts.v2_hc_train as T
    from scripts.local_noether_eval import qtraj
    from scripts.train_baseline import band_masks, predict_fields
    from src.datasets.common import resample_time, zscore
    from src.metrics.segfeatures import cavity_wedge_features, segment_features
    from src.models.local_noether import LocalHeads
    from src.models.refine import chain_fields
    from src.models.segcircuit import make_model
    from src.models.warp import warp
    trk = T.tracker_v2("adult"); P = T.part("a4c"); heads = []
    for s in range(3):
        h = LocalHeads("shared", 6, 4).cuda(); h.load_state_dict(torch.load(f"runs/v2_adult_heads_s{s}/model.pt")); heads.append(h.eval())
    ck = torch.load("runs/v2_adult_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]; circs = []
    for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
        m = make_model("shared", 6, f=4).cuda(); m.load_state_dict(sdict); circs.append((m.eval(), std))

    def one(win, m):
        x = torch.from_numpy(win).cuda(); band = band_masks(m[None], 7)[0]
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in (qtraj(h, win, wedge, D.cpu().numpy()) for h in heads)]); Hz = ((brk - mu) / sd).mean(2).T  # (6,3)
        with torch.no_grad():
            Cq = np.concatenate([c[0](torch.from_numpy(c[1](F[None])).float().cuda())[1][0].cpu().numpy() for c in circs], 1)  # (6,12)
        return Hz.astype(np.float32), Cq.astype(np.float32), F
    W = np.load("data/cache/hmcqu_windows.npz"); out = [one(W["win"][i], W["ed"][i]) for i in range(len(W["ed"]))]; np.savez("data/cache/hmcqu_v2feats_a4c.npz", Hz=np.stack([o[0] for o in out]), Cq=np.stack([o[1] for o in out]), F=np.stack([o[2] for o in out])); print("a4c", len(out), flush=True)
    d = np.load("data/cache/hmcqu_a2c.npz", allow_pickle=True); out = []
    for i in range(len(d["names"])):
        fr = d["frames"][i].astype(np.float32); m = d["ed"][i]; full = zscore(resample_time(fr, 25)).astype(np.float32); x = torch.from_numpy(full).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x)); area = np.array([float(warp(e, D[t:t + 1]).sum() / e.sum()) for t in range(25)])
        es = int(np.argmin(area[3:22]) + 3); out.append(one(zscore(resample_time(full[:es + 1], 25)).astype(np.float32), m))
    np.savez("data/cache/hmcqu_v2feats_a2c.npz", Hz=np.stack([o[0] for o in out]), Cq=np.stack([o[1] for o in out]), F=np.stack([o[2] for o in out])); print("a2c", len(out))
else:
    import matplotlib
    import matplotlib.ticker  # noqa: F401
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = np.load("data/cache/contour_adult_train.npz"); TPL = {}

    def template(P, so):
        X = P[np.isfinite(P).all(1)]; X = X / X.mean(1, keepdims=True) if so else X; return gaussian_filter1d(np.median(X, 0), 2), gaussian_filter1d(1.4826 * np.median(np.abs(X - np.median(X, 0)), 0), 2) + 1e-6
    TPL = {(k, so): template(tr[k], so) for k in ("radial", "normal_in") for so in (False, True)}; sixth = lambda z: np.stack([z[:, np.minimum((np.linspace(0, 1, z.shape[1]) * 6).astype(int), 5) == j].mean(1) for j in range(6)], 1)

    def contour_feats(P):
        ch = []
        for k in ("radial", "normal_in"):
            for so in (False, True):
                mu, sd = TPL[(k, so)]; Q = P[k] / np.nanmean(P[k], 1, keepdims=True) if so else P[k]; ch.append(sixth((mu[None] - Q) / sd[None]))
        g = np.stack([np.nanmean(P["radial"], 1), np.nanmean(P["normal_in"], 1)], 1); g = -(g - g.mean(0)) / (g.std(0) + 1e-9); return np.concatenate([np.stack(ch, 2), np.repeat(g[:, None, :], 6, 1)], 2)

    def assignment(cent):
        n = len(cent); A = np.zeros((n, 6), int)
        for r in range(n):
            cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
            if len(right) != 3 or len(left) != 3:
                right, left = np.arange(3, 6), np.arange(0, 3)
            y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
        return A

    def run(view):
        v2 = np.load(f"data/cache/hmcqu_v2feats_{view}.npz")
        if view == "a4c":
            f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; hm = np.load("data/cache/contour_hmcqu.npz"); P = {k: hm[k] for k in ("radial", "normal_in")}; cent = f["cent"][ok]; fold = np.load("data/cache/hmcqu_raw112.npz", allow_pickle=True)["fold"]; Z = np.load("data/cache/hmcqu_fewshot_subsets.npz"); eco = pd.read_csv("reports/hmcqu/ouyang_fewshot.csv")
        else:
            f = np.load("data/cache/hmcqu_a2c_feats.npz", allow_pickle=True); L = f["labels"]; P = {k: f[k] for k in ("radial", "normal_in")}; cent = f["cent"]; fold = np.load("data/cache/hmcqu_a2c_raw112.npz", allow_pickle=True)["fold"]; Z = np.load("data/cache/hmcqu_a2c_fewshot_subsets.npz"); eco = pd.read_csv("reports/hmcqu/a2c_ouyang_fewshot.csv")
        n = len(L); S, B = Z["subsets"], Z["budgets"]; A1 = assignment(cent); y_pat = L.any(1); oh = np.eye(6)[None].repeat(n, 0); nz = lambda X: (X - X.mean((0, 1))) / (X.std((0, 1)) + 1e-9); al = lambda X: np.take_along_axis(X, A1[:, :, None], 1)
        C6 = nz(contour_feats(P)); Hz = nz(al(v2["Hz"])); Cq = nz(al(v2["Cq"])); Ft = nz(al(v2["F"].reshape(n, 6, -1))); sets = {"contour": [C6], "heads": [Hz], "circuits": [Cq], "contour + heads": [C6, Hz], "contour + circuits": [C6, Cq], "contour + heads + circuits": [C6, Hz, Cq], "tracker features": [Ft], "contour + heads + circuits + tracker features": [C6, Hz, Cq, Ft]}
        X = {k: np.concatenate(v + [oh], -1) for k, v in sets.items()}; res = {}; metr = lambda Pm: dict(patient=auc(y_pat, Pm.mean(1)), pooled=auc(L.ravel(), Pm.ravel()), regional=auc(L.ravel(), (Pm - Pm.mean(1, keepdims=True)).ravel()))
        for name, Xm in X.items():
            C = 1.0 if Xm.shape[-1] <= 40 else 0.05; res[name] = {}
            for bi, m in enumerate(B):
                vals = []
                for r in range(S.shape[1]):
                    Pm = np.zeros((n, 6))
                    for k in range(5):
                        tri = S[bi, r, k, :m]; te = np.nonzero(fold == k)[0]; clf = LogisticRegression(C=C, max_iter=3000).fit(Xm[tri].reshape(-1, Xm.shape[-1]), L[tri].ravel()); Pm[te] = clf.decision_function(Xm[te].reshape(-1, Xm.shape[-1])).reshape(len(te), 6)
                    vals.append(metr(Pm))
                res[name][int(m)] = {k_: [round(float(np.mean([v[k_] for v in vals])), 3), round(float(np.std([v[k_] for v in vals])), 3)] for k_ in vals[0]}
            print(view, name, {m: res[name][m]["regional"][0] for m in res[name]}, flush=True)
        res["EchoNet (Ouyang) fine-tuned, segment labels"] = {}
        for m in B:
            vals = [metr(eco[(eco.m == m) & (eco.rep == r)].sort_values("idx")[[f"seg{j}" for j in range(6)]].values) for r in range(S.shape[1])]; res["EchoNet (Ouyang) fine-tuned, segment labels"][int(m)] = {k_: [round(float(np.mean([v[k_] for v in vals])), 3), round(float(np.std([v[k_] for v in vals])), 3)] for k_ in vals[0]}
        return res
    out = {v: run(v) for v in ("a4c", "a2c")}; json.dump(out, open("reports/hmcqu/weaksup2.json", "w"), indent=1)
    INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"; COL = {"contour": "#0d7a55", "heads": "#8a5cc2", "circuits": "#c2569b", "contour + heads": "#2aa198", "contour + circuits": "#e08ab8", "contour + heads + circuits": "#eb6834", "tracker features": "#52514e", "contour + heads + circuits + tracker features": "#8c2d04", "EchoNet (Ouyang) fine-tuned, segment labels": "#2a78d6"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.6), sharex=True); fig.subplots_adjust(hspace=.3, wspace=.22)
    for r_, view in enumerate(("a4c", "a2c")):
        for c_, (key, ttl) in enumerate((("regional", "Regional-only AUROC (localisation)"), ("pooled", "Pooled segment AUROC"), ("patient", "Patient AUROC (any MI)"))):
            ax = axs[r_, c_]
            for name, col in COL.items():
                dd = out[view][name]; xs = sorted(dd); ax.plot(xs, [dd[x][key][0] for x in xs], "o", color=col, lw=2, ms=3.5, label=name, ls="-"); ax.fill_between(xs, [dd[x][key][0] - dd[x][key][1] for x in xs], [dd[x][key][0] + dd[x][key][1] for x in xs], color=col, alpha=.08, lw=0)
            ax.axhline(.5, color=MUTED, lw=1); ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 40, 80]); ax.set_xticklabels(["5", "10", "20", "40", "80"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_title(f"{'A4C' if view == 'a4c' else 'A2C'}: {ttl}", loc="left", fontsize=9.5, fontweight="bold"); ax.tick_params(length=0); [ax.spines[k].set_visible(False) for k in ("top", "right")]; ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
            if r_ == 1:
                ax.set_xlabel("labelled recordings")
    axs[0, 0].legend(frameon=False, fontsize=6.8, loc="lower right"); fig.suptitle("Weak regional supervision with Noether-head and Penrose-circuit latents in the read-out (HMC-QU, zero-shot features)", x=0.06, ha="left", y=0.97, fontsize=11.5, fontweight="bold"); fig.savefig("reports/figures/fig16_weak_supervision_latents.png", dpi=200, bbox_inches="tight"); fig.savefig("reports/figures/fig16_weak_supervision_latents.pdf", bbox_inches="tight")
