"""Round A tests T2 (fixed-direction reconstruction score) and T4 (sector aggregation) for the Penrose circuits on adult A4C refined features.
Usage: python -m scripts.tpn_circuit_eval FEAT_TRAIN_TAG FEAT_VAL_TAG OUT_PREFIX
Circuits (shared | independent | grown) trained on normal training hearts exactly as in Phase 2 (full data, 3 seeds); scored on the
development (even-indexed) and check (odd-indexed) halves of val. Direction fixed in advance: abnormality = LOWER reconstruction error
(a_s = -z_s per sector); aggregators over the 6 sector scores: mean, median, max, top-2 mean, min. No labels are used for fitting or direction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p2_circuits import DEV, STEPS, Std, fit_grown, load_feats, patient_split, q_break_map, train  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402


def auroc(ef, s):
    keep = (ef < 40) | (ef >= 50)
    return float(roc_auc_score(ef[keep] < 40, s[keep]))


def sector_z(model, ref_x, x):
    with torch.no_grad():
        def mag(xx):
            pred, _ = model(xx); return ((pred - xx) ** 2).mean(-1).sqrt()  # (N,S,T)
        r = mag(ref_x); z = (mag(x) - r.mean(0)) / (r.std(0) + 1e-6)
    return z.mean(2).cpu().numpy()  # (N,S) mean over frames


AGG = {"mean": lambda a: a.mean(1), "median": lambda a: np.median(a, 1), "max": lambda a: a.max(1), "top2 mean": lambda a: np.sort(a, 1)[:, -2:].mean(1), "min": lambda a: a.min(1)}


def save_circuit(model, std, xtr, cav_fit_last, seed, name="circ_adultW_shared"):
    with torch.no_grad():
        qf = model(xtr)[1].cpu().numpy()
    mu = qf.mean(0, keepdims=True); sd = qf.std((0, 1)) + 1e-6; zf = (qf - mu) / sd
    pooled = zf.reshape(-1, zf.shape[-1]); w = np.linalg.svd(pooled - pooled.mean(0), full_matrices=False)[2][0]
    sign = np.sign(np.corrcoef((zf @ w).mean(1), 1 - cav_fit_last)[0, 1])
    d = Path(f"runs/{name}_s{seed}"); d.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), d / "model.pt")
    np.savez(d / "params.npz", std_mu=std.mu, std_sd=std.sd, q_mu=mu, q_sd=sd, w=w, sign=sign)


def main(tr_tag, va_tag, prefix):
    tr, va = load_feats(tr_tag), load_feats(va_tag); normal = np.nonzero(tr["ef"] >= 50)[0]; ef = va["ef"]
    halves = {"dev": np.arange(0, len(ef), 2), "check": np.arange(1, len(ef), 2)}; n_seg = tr["feats"].shape[1]; nf = tr["feats"].shape[-1]; rows = []
    for seed in range(3):
        fit_i, inner_i = patient_split(tr["key"], normal, 0.2, np.random.default_rng(seed + 100)); std = Std(tr["feats"][fit_i]); T = lambda f: torch.from_numpy(std(f)).float().to(DEV)
        xtr, xin, xva = T(tr["feats"][fit_i]), T(tr["feats"][inner_i]), T(va["feats"])
        for kind in ("shared", "independent", "grown"):
            torch.manual_seed(seed)
            if kind == "grown":
                model, _ = fit_grown(xtr, xin, n_seg, seed, f=nf)
            else:
                model = make_model(kind, n_seg, f=nf).to(DEV); train(model, xtr, xin, STEPS)
            a = -sector_z(model, xin, xva)  # abnormality = lower error
            qmap = q_break_map(model, xtr, xva, tr["cav"][fit_i][:, -1])
            if kind == 'shared' and prefix.endswith('adultW'):  # save for multi-beat scoring: model + standardisation + PC1 orientation
                save_circuit(model, std, xtr, tr['cav'][fit_i][:, -1], seed)
            tag = prefix.split('/')[-1]; np.save(f'data/cache/variants/{tag}_{kind}_s{seed}_q.npy', qmap.mean(1)); np.save(f'data/cache/variants/{tag}_{kind}_s{seed}_rec2.npy', AGG['top2 mean'](a))
            for h, idx in halves.items():
                for an, f in AGG.items():
                    rows.append(dict(model=kind, seed=seed, half=h, score=f"reconstruction (lower error = abnormal), {an}", auroc=auroc(ef[idx], f(a[idx]))))
                rows.append(dict(model=kind, seed=seed, half=h, score="learned-quantity PC1 (Phase 2 score), mean", auroc=auroc(ef[idx], qmap[idx].mean(1))))
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_results.csv", index=False)
    t = df.groupby(["model", "score", "half"]).auroc.agg(["mean", "std"]).unstack("half"); pd.set_option("display.width", 220); print(t.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
