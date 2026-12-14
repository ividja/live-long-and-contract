"""Phase 2: independent vs shared vs grown segment circuits on per-segment motion features. Usage:
  python -m scripts.p2_circuits REGIME OUT.csv
REGIME: adult (train adult_train feats; eval adult_val + ped_a4c transfer) | psax (train/eval psax feats).
Rows: method, fraction, seed, eval set, AUROC (EF<40 vs EF>=50) for the mean-z break score and the max-segment score,
held-out forecast loss, number of distinct circuits."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.segcircuit import Replicated, make_model, perturbed_copy  # noqa: E402

DEV = "cuda"
T0, STEPS, BATCH, LR = 8, 1500, 128, 3e-3


def load_feats(tag):
    z = np.load(f"data/cache/feats_{tag}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def patient_split(keys, idx, frac_inner, rng):
    """Split row indices idx by patient key into fit / inner-validation."""
    ks = np.unique(keys[idx]); rng.shuffle(ks); inner = set(ks[:max(1, int(len(ks) * frac_inner))])
    m = np.array([k in inner for k in keys[idx]])
    return idx[~m], idx[m]


class Std:
    """Per (segment, t, feature) mean/std over training normals: the break map is a z-score against normal hearts for that segment."""
    def __init__(self, x):  # x (N,S,T,3)
        self.mu = x.mean(0); self.sd = x.std(0) + 1e-6
    def __call__(self, x):
        return (x - self.mu) / self.sd


def loss_fn(model, x):
    pred, _ = model(x)
    return ((pred - x) ** 2).mean()


def train(model, xtr, xval, steps, lr=LR, params=None, gen=None, eval_every=50):
    params = list(model.parameters()) if params is None else params
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    best, best_state, bs = float("inf"), None, min(BATCH, len(xtr))
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(xtr), (bs,), device=DEV, generator=gen)
        loss = loss_fn(model, xtr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                v = loss_fn(model, xval).item()
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best


def per_segment_val_loss(model, x):
    with torch.no_grad():
        pred, _ = model(x)
        return ((pred - x) ** 2).mean((0, 2, 3)).cpu().numpy()  # (S,)


def fit_grown(xtr, xval, n_seg, seed, cap=6, rounds=5, sigma=0.05, trial_steps=100, f=3):
    """Start from one circuit shared by all segments; each round duplicate the best-predicting circuit, perturb the copy,
    move one of its segments (the worst-fit, then the next-worst) to the copy, fine-tune the pair, keep only if inner-validation
    loss improves by >0.5%."""
    torch.manual_seed(seed)
    model = make_model("shared", n_seg, f=f).to(DEV)
    cur = train(model, xtr, xval, STEPS)
    for _ in range(rounds):
        if model.n_distinct() >= cap:
            break
        seg_loss = per_segment_val_loss(model, xval)
        circ_loss = {c: np.mean([seg_loss[s] for s, a in enumerate(model.assign) if a == c]) for c in set(model.assign)}
        src = min(circ_loss, key=circ_loss.get)
        members = [s for s, a in enumerate(model.assign) if a == src]
        if len(members) < 2:
            continue
        cand = sorted(members, key=lambda s: -seg_loss[s])[:2]
        best_trial = None
        for s in cand:
            trial = copy.deepcopy(model)
            trial.circuits.append(perturbed_copy(model.circuits[src], sigma)); trial.assign[s] = len(trial.circuits) - 1
            tp = list(trial.circuits[src].parameters()) + list(trial.circuits[-1].parameters())
            v = train(trial, xtr, xval, trial_steps, lr=LR / 3, params=tp)
            if best_trial is None or v < best_trial[0]:
                best_trial = (v, trial)
        if best_trial[0] < cur * 0.995:
            cur, model = best_trial[0], best_trial[1]
        else:
            break
    cur = train(model, xtr, xval, STEPS // 3, lr=LR / 3)  # joint fine-tune of all circuits
    return model, cur


def break_scores(model, std, ref_x, x):
    """Break map z[s,t] = residual magnitude vs the inner-validation normals' distribution; video scores: mean over (s,t) and
    max over segments of the per-segment mean over t."""
    def mag(xx):
        with torch.no_grad():
            pred, _ = model(xx)
            return ((pred - xx) ** 2).mean(-1).sqrt()  # (N,S,T)
    mu, sd = mag(ref_x).mean(0), mag(ref_x).std(0) + 1e-6
    z = (mag(x) - mu) / sd
    return z.mean((1, 2)).cpu().numpy(), z.mean(2).max(1).values.cpu().numpy()


def q_break_map(model, x_fit, x_ev, cav_fit_last):
    """Learned reduced deformation: per-segment oriented projection of the circuit's K quantities on their first principal
    component (fit on normal training hearts; sign set by the tracker's cavity shrinkage, no disease labels). Returns (N,S) map."""
    with torch.no_grad():
        qf, qe = model(x_fit)[1].cpu().numpy(), model(x_ev)[1].cpu().numpy()
    mu = qf.mean(0, keepdims=True); sd = qf.std((0, 1)) + 1e-6
    zf, ze = (qf - mu) / sd, (qe - mu) / sd
    pooled = zf.reshape(-1, zf.shape[-1])
    w = np.linalg.svd(pooled - pooled.mean(0), full_matrices=False)[2][0]
    sign = np.sign(np.corrcoef((zf @ w).mean(1), 1 - cav_fit_last)[0, 1])
    return -sign * (ze @ w)


def reduced_deformation(ftr, cav_tr, fev):
    """Phase 0 analogue: PC1 of end-of-systole features, signed by the tracker's cavity shrinkage (no disease labels)."""
    a_tr = ftr[:, :, -1].reshape(len(ftr), -1); a_ev = fev[:, :, -1].reshape(len(fev), -1)
    mu, sd = a_tr.mean(0), a_tr.std(0) + 1e-8
    pc1 = np.linalg.svd((a_tr - mu) / sd, full_matrices=False)[2][0]
    sign = np.sign(np.corrcoef(((a_tr - mu) / sd) @ pc1, 1 - cav_tr[:, -1])[0, 1])
    return -sign * (((a_ev - mu) / sd) @ pc1)


def auroc(ef, s):
    keep = (ef < 40) | (ef >= 50)
    return float(roc_auc_score(ef[keep] < 40, s[keep]))


def main(regime, out):
    if regime == "adultRT":  # adult-trained circuits on pediatric A4C (transfer), refined tracker
        tr = load_feats("adultR_train"); evals = {"pedA4CR_transfer": load_feats("pedA4CR_dev")}
    elif regime == "psaxR":  # pediatric PSAX, refined tracker
        tr = load_feats("psaxR_train"); evals = {"psaxR_val": load_feats("psaxR_val")}
    elif regime == "adultR":  # features from the refined tracker (fixed B + per-video refinement)
        tr = load_feats("adultR_train"); evals = {"adultR_val": load_feats("adultR_val")}
    elif regime == "adult":
        tr = load_feats("adult_train"); evals = {"adult_val": load_feats("adult_val"), "ped_a4c_transfer": load_feats("ped_a4c_dev")}
    else:
        tr = load_feats("psax_train"); evals = {"psax_val": load_feats("psax_val")}
    normal = np.nonzero(tr["ef"] >= 50)[0]; n_seg = tr["feats"].shape[1]
    rows = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        for frac in (0.1, 0.25, 0.5, 1.0):
            sub = rng.permutation(normal)[:max(20, int(len(normal) * frac))]
            fit_i, inner_i = patient_split(tr["key"], sub, 0.2, np.random.default_rng(seed + 100))
            std = Std(tr["feats"][fit_i])
            T = lambda f: torch.from_numpy(std(f)).float().to(DEV)
            xtr, xin = T(tr["feats"][fit_i]), T(tr["feats"][inner_i])
            for method in ("independent", "shared", "grown"):
                torch.manual_seed(seed)
                if method == "grown":
                    model, vloss = fit_grown(xtr, xin, n_seg, seed)
                else:
                    model = make_model(method, n_seg).to(DEV); vloss = train(model, xtr, xin, STEPS)
                for name, ev in evals.items():
                    sm, sx = break_scores(model, std, xin, T(ev["feats"]))
                    qmap = q_break_map(model, xtr, T(ev["feats"]), tr["cav"][fit_i][:, -1])
                    rows.append(dict(method=method, frac=frac, seed=seed, eval=name, auroc_q=auroc(ev["ef"], qmap.mean(1)), auroc_q_max=auroc(ev["ef"], qmap.max(1)),
                                     auroc_rec=auroc(ev["ef"], sm), auroc_rec_max=auroc(ev["ef"], sx),
                                     inner_loss=vloss, n_circuits=model.n_distinct(), n_fit=len(fit_i)))
                print(seed, frac, method, rows[-1]["n_circuits"], round(vloss, 4), [(round(r["auroc_q"], 3), round(r["auroc_rec"], 3)) for r in rows[-len(evals):]], flush=True)
            for name, ev in evals.items():  # label-free baselines on the same data fraction
                rows.append(dict(method="tracked_cavity_ratio", frac=frac, seed=seed, eval=name, auroc_q=auroc(ev["ef"], ev["cav"][:, -1]), auroc_q_max=np.nan, auroc_rec=np.nan, auroc_rec_max=np.nan, inner_loss=np.nan, n_circuits=0, n_fit=0))
                rd = reduced_deformation(tr["feats"][sub], tr["cav"][sub], ev["feats"])
                rows.append(dict(method="reduced_deformation", frac=frac, seed=seed, eval=name, auroc_q=auroc(ev["ef"], rd), auroc_q_max=np.nan, auroc_rec=np.nan, auroc_rec_max=np.nan, inner_loss=np.nan, n_circuits=0, n_fit=len(sub)))
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
