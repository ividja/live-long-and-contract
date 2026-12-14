"""Source x target matrix, OUR LABEL-FREE parts (Noether heads + Penrose circuits; no EF label, no ES outline in the tracker's EF terms). Usage: TPN_ALLOW_TEST=1 python -m scripts.matrix_labelfree train SOURCE | score SOURCE
EVERY component is trained on NORMAL hearts only (TPN_NORMALS_ONLY=1: EF >= 50%, ACDC: NOR group), including the adult source: tracker, heads, circuits and the head reference statistics. Other sources: train an UNSUPERVISED tracker (Baseline B: NCC + smoothness + wall-ring incompressibility, configs/lf_*.yaml), 3 label-free cavity-wedge heads
(3,000 steps), 3 shared label-free circuits on the refined per-segment features of up to 800 training windows, and the head reference statistics from 500 of them (same recipe as the adult pipeline).
score: every test window of the targets in the SAME view family (A4C: adult, ped_a4c, camus; short-axis: ped_psax, acdc): chain + per-video refinement with the source tracker, head score (-mean z of the break vs reference) and circuit score (oriented learned quantity), fused = equal-weight z-sum; the target's HUMAN ED outline
(consistent with the other matrix rows). Output reports/phase4/matrix/lf_{SOURCE}_{TARGET}.csv and lf_{SOURCE}_auroc.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.matrix_ours import FAMILY, get  # noqa: E402
from scripts.multibeat_eval import circuit_scores  # noqa: E402
from scripts.improve_s3_tpn import circ_score, train_circuits  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, ring_segments, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"


def part(family):
    return ring_segments if family == "sax" else a4c_segments


def refined(tracker, cyc, m):
    x = torch.from_numpy(cyc.astype(np.float32)).to(DEV); band = band_masks(m[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(tracker, x))
    return x, refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].to(DEV), lam_inc=20.0, lam_fold=100.0, ).detach(), band


def window(tracker, heads, cyc, m, family):
    x, D, band = refined(tracker, cyc, m); P = part(family); sg, U, V = P(m, band); wedge = P(m, m.astype(np.float32))[0]; Dn = D.cpu().numpy(); e = torch.from_numpy(m.astype(np.float32))[None, None].to(DEV)
    F = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1).astype(np.float32); brk = np.stack([np.linalg.norm(qtraj(h, cyc.astype(np.float32), wedge, Dn)[:, 1:] - qtraj(h, cyc.astype(np.float32), wedge, Dn)[:, :1], axis=-1) for h in heads]) if False else None
    Q = [qtraj(h, cyc.astype(np.float32), wedge, Dn) for h in heads]; brk = np.stack([np.linalg.norm(q[:, 1:] - q[:, :1], axis=-1) for q in Q]); return F, brk, float(warp(e, D[-1:]).sum() / e.sum())


def train_heads(tracker, cyc, ed, family, seed, steps=3000):
    torch.manual_seed(seed); P = part(family); seg = torch.from_numpy(np.stack([P(m, m.astype(np.float32))[0] for m in ed]).astype(np.float16)).to(DEV); C = torch.from_numpy(cyc).to(DEV); heads = LocalHeads("shared", 6, 4).to(DEV); opt = torch.optim.Adam(heads.parameters(), lr=3e-4); N, B = len(C), 8
    for step in range(steps):
        v = torch.randint(0, N, (B,)).tolist(); X = []
        with torch.no_grad():
            for b in v:
                x = C[b].float(); X.append((x[None] * sector_footprints(seg[b].float(), chain_fields(predict_fields(tracker, x))))[None])
        X = torch.cat(X); q = heads(X); qs = q.reshape(B * 6, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = torch.randint(0, 6, (1,)).item(); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(heads.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return heads.eval()


def tracker_of(src):
    name = f"lf_{src}_trk"; m = RegUNet(base=16, depth=3).to(DEV); m.load_state_dict(torch.load(f"runs/{name}/model.pt")); return m.eval()


def train(src):
    assert os.environ.get("TPN_NORMALS_ONLY") == "1", "label-free components are trained on normal hearts only"
    import subprocess
    if not Path(f"runs/lf_{src}_trk/model.pt").exists():
        subprocess.run([sys.executable, "scripts/train_tracker.py", f"configs/lf_{src}.yaml"], check=True, stdout=open(f"logs/matrix_lf_{src}_trk.log", "w"), stderr=subprocess.STDOUT)
    tracker = tracker_of(src); cyc, ed, ef, key = get(src, "train"); fam = FAMILY[src]; heads = []
    for s in range(3):
        p = Path(f"runs/lf_{src}_heads_s{s}/model.pt")
        if not p.exists():
            h = train_heads(tracker, cyc, ed, fam, s); p.parent.mkdir(parents=True, exist_ok=True); torch.save(h.state_dict(), p)
        h = LocalHeads("shared", 6, 4).to(DEV); h.load_state_dict(torch.load(p)); heads.append(h.eval())
    assert (ef >= 50).all(), "non-normal heart in the label-free training set"
    sub = np.random.default_rng(0).permutation(len(ed))[:800]; Fs, Bs, Cs, Ks = [], [], [], []
    for i in sub:
        if ed[i].sum() < 50:
            continue
        F, brk, r = window(tracker, heads, cyc[i], ed[i], fam); Fs.append(F); Bs.append(brk); Cs.append(r); Ks.append(key[i])
    Fs, Bs, Cs = np.stack(Fs), np.stack(Bs), np.array(Cs); circuits = train_circuits(Fs, Cs, np.array(Ks)); ref = np.random.default_rng(0).permutation(len(Bs))[:500]; mu, sd = Bs[ref].mean(0), Bs[ref].std(0) + 1e-6
    torch.save(dict(circuits=[(m.state_dict(), std, qmu, qsd, w, sign) for m, std, qmu, qsd, w, sign in circuits], mu=mu, sd=sd), f"runs/lf_{src}_circ.pt"); print("trained", src, len(Fs), flush=True)


def score(src):
    assert os.environ.get("TPN_ALLOW_TEST") == "1"; fam = FAMILY[src]; tracker = tracker_of(src); rows = []; rng = np.random.default_rng(0)
    if True:
        heads = []
        for s in range(3):
            h = LocalHeads("shared", 6, 4).to(DEV); h.load_state_dict(torch.load(f"runs/lf_{src}_heads_s{s}/model.pt")); heads.append(h.eval())
        ck = torch.load(f"runs/lf_{src}_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
        from src.models.segcircuit import make_model
        circuits = []
        for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
            m = make_model("shared", 6, f=4).to(DEV); m.load_state_dict(sdict); circuits.append((m.eval(), std, qmu, qsd, w, sign))
        circ = lambda F: circ_score(circuits, F)
    for tgt in ("adult", "ped_a4c", "camus", "ped_psax", "acdc"):
        if FAMILY[tgt] != fam:
            continue
        cy, em, e, grp = get(tgt, "test"); Fs, Hs = [], []
        for i in range(len(em)):
            if em[i].sum() < 50:
                Fs.append(np.zeros((6, 25, 4), np.float32)); Hs.append(np.nan); continue
            F, brk, r = window(tracker, heads, cy[i], em[i], fam); Fs.append(F); Hs.append(np.mean([-((brk[s] - mu[s]) / sd[s]).mean() for s in range(3)]))
        Hs = np.array(Hs); Cs = circ(np.stack(Fs)); Cs[np.isnan(Hs)] = np.nan; z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); d = pd.DataFrame(dict(heads=Hs, circuits=Cs, fused=z(Hs) + z(Cs), ef=e, group=grp))
        if tgt == "acdc":
            d = d.groupby("group").mean(numeric_only=True).reset_index()
        d.to_csv(f"reports/phase4/matrix/lf_{src}_{tgt}.csv", index=False); k = ((d.ef < 40) | (d.ef >= 50)).values; y = (d.ef < 40).values
        for col in ("heads", "circuits", "fused"):
            s = d[col].values.astype(float); ok = k & ~np.isnan(s); g = d["group"].values; ug = np.unique(g[ok]); bs = []
            for _ in range(500):
                gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((g == q) & ok)[0] for q in gg])
                if len(j) and y[j].min() != y[j].max():
                    bs.append(roc_auc_score(y[j], s[j]))
            rows.append(dict(source=src, target=tgt, method=col, auroc=round(roc_auc_score(y[ok], s[ok]), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), n=int(ok.sum()), n_abn=int(y[ok].sum())))
        print(src, "->", tgt, {r["method"]: r["auroc"] for r in rows if r["target"] == tgt}, flush=True)
    pd.DataFrame(rows).to_csv(f"reports/phase4/matrix/lf_{src}_auroc.csv", index=False)


def score_cross(src):
    """CROSS-VIEW cells (A4C <-> short-axis): the source-trained tracker, heads, circuits and reference statistics applied to a target of the other view family, with the TARGET's segment partition
    (A4C wedges along the long axis, or short-axis ring sectors); the 6-segment shapes match, the segment semantics do not, so this is a zero-shot cross-view test. Appends to lf_{src}_auroc.csv."""
    assert os.environ.get("TPN_ALLOW_TEST") == "1"; tracker = tracker_of(src); rows = []; rng = np.random.default_rng(0); heads = []
    for s_ in range(3):
        h = LocalHeads("shared", 6, 4).to(DEV); h.load_state_dict(torch.load(f"runs/lf_{src}_heads_s{s_}/model.pt")); heads.append(h.eval())
    ck = torch.load(f"runs/lf_{src}_circ.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
    from src.models.segcircuit import make_model
    circuits = []
    for sdict, std, qmu, qsd, w, sign in ck["circuits"]:
        m = make_model("shared", 6, f=4).to(DEV); m.load_state_dict(sdict); circuits.append((m.eval(), std, qmu, qsd, w, sign))
    for tgt in ("adult", "ped_a4c", "camus", "ped_psax", "acdc"):
        if FAMILY[tgt] == FAMILY[src]:
            continue
        cy, em, e, grp = get(tgt, "test"); Fs, Hs = [], []
        for i in range(len(em)):
            if em[i].sum() < 50:
                Fs.append(np.zeros((6, 25, 4), np.float32)); Hs.append(np.nan); continue
            F, brk, r = window(tracker, heads, cy[i], em[i], FAMILY[tgt]); Fs.append(F); Hs.append(np.mean([-((brk[s_] - mu[s_]) / sd[s_]).mean() for s_ in range(3)]))
        Hs = np.array(Hs); Cs = circ_score(circuits, np.stack(Fs)); Cs[np.isnan(Hs)] = np.nan; z = lambda a: (a - np.nanmean(a)) / np.nanstd(a); d = pd.DataFrame(dict(heads=Hs, circuits=Cs, fused=z(Hs) + z(Cs), ef=e, group=grp))
        if tgt == "acdc":
            d = d.groupby("group").mean(numeric_only=True).reset_index()
        d.to_csv(f"reports/phase4/matrix/lf_{src}_{tgt}.csv", index=False); k = ((d.ef < 40) | (d.ef >= 50)).values; y = (d.ef < 40).values
        for col in ("heads", "circuits", "fused"):
            s2 = d[col].values.astype(float); ok = k & ~np.isnan(s2); g = d["group"].values; ug = np.unique(g[ok]); bs = []
            for _ in range(500):
                gg = rng.choice(ug, len(ug)); j = np.concatenate([np.nonzero((g == q) & ok)[0] for q in gg])
                if len(j) and y[j].min() != y[j].max():
                    bs.append(roc_auc_score(y[j], s2[j]))
            rows.append(dict(source=src, target=tgt, method=col, auroc=round(roc_auc_score(y[ok], s2[ok]), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), n=int(ok.sum()), n_abn=int(y[ok].sum())))
        print(src, "->", tgt, "(cross-view)", {r["method"]: r["auroc"] for r in rows if r["target"] == tgt}, flush=True)
    old = pd.read_csv(f"reports/phase4/matrix/lf_{src}_auroc.csv"); old = old[[FAMILY[t] == FAMILY[src] for t in old.target]]; pd.concat([old, pd.DataFrame(rows)]).to_csv(f"reports/phase4/matrix/lf_{src}_auroc.csv", index=False)


if __name__ == "__main__":
    {"train": train, "score": score, "cross": score_cross}[sys.argv[1]](sys.argv[2])
