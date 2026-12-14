"""(variant NL: n_long slabs per wall, one shared head over 2*NL wedges) Penrose replication applied to the actual Noether heads (plan Phase 2): shared (one head copied to all 6 cavity wedges) vs independent (6 heads) vs grown (start shared; split a group in two by 2-means of its segments' mean conserved quantities, init both copies from the parent + noise, fine-tune, keep only if the held-out conservation loss improves by >3%; max 3 rounds / 6 heads). Trained on NORMAL adult windows with the v2 tracker (fields precomputed), same losses as scripts.matrix_labelfree.train_heads, at 10 / 25 / 100% of 300 windows, seed 0.
Evaluation: adult VAL (first 700 videos) AUROC EF<40 vs >=50 of the head score (-mean z of the break vs training reference); HMC-QU A4C regional AUROC (MI segment vs non-MI, recording mean removed; reference heads 0.648 for 3-seed v2 ensemble).
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.penrose_heads"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_labelfree import part  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from scripts.train_baseline import band_masks  # noqa: E402
import os
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load, predict_fields  # noqa: E402
from scripts.v2_hc_train import tracker_v2  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"; auc = lambda y, s: float(roc_auc_score(y, s)); SEEDMODE = os.environ.get("SEEDMODE") == "1"; SEED = int(os.environ.get("SEED", "0"))
import yaml as _y
from src.models.unet import RegUNet as _R
_tn = "b32d4_edonly_s4000" if SEED == 0 else f"b32d4_edonly_s4000_seed{SEED}"; _c = _y.safe_load(open(f"runs/{_tn}/config.yaml")); trk = _R(base=_c["base"], depth=_c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{_tn}/model.pt")); trk.eval(); NL = int(os.environ.get("NL", "3")); NSEG = 2 * NL
def P(m, w):
    seg, u, v = segment_masks(m, (np.asarray(w) > 0).astype(np.float32) if w.dtype != np.float32 else (np.asarray(w) > 0).astype(np.float32), NL); return seg, None, None


class GroupHeads(LocalHeads):
    def __init__(self, groups):
        torch.nn.Module.__init__(self); self.kind = "group"; self.n_seg = NSEG; self.groups = [list(g) for g in groups]; self.gi = {s: i for i, g in enumerate(self.groups) for s in g}; self.heads = torch.nn.ModuleList([ConsHead(k=4) for _ in self.groups])

    def head_for(self, s):
        return self.heads[self.gi[s]]


@torch.no_grad()
def make_X(win, m):
    x = torch.from_numpy(np.asarray(win, np.float32)).to(DEV); seg = torch.from_numpy(P(m, m.astype(np.float32))[0]).to(DEV); D = chain_fields(predict_fields(trk, x)); return (x[None] * sector_footprints(seg, D)).half()  # (6,T,H,W)


def losses(h, X, s_idx=None, sens=True):
    q = h(X.float()); B = X.shape[0]; qs = q.reshape(B * NSEG, q.shape[2], -1); cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); loss = 10.0 * cons + variance_target(qs) + decorrelation(qs)
    if sens:
        s_idx = int(torch.randint(0, NSEG, (1,)).item()) if s_idx is None else s_idx; fr = X[:, s_idx].float().reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV); hinge, inv = sensitivity_losses(h.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25); loss = loss + hinge + inv
    return loss


def train(h, Xtr, steps, lr=3e-4, seed=0):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(h.parameters(), lr=lr)
    for _ in range(steps):
        b = torch.randint(0, len(Xtr), (8,), generator=g); loss = losses(h, Xtr[b.to(DEV)]); opt.zero_grad(); loss.backward(); opt.step()
    return h


@torch.no_grad()
def heldout(h, Xva):
    return float(np.mean([losses(h, Xva[i:i + 8], sens=False).item() for i in range(0, len(Xva), 8)]))


def grow(Xtr, Xva, steps, seed):
    h = train(GroupHeads([range(NSEG)]).to(DEV), Xtr, steps, seed=seed)
    for rnd in range(3):
        new_groups = []; changed = False
        for gi, g in enumerate(h.groups):
            if len(g) < 2 or len(h.groups) + sum(1 for _ in new_groups) >= 6:
                new_groups.append(g); continue
            with torch.no_grad():
                q = h(Xtr[:64].float()).mean((0, 2)).cpu().numpy()  # (6,K)
            lab = KMeans(2, n_init=5, random_state=seed).fit_predict(q[g]); ga = [s for s, l in zip(g, lab) if l == 0]; gb = [s for s, l in zip(g, lab) if l == 1]
            if not ga or not gb:
                new_groups.append(g); continue
            others = [x for j, x in enumerate(h.groups) if j != gi]; cand = GroupHeads(others + [ga, gb]).to(DEV)
            for j, x in enumerate(others):
                cand.heads[j].load_state_dict(h.heads[h.groups.index(x)].state_dict())
            for j in (len(others), len(others) + 1):
                cand.heads[j].load_state_dict(h.heads[gi].state_dict()); [p.data.add_(0.02 * torch.randn_like(p)) for p in cand.heads[j].parameters()]
            cand = train(cand, Xtr, steps // 3, seed=seed + 1)
            if heldout(cand, Xva) < 0.97 * heldout(h, Xva):
                h = cand; changed = True; break
            new_groups.append(g)
        if not changed:
            break
    return h


@torch.no_grad()
def brk_of(h, X):
    q = h(X[None].float())[0]; return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy()  # (6,T-1)


cyc, ed, ef, _ = get("adult", "train"); rng = np.random.default_rng(SEED); idx = [i for i in rng.permutation(len(ed)) if ed[i].sum() >= 50][:400]
Xall = torch.stack([make_X(cyc[i], ed[i]) for i in idx]).cpu(); Xtr_all, Xva = Xall[:300].to(DEV), Xall[300:].to(DEV); print("train windows cached", Xtr_all.shape, flush=True)
dv = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); vsel = [i for i in range(len(dv["ef"])) if dv["ed"][i].sum() >= 50][:700]; efv = dv["ef"][vsel].astype(float)
XV = [make_X(dv["cycle"][i], dv["ed"][i]).cpu() for i in vsel]; print("val cached", len(XV), flush=True)
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; n = len(L); cent = f["cent"][ok]
XH = [make_X(win[i], edm[i]).cpu() for i in range(n)]; A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
print("hmcqu cached", n, flush=True); res = {}
SH = os.environ.get('SHAREDONLY') == '1'; SAVE = {}
for frac in ((1.0,) if (NL != 3 or SH) else (0.1, 0.25, 1.0)):
    Xtr = Xtr_all[:max(int(300 * frac), 16)]
    for kind in (("shared",) if (NL != 3 or SH) else ("shared", "independent", "grown")):
      for seed in ([SEED] if SEEDMODE else (range(3) if SH else [0])):
        torch.manual_seed(seed); steps = 1500
        h = train(GroupHeads([range(NSEG)]).to(DEV), Xtr, steps, seed=seed) if kind == "shared" else (train(GroupHeads([[s] for s in range(NSEG)]).to(DEV), Xtr, steps, seed=seed) if kind == "independent" else grow(Xtr, Xva, steps, 0))
        h.eval(); B = np.stack([brk_of(h, Xtr[i]) for i in range(min(len(Xtr), 200))]); mu, sd = B.mean(0), B.std(0) + 1e-6
        Hs = np.array([-((brk_of(h, x.to(DEV)) - mu) / sd).mean() for x in XV]); m = (efv < 40) | (efv >= 50); a_val = auc(efv[m] < 40, Hs[m])
        HS = np.stack([-((brk_of(h, x.to(DEV)) - mu) / sd).mean(1) for x in XH]); HS6 = np.stack([np.concatenate([np.array_split(HS[i, :NL], 3)[k].mean(0, keepdims=True) for k in range(3)] + [np.array_split(HS[i, NL:], 3)[k].mean(0, keepdims=True) for k in range(3)]) for i in range(len(HS))]) if NL != 3 else HS; al = np.take_along_axis(HS6, A, 1); rel = al - al.mean(1, keepdims=True); a_reg = auc(L.ravel(), rel.ravel())
        SAVE[f"seed{seed}"] = (Hs, al); res[f"{kind}|{frac}|{seed}"] = dict(n_heads=len(h.groups), val_auroc=round(a_val, 3), hmcqu_regional=round(a_reg, 3)); print(f"frac {frac:4.2f} {kind:12s} heads {len(h.groups)} | adult VAL {a_val:.3f} | HMC-QU regional {a_reg:.3f}", flush=True)
json.dump(res, open(f"reports/phase3/penrose_heads_NL{NL}" + (f"_s{SEED}" if SEEDMODE else "") + ".json", "w"), indent=1)
if SAVE:
    np.savez(f"reports/phase3/penrose_heads_scores_NL{NL}" + (f"_s{SEED}" if SEEDMODE else "") + ".npz", val=np.stack([v[0] for v in SAVE.values()]), hm=np.stack([v[1] for v in SAVE.values()]), efv=efv, L=L)
