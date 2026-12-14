"""Our method TRAINED ON CAMUS (A4C, ED->ES half beat), 5-fold cross-fit over the 450 TRAIN+VAL patients; the official TEST split is not touched.
Usage: python -m scripts.camus_cv FOLD [FOLD ...]      (fold 0-4; writes data/cache/camus_cv/fold{f}.npz, skips finished folds)
Per fold, everything is retrained on the other 4 folds (A) and scored on the held-out fold (E); no EF label is used in training:
  1. segmentation net (SegUNet base 32 depth 4) from 100 human ED outlines of A  -> predicted ED/ES masks for A
  2. tracker (RegUNet) trained on A with predicted masks (wall-only ring incompressibility)
  3. local cavity heads (3 seeds) and refined tracked fields -> per-segment features -> Penrose shared circuits (3 seeds) on A
  4. reference break statistics (A windows) -> scores on E: cavity heads, circuits, fused, plus the tracker-only cavity ratio
Scores on E are made both with the PREDICTED ED outline (automatic) and the HUMAN ED outline (development protocol). Single beat only (CAMUS has half beats)."""
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.p2_circuits import DEV, STEPS, Std, patient_split, train  # noqa: E402
from scripts.train_baseline import band_masks, pen_masks, predict_fields  # noqa: E402
from scripts.train_seg import augment, dice_loss, std_frames  # noqa: E402
from src.losses.conservation import decorrelation, sensitivity_losses, variance_target  # noqa: E402
from src.losses.registration import incompressibility, ncc, smoothness  # noqa: E402
from src.metrics.segfeatures import a4c_segments, cavity_wedge_features, segment_features  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

OUT = Path("data/cache/camus_cv"); NFOLD = 5; N_OUTLINES = 100


def load_all():
    z = [np.load(f"data/cache/camus_{s}_4ch.npz") for s in ("train", "val")]
    return {k: np.concatenate([a[k] for a in z]) for k in ("cycle", "ed", "es", "ef", "quality", "names")}


def folds(n):
    return np.random.default_rng(0).permutation(n) % NFOLD


def train_seg(cyc0, ed, steps=4000, seed=0):
    torch.manual_seed(seed); net = SegUNet(base=32, depth=4).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    X = torch.from_numpy(cyc0.astype(np.float16)).to(DEV); M = torch.from_numpy(ed).to(DEV).half()
    for step in range(steps):
        i = torch.randint(0, len(X), (32,), device=DEV); x, m = augment(std_frames(X[i].float()[:, None]), M[i].float()[:, None]); logit = net(x)
        loss = F.binary_cross_entropy_with_logits(logit, m) + dice_loss(logit, m); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def seg_masks(net, cyc):
    """cyc (N,T,H,W) -> predicted largest-component masks at the first and last frame, (N,2,H,W) bool."""
    out = []
    for c in cyc:
        x = std_frames(torch.from_numpy(c[[0, -1]].astype(np.float32)).to(DEV)[:, None]); m = (torch.sigmoid(net(x)) > 0.5)[:, 0].cpu().numpy()
        out.append(np.stack([largest_component(m[0]), largest_component(m[1])]))
    return np.stack(out)


def train_tracker(cyc, ed, es, steps=4000, seed=0):
    torch.manual_seed(seed); C = torch.from_numpy(cyc); pm = torch.from_numpy(pen_masks(ed, es, 7, wall_only=True)); n, T = C.shape[:2]
    model = RegUNet(base=16, depth=3).to(DEV); opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    for step in range(steps):
        v = torch.randint(0, n, (64,)); s = (torch.rand(64) * (T - 1)).long(); mov = C[v, s].float()[:, None].to(DEV); fix = C[v, s + 1].float()[:, None].to(DEV)
        d = model(torch.cat([fix, mov], 1)); loss = ncc(warp(mov, d), fix) + smoothness(d) + 20.0 * incompressibility(d, pm[v][:, None].to(DEV))
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def train_heads(tracker, cyc, ed, seed, steps=3000):
    torch.manual_seed(seed); seg = torch.from_numpy(np.stack([a4c_segments(m, m.astype(np.float32))[0] for m in ed]).astype(np.float16)).to(DEV)
    C = torch.from_numpy(cyc).to(DEV); heads = LocalHeads("shared", 6, 4).to(DEV); opt = torch.optim.Adam(heads.parameters(), lr=3e-4); N, B = len(C), 8
    for step in range(steps):
        v = torch.randint(0, N, (B,)).tolist(); X = []
        with torch.no_grad():
            for b in v:
                x = C[b].float(); X.append((x[None] * sector_footprints(seg[b].float(), chain_fields(predict_fields(tracker, x))))[None])
        X = torch.cat(X); q = heads(X); qs = q.reshape(B * 6, q.shape[2], -1)
        cons = ((qs[:, 1:] - qs[:, :-1]) ** 2).mean(); s_idx = torch.randint(0, 6, (1,)).item(); fr = X[:, s_idx].reshape(-1, 1, *X.shape[-2:]); sel = torch.randint(0, fr.shape[0], (32,), device=DEV)
        hinge, inv = sensitivity_losses(heads.head_for(s_idx), fr[sel], warp, torch.ones(q.shape[-1], device=DEV), 0.25)
        loss = 10.0 * cons + variance_target(qs) + decorrelation(qs) + hinge + inv; opt.zero_grad(); loss.backward(); opt.step()
    return heads.eval()


def window(tracker, heads, cyc, mask):
    """One ED->ES window: refined fields, per-segment features (6,T,4), head breaks (3,6,T-1), tracked cavity ratio."""
    band = band_masks(mask[None], 7)[0]; x = torch.from_numpy(cyc.astype(np.float32)).to(DEV)
    with torch.no_grad():
        D = chain_fields(predict_fields(tracker, x))
    D = refine(x, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].to(DEV), lam_inc=20.0, lam_fold=100.0)
    sg, U, V = a4c_segments(mask, band); wedge = a4c_segments(mask, mask.astype(np.float32))[0]
    Fe = np.concatenate([segment_features(D, sg, U, V), cavity_wedge_features(D, wedge)], -1); Dn = D.cpu().numpy(); brk = []
    for h in heads:
        Q = qtraj(h, cyc, wedge, Dn); brk.append(np.linalg.norm(Q[:, 1:] - Q[:, :1], axis=-1))
    e = torch.from_numpy(mask.astype(np.float32))[None, None].to(DEV)
    return Fe.astype(np.float32), np.stack(brk), float(warp(e, D[-1:]).sum() / e.sum())


def run_fold(f, D, A=None, E=None, out=None):
    """Default: cross-fit fold f. With A and E given (index arrays into D): one fit on A, scored on E (used for the final TEST run, scripts/camus_test.py)."""
    t0 = time.time()
    if A is None:
        fo = folds(len(D["ef"])); A = np.nonzero(fo != f)[0]; E = np.nonzero(fo == f)[0]
    log = lambda s: print(f"[fold {f} {time.time()-t0:.0f}s] {s}", flush=True)
    sub = np.random.default_rng(f).permutation(A)[:N_OUTLINES]; net = train_seg(D["cycle"][sub][:, 0], D["ed"][sub]); log("segmentation net trained")
    pa = seg_masks(net, D["cycle"][A]); ok = (pa[:, 0].sum((1, 2)) > 200) & (pa[:, 1].sum((1, 2)) > 200); A = A[ok]; pa = pa[ok]; log(f"train patients with usable predicted masks {ok.sum()}/{len(ok)}")
    tracker = train_tracker(D["cycle"][A], pa[:, 0], pa[:, 1]); log("tracker trained")
    heads = [train_heads(tracker, D["cycle"][A], pa[:, 0], s) for s in range(3)]; log("heads trained")
    FA, BA, CA = zip(*[window(tracker, heads, D["cycle"][a], pa[k, 0]) for k, a in enumerate(A)]); FA, BA, CA = np.stack(FA), np.stack(BA), np.array(CA); log("train windows done")
    mu, sd = BA.mean(0), BA.std(0) + 1e-6; circuits = []
    for seed in range(3):
        fit, inner = patient_split(D["names"][A], np.arange(len(A)), 0.2, np.random.default_rng(seed + 100)); std = Std(FA[fit]); T_ = lambda a: torch.from_numpy(std(a)).float().to(DEV)
        torch.manual_seed(seed); m = make_model("shared", 6, f=4).to(DEV); train(m, T_(FA[fit]), T_(FA[inner]), STEPS)
        with torch.no_grad():
            qf = m(T_(FA[fit]))[1].cpu().numpy()
        qmu = qf.mean(0, keepdims=True); qsd = qf.std((0, 1)) + 1e-6; zf = (qf - qmu) / qsd; pooled = zf.reshape(-1, zf.shape[-1]); w = np.linalg.svd(pooled - pooled.mean(0), full_matrices=False)[2][0]
        sign = np.sign(np.corrcoef((zf @ w).mean(1), 1 - CA[fit])[0, 1]); circuits.append((m, std, qmu, qsd, w, sign))
    log("circuits trained"); res = dict(idx=E, ef=D["ef"][E], quality=D["quality"][E], n_train=len(A))
    pe = seg_masks(net, D["cycle"][E]); res["pred_area_ed"] = pe[:, 0].sum((1, 2)); res["human_dice_ed"] = np.array([(2 * (pe[k, 0] & D["ed"][e]).sum() / max(pe[k, 0].sum() + D["ed"][e].sum(), 1)) for k, e in enumerate(E)])
    for tag in ("pred", "hum"):
        heads_s, circ_s, cav_s = [], [], []
        for k, e in enumerate(E):
            mask = pe[k, 0] if tag == "pred" else D["ed"][e]
            if mask.sum() < 200:
                heads_s.append(np.nan); circ_s.append(np.nan); cav_s.append(np.nan); continue
            Fe, brk, cav = window(tracker, heads, D["cycle"][e], mask); heads_s.append(np.mean([-((brk[s] - mu[s]) / sd[s]).mean() for s in range(3)])); cav_s.append(cav); cs = []
            for m, std, qmu, qsd, w, sign in circuits:
                with torch.no_grad():
                    q = m(torch.from_numpy(std(Fe[None])).float().to(DEV))[1].cpu().numpy()
                cs.append(-float(sign) * (((q - qmu) / qsd) @ w).mean(1)[0])
            circ_s.append(np.mean(cs))
        res[f"heads_{tag}"], res[f"circuits_{tag}"], res[f"cavity_ratio_{tag}"] = np.array(heads_s), np.array(circ_s), np.array(cav_s)
    OUT.mkdir(parents=True, exist_ok=True); np.savez(out or OUT / f"fold{f}.npz", **res); log("fold done")


if __name__ == "__main__":
    D = load_all()
    for f in map(int, sys.argv[1:]):
        if not (OUT / f"fold{f}.npz").exists():
            run_fold(f, D)
