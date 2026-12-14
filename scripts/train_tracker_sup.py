"""Improvement S2: ED-ANCHORED tracker trained with labels. Usage: python -m scripts.train_tracker_sup NAME MODE [STEPS] [DATASET]
The network maps (frame t, frame 0) -> displacement of the ED frame to frame t directly (no chaining), trained with local NCC + smoothness + wall-ring incompressibility on random t, and at the labelled ES frame (t = last):
  MODE sup : supervised by the human ES outline: soft-Dice(warp(ED mask), ES mask) + L1 of the tracked area ratio vs the true ES/ED ratio   (uses ES outlines)
  MODE weak: supervised by EF ONLY: L1 of the tracked ES/ED area ratio vs (1-EF/100)^(2/3)                                             (no ES outline, no Dice)
  MODE none: unsupervised control (same architecture and losses without the label terms)
The ED outline (cavity mask of frame 0) is used in training only to carry the label terms and the ring region. Evaluation (val, human ED outline): Dice of warped ED vs ES, fraction of true shrinkage recovered, AUROC of the
tracked cavity ratio (EF<40 vs >=50; dev/check halves). TEST untouched. Output runs/NAME/model.pt, reports/improve2/trk_NAME.txt"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.losses.registration import incompressibility, ncc, smoothness  # noqa: E402
from src.metrics.tracking import dice  # noqa: E402
from src.metrics.segfeatures import a4c_segments  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


def soft_dice(p, m, eps=1.0):
    return 1 - ((2 * (p * m).sum((1, 2, 3)) + eps) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def evaluate(model, va, name):
    model.eval(); n = len(va["ef"]); ratio = np.zeros(n); true = va["es"].sum((1, 2)) / np.maximum(va["ed"].sum((1, 2)), 1); dd = []
    for i in range(0, n, 32):
        sl = slice(i, i + 32); c = torch.from_numpy(va["cycle"][sl].astype(np.float32)).cuda(); mov, fix = c[:, 0:1], c[:, -1:]
        d = model(torch.cat([fix, mov], 1)); e = torch.from_numpy(va["ed"][sl].astype(np.float32))[:, None].cuda(); w = warp(e, d)
        ratio[sl] = (w.sum((1, 2, 3)) / e.sum((1, 2, 3)).clamp_min(1)).cpu().numpy(); dd += [dice(w[j, 0].cpu().numpy() > 0.5, va["es"][i + j]) for j in range(len(w))]
    ef = va["ef"]; k = (ef < 40) | (ef >= 50); au = lambda ii: roc_auc_score(ef[ii][k[ii]] < 40, ratio[ii][k[ii]])
    ev, od, al = np.arange(0, n, 2), np.arange(1, n, 2), np.arange(n)
    r = dict(dice=round(float(np.mean(dd)), 3), recovered=round(float((1 - ratio).mean() / (1 - true).mean()), 3), auroc_dev=round(au(ev), 3), auroc_check=round(au(od), 3), auroc_full=round(au(al), 3), mean_ratio=round(float(ratio.mean()), 3), mean_true=round(float(true.mean()), 3))
    model.train(); Path("reports/improve2").mkdir(parents=True, exist_ok=True); open(f"reports/improve2/trk_{name}.txt", "a").write(str(r) + "\n"); return r


def main(name, mode, steps=6000, dataset="echonet"):
    steps = int(steps); seed = int(os.environ.get('TPN_SEED', 0)); base, depth = int(os.environ.get('TPN_BASE', 16)), int(os.environ.get('TPN_DEPTH', 3)); torch.manual_seed(seed); np.random.seed(seed); cfg = {"dataset": dataset, "data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}
    lam_inc = float(os.environ.get('TPN_LINC', 20)); lam_cyc = float(os.environ.get('TPN_CYC', 0)); lam_head = float(os.environ.get('TPN_HEADLOSS', 0)); head_run = os.environ.get('TPN_HEADS', 'lna_shared_wall_s0'); foot = 'wall' if 'wall' in head_run else 'cavity'
    n_tr = 7000 if dataset == "echonet" else 3100
    tr = load(cfg, "TRAIN", n_tr); va = load(cfg, "VAL", 1300 if dataset == "echonet" else 480); C = torch.from_numpy(tr["cycle"]); ED = torch.from_numpy(tr["ed"]); ES = torch.from_numpy(tr["es"]); EF = torch.from_numpy(tr["ef"]).float()
    ring = torch.from_numpy(band_masks(tr["ed"], 7)); n, T = C.shape[:2]; heads = None
    if lam_head > 0:
        heads = LocalHeads('shared', 6, 4).cuda(); heads.load_state_dict(torch.load(f'runs/{head_run}/model.pt')); heads.eval(); [p_.requires_grad_(False) for p_ in heads.parameters()]
        SEG = torch.from_numpy(np.stack([a4c_segments(tr['ed'][i], ring[i].numpy() if foot == 'wall' else tr['ed'][i].astype(np.float32))[0] for i in range(len(ring))]).astype(np.float16))
    model = RegUNet(base=base, depth=depth).cuda(); opt = torch.optim.Adam(model.parameters(), lr=3e-4); t0 = time.time()
    for step in range(1, steps + 1):
        B = 32; v = torch.randint(0, n, (B,)); last = torch.rand(B) < 0.5; t = torch.where(last, torch.full((B,), T - 1), torch.randint(1, T, (B,)))
        mov = C[v, 0].float()[:, None].cuda(); fix = C[v, t].float()[:, None].cuda(); d = model(torch.cat([fix, mov], 1))
        loss = ncc(warp(mov, d), fix) + smoothness(d) + lam_inc * incompressibility(d, ring[v][:, None].cuda())
        if lam_cyc > 0:  # ED -> frame t -> ED must return every pixel to itself
            d_b = model(torch.cat([mov, fix], 1)); loss = loss + ncc(warp(fix, d_b), mov) + lam_cyc * (compose(d_b, d) ** 2).mean()
        if heads is not None:  # frozen Noether heads: q of the tracked footprint should be conserved between ED and frame t
            sg = SEG[v].float().cuda(); fp0 = sg[:, :, None]; fpt = torch.stack([warp(sg[:, s_:s_ + 1], d)[:, 0] for s_ in range(6)], 1)[:, :, None]
            xs = torch.cat([mov[:, None] * fp0, fix[:, None] * fpt], 2); qq = heads(xs); loss = loss + lam_head * ((qq[:, :, 1] - qq[:, :, 0]) ** 2).mean()
        if mode != "none":
            sel = last.nonzero().flatten()
            if len(sel):
                e = ED[v[sel]].float()[:, None].cuda(); w = warp(e, d[sel.cuda()]); ratio = w.sum((1, 2, 3)) / e.sum((1, 2, 3)).clamp_min(1)
                if mode == "sup":
                    es = ES[v[sel]].float()[:, None].cuda(); loss = loss + 2.0 * soft_dice(w, es) + 5.0 * (ratio - es.sum((1, 2, 3)) / e.sum((1, 2, 3)).clamp_min(1)).abs().mean()
                else:
                    loss = loss + 5.0 * (ratio - (1 - EF[v[sel]].cuda() / 100) ** (2 / 3)).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1500 == 0 or step == steps:
            print(step, f"loss {loss.item():.3f}", evaluate(model, va, name), f"[{time.time()-t0:.0f}s]", flush=True)
    Path(f"runs/{name}").mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), f"runs/{name}/model.pt"); open(f"runs/{name}/cfg.txt", "w").write(f"{base} {depth}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
