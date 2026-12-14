"""Round 5, ideas 1 and 5 (reports/improve2/PREREG_ROUND5.md). Usage: python -m scripts.round5_reader MODE N
A frame x tracked-footprint READER: shared Noether head (q, K=4) on each of the 6 cavity-wedge footprints and frame -> ONE temporal-conv circuit with the same weights for every segment (Penrose replication) ->
mean over segments -> (optionally with the tracker's tracked ratio) -> scalar. Frozen tracker; labelled ED->ES windows with the human ED outline (cheap development setting); adult TRAIN 2,500 / VAL 1,275.
 MODE r1_scratch / r1_pre : IDEA 1, EF-supervised (L1 on EF/100) with N labels; tracker = trkW_all (direct fields), the tracked ratio is an input; heads random vs initialised from the label-free Noether run (lna_shared_cavity_s0).
 MODE r1res_pre / r1res_scratch : RESIDUAL version of idea 1 (EF = 1 - r^1.5 + g(appearance), g zero-initialised; exploratory follow-up added after the first result).
 MODE r5_pre / r5_scratch : IDEA 5, label-free co-training: appearance-only student (no ratio input, no EF) trained to predict the UNSUPERVISED refined tracker's tracked ratio (cached fields_adult_*, feats_adultW_*); N ignored (all 2,500).
Scores: val AUROC EF<40 vs >=50 (dev/check/full) of the reader (-EF or the student) and, for idea 5, of z(ratio) + z(student); paired bootstrap vs the tracker ratio. Appends reports/improve2/round5_reader.csv. TEST untouched."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.metrics.segfeatures import a4c_segments  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


class Reader(nn.Module):
    def __init__(self, use_ratio, res=False):
        super().__init__(); self.heads = LocalHeads("shared", 6, 4); self.use_ratio = use_ratio; self.res = res
        self.enc = nn.Sequential(nn.Conv1d(4, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 5, padding=2), nn.GELU()); self.out = nn.Sequential(nn.Linear(64 + int(use_ratio and not res), 32), nn.GELU(), nn.Linear(32, 1))
        if res:  # RESIDUAL: EF = (1 - r^1.5) + g(appearance), g starts at exactly zero so the reader starts as the plain ratio
            nn.init.zeros_(self.out[2].weight); nn.init.zeros_(self.out[2].bias)

    def forward(self, X, ratio=None):  # X (B,S,T,H,W)
        q = self.heads(X); B, S, T, K = q.shape; h = self.enc(q.reshape(B * S, T, K).permute(0, 2, 1)); z = torch.cat([h.mean(2), h.amax(2)], 1).reshape(B, S, 64).mean(1)
        if self.res:
            return (1 - ratio.clamp_min(1e-3) ** 1.5) + self.out(z)[:, 0]
        return self.out(torch.cat([z, ratio[:, None]], 1) if self.use_ratio else z)[:, 0]


def prep(x, m, D):  # x (T,H,W) cuda, m (H,W) bool np, D (T,2,H,W) cuda -> footprint video (S,T,H,W), tracked ratio
    seg = torch.from_numpy(a4c_segments(m, m.astype(np.float32))[0]).cuda(); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
    return x[None] * sector_footprints(seg, D), warp(e, D[-1:]).sum() / e.sum()


def main(mode, n_lab=2500):
    n_lab = int(n_lab); torch.manual_seed(0); np.random.seed(0); r1 = mode.startswith("r1"); res = mode.startswith("r1res"); pre = mode.endswith("pre"); cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}
    tr, va = load(cfg, "TRAIN", 2500), load(cfg, "VAL", 1300); N, nv = len(tr["ef"]), len(va["ef"])
    if r1:
        cfgp = Path("runs/trkW_all/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); trk = RegUNet(base=bb, depth=dd).cuda(); trk.load_state_dict(torch.load("runs/trkW_all/model.pt")); trk.eval()
        fields = lambda split, i, x: direct_fields(trk, x); target = tr["ef"] / 100.0
    else:
        FT, FV = dict(np.load("data/cache/fields_adult_train.npz")), dict(np.load("data/cache/fields_adult_val.npz")); CT, CV = np.load("data/cache/feats_adultW_train.npz", allow_pickle=True)["cav"][:, -1], np.load("data/cache/feats_adultW_val.npz", allow_pickle=True)["cav"][:, -1]
        fields = lambda split, i, x: torch.from_numpy((FT if split == "tr" else FV)["fields"][i].astype(np.float32)).cuda(); target = CT
    net = Reader(use_ratio=r1, res=res).cuda()
    if pre:
        net.heads.load_state_dict(torch.load("runs/lna_shared_cavity_s0/model.pt"))
    lab = np.random.default_rng(0).permutation(N)[:n_lab] if r1 else np.arange(N); steps = int(os.environ.get('TPN_STEPS', 0)) or (min(1500, 6 * len(lab)) if r1 else 1500); opt = torch.optim.AdamW(net.parameters(), lr=float(os.environ.get('TPN_LR', 3e-4)), weight_decay=1e-4); B = int(os.environ.get('TPN_B', 8))
    for step in range(1, steps + 1):
        ids = np.random.choice(lab, B); X, R = [], []
        with torch.no_grad():
            for i in ids:
                x = torch.from_numpy(tr["cycle"][i].astype(np.float32)).cuda(); xs, r = prep(x, tr["ed"][i], fields("tr", int(i), x)); X.append(xs); R.append(r)
        X = torch.stack(X); R = torch.stack(R).float(); y = torch.from_numpy(target[ids]).float().cuda(); pred = net(X, R if r1 else None); loss = (pred - y).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(mode, n_lab, step, "loss %.4f" % loss.item(), flush=True)
    net.eval(); P, RV = np.zeros(nv), np.zeros(nv)
    with torch.no_grad():
        for i in range(0, nv, 8):
            X, R = [], []
            for j in range(i, min(i + 8, nv)):
                x = torch.from_numpy(va["cycle"][j].astype(np.float32)).cuda(); xs, r = prep(x, va["ed"][j], fields("va", j, x)); X.append(xs); R.append(r)
            R = torch.stack(R).float(); P[i:i + len(X)] = net(torch.stack(X), R if r1 else None).cpu().numpy(); RV[i:i + len(X)] = R.cpu().numpy()
    ef = va["ef"]; k = (ef < 40) | (ef >= 50); y = ef < 40; idx = np.arange(nv); z = lambda a: (a - a.mean()) / a.std()
    S = {"tracker ratio": RV if r1 else CV, "reader" if r1 else "student alone": (-P if r1 else P)}
    if not r1:
        S["ratio + student (z-sum)"] = z(CV) + z(P)
    rng = np.random.default_rng(0); ii = np.nonzero(k)[0]; bi = [rng.choice(ii, len(ii)) for _ in range(1000)]; base = S["tracker ratio"]; rows = []
    for nm, s in S.items():
        d = [roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], base[j]) for j in bi if y[j].min() != y[j].max()]; au = lambda sel: roc_auc_score(y[sel & k], s[sel & k])
        rows.append(dict(mode=mode + os.environ.get('TPN_TAG', ''), n_labels=n_lab if r1 else "none", score=nm, dev=round(au(idx % 2 == 0), 3), check=round(au(idx % 2 == 1), 3), full=round(au(idx >= 0), 3), paired_vs_ratio=round(float(np.mean(d)), 3), lo=round(float(np.percentile(d, 2.5)), 3), hi=round(float(np.percentile(d, 97.5)), 3)))
    df = pd.DataFrame(rows); df.to_csv("reports/improve2/round5_reader.csv", mode="a", header=not os.path.exists("reports/improve2/round5_reader.csv"), index=False); pd.set_option("display.width", 220); print(df.to_string(index=False))
    np.savez(f"data/cache/round5_reader_{mode}_{n_lab}.npz", pred=P, ratio=RV, ef=ef)


if __name__ == "__main__":
    main(*sys.argv[1:3])
