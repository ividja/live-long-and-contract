"""Figure 4 with two clear normal and two clear abnormal examples per row (HMC-QU: no infarct / infarct; EchoNet: EF 58-70 % / EF < 30 %). Uses the SAVED heads (runs/fig4_heads_s*.pt) and trackers; no training.
Selection by a fixed rule on the 5-seed head scores (reported in the caption, NOT random): HMC-QU abnormal = the two infarct recordings (1-3 of 6 segments) with the highest within-recording AUROC, normal = the two no-infarct recordings with the lowest mean peak deficit; EchoNet: pool of 80 random test windows per group (fixed seed), abnormal = highest mean peak deficit, normal = lowest (seed-0 head).
Writes reports/hmcqu/fig4_cache2.npz. Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.fig4_select"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import get  # noqa: E402
from scripts.seg_ed_matrix import load_model  # noqa: E402
from scripts.train_baseline import predict_fields  # noqa: E402
from src.metrics.strain import segment_masks  # noqa: E402
from src.models.conservation import ConsHead  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

DEV = "cuda"
W = np.load("data/cache/hmcqu_windows.npz"); win, edm = W["win"], W["ed"]; f = np.load("data/cache/hmcqu_feats_r100.npz", allow_pickle=True); ok = f["ok"]; L = f["labels"][ok]; cent = f["cent"][ok]; n = len(L); A = np.zeros((n, 6), int)
for r in range(n):
    cx = cent[r, :, 0].mean(); right = np.nonzero(cent[r, :, 0] > cx)[0]; left = np.nonzero(cent[r, :, 0] <= cx)[0]
    if len(right) != 3 or len(left) != 3:
        right, left = np.arange(3, 6), np.arange(0, 3)
    y = cent[r, :, 1]; A[r] = np.concatenate([left[np.argsort(-y[left])], right[np.argsort(y[right])]])
cy, em, ef, _ = get("adult", "test"); okw = em.sum((1, 2)) > 50; rg = np.random.default_rng(11)
pool_n = list(rg.choice(np.where(okw & (ef >= 58) & (ef <= 70))[0], 80, replace=False)); pool_a = list(rg.choice(np.where(okw & (ef < 30))[0], 80, replace=False))
cyc, ed, _, _ = get("adult", "train"); idx = [i for i in np.random.default_rng(0).permutation(len(ed)) if ed[i].sum() >= 50][:200]; P = lambda m: segment_masks(m, m.astype(np.float32), 3)[0]


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


HM = {}; EC = {}; REF = []  # per seed: (recordings, 6, 24) z-scored deficit curves
trks = []; heads = []
for seed in range(5):
    name = "b32d4_edonly_s4000" if seed == 0 else f"b32d4_edonly_s4000_seed{seed}"; c = yaml.safe_load(open(f"runs/{name}/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load(f"runs/{name}/model.pt")); trk.eval(); h = Shared().to(DEV); h.load_state_dict(torch.load(f"runs/fig4_heads_s{seed}.pt")); h.eval(); trks.append(trk); heads.append(h)


@torch.no_grad()
def curves(seed, w, m):
    x = torch.from_numpy(np.asarray(w, np.float32)).to(DEV); D = chain_fields(predict_fields(trks[seed], x)); sgm = torch.from_numpy(P(m)).to(DEV); X = (x[None] * sector_footprints(sgm, D)).half(); q = heads[seed](X[None].float())[0]
    return torch.linalg.norm(q[:, 1:] - q[:, :1], dim=-1).cpu().numpy(), D, sgm  # (6, 24)


Bh = {}; Be = {}; MU = []; SD = []
for seed in range(5):
    B = np.stack([curves(seed, cyc[i], ed[i])[0] for i in idx]); MU.append(B.mean(0)); SD.append(B.std(0) + 1e-6); MP = B.max(-1); mp, sp = MP.mean(0), MP.std(0) + 1e-6
    Bh[seed] = np.stack([curves(seed, win[r], edm[r])[0] for r in range(n)]); print("seed", seed, "hmc done", flush=True)
    Bh[seed] = (Bh[seed], mp, sp)
Zh = np.stack([-((Bh[s][0] - MU[s]) / SD[s]) for s in range(5)])  # (5, n, 6, 24)
Sh = np.stack([-((Bh[s][0].max(-1) - Bh[s][1]) / Bh[s][2]) for s in range(5)])  # peak deficit (5, n, 6)
mi = np.where((L.sum(1) >= 1) & (L.sum(1) <= 3))[0]; ctl = np.where(L.sum(1) == 0)[0]
au = {r: np.mean([roc_auc_score(L[r], Sh[s, r][A[r]]) for s in range(5)]) for r in mi}; ab_h = sorted(mi, key=lambda r: -au[r])[:2]; mean_def = Sh.mean(0).mean(1); no_h = sorted(ctl, key=lambda r: mean_def[r])[:2]
print("HMC abnormal", ab_h, [round(au[r], 2) for r in ab_h], "normal", no_h, [round(float(mean_def[r]), 2) for r in no_h], flush=True)
sc_e = {}
for i in pool_n + pool_a:
    b, _, _ = curves(0, cy[i], em[i]); sc_e[i] = float((-((b.max(-1) - MU[0].max(-1)) / SD[0].max(-1))).mean()) if False else float(b.max(-1).mean())
ab_e = sorted(pool_a, key=lambda i: -sc_e[i])[:2]; no_e = sorted(pool_n, key=lambda i: sc_e[i])[:2]  # raw peak break: small = abnormal, so abnormal = smallest
ab_e = sorted(pool_a, key=lambda i: sc_e[i])[:2]; no_e = sorted(pool_n, key=lambda i: -sc_e[i])[:2]
print("Echo abnormal", ab_e, [round(float(ef[i]), 1) for i in ab_e], "normal", no_e, [round(float(ef[i]), 1) for i in no_e], flush=True)
items = [("h", r, win[r], edm[r]) for r in no_h + ab_h] + [("e", i, cy[i], em[i]) for i in no_e + ab_e]
SC = []; Z = []; FOOT = None; OUT = []; FT = []
for k_, (kind, i, w, m) in enumerate(items):
    sc = []; zz = []
    for seed in range(5):
        b, D, sgm = curves(seed, w, m); sc.append(-((b.max(-1) - (Bh[seed][1] if True else 0)) / Bh[seed][2])); zz.append(-((b - MU[seed]) / SD[seed]))
        if seed == 0:
            FT.append(sector_footprints(sgm, D)[:, -1].cpu().numpy()); e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); OUT.append(warp(e, D[-1:])[0, 0].cpu().numpy() > .5)
    SC.append(np.stack(sc)); Z.append(np.stack(zz))
seg = load_model("adult_b48e40_c50"); MASK = []
for kind, i, w, m in items:
    with torch.no_grad():
        a = (torch.sigmoid(seg(torch.from_numpy(np.asarray(w, np.float32))[:, None].cuda()))[:, 0] > .5); MASK.append(a[int(a.sum((1, 2)).argmin())].cpu().numpy())
np.savez("reports/hmcqu/fig4_cache2.npz", kind=np.array([it[0] for it in items]), idx=np.array([int(it[1]) for it in items]), img=np.stack([np.asarray(it[2], np.float32)[-1] for it in items]), msum=np.array([float(it[3].sum()) for it in items]),
         SC=np.stack(SC), Z=np.stack(Z), FOOT=np.stack(FT).astype(np.float16), OUT=np.stack(OUT), MASK=np.stack(MASK), ef=np.array([float(ef[it[1]]) if it[0] == "e" else np.nan for it in items]),
         lab=np.stack([L[it[1]] if it[0] == "h" else np.zeros(6, int) for it in items]), Arow=np.stack([A[it[1]] if it[0] == "h" else np.arange(6) for it in items]), role=np.array(["normal"] * 2 + ["abnormal"] * 2 + ["normal"] * 2 + ["abnormal"] * 2))
print("written")
