"""Self-training of the ED segmenter with tracker-propagated pseudo-labels (no ES / EF labels; the only annotation is the human ED outline, an input anyway). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.seg_selftrain [N=1500] [BASE=48] [EPOCHS=40] [W=0.5] [TAG]
Pseudo-labels: for N normal adult TRAIN windows, the label-free tracker (runs/b32d4_edonly_s4000) + 20-step refinement warps the ED outline to every frame; frames 6..24 (the part of the cycle that looks like end-systole) are added as training samples with loss weight W (human ED outlines keep weight 1).
Output runs/segED_adult{TAG}/model.pt and the adult-VAL check (AUROC with ES = frame of minimal predicted area, Dice against the human ES mask; evaluation only)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; base = int(sys.argv[2]) if len(sys.argv) > 2 else 48; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 40; W = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5; tag = sys.argv[5] if len(sys.argv) > 5 else "_self"
cyc, em, ef, _ = get("adult", "train"); keep = np.nonzero(em.sum((1, 2)) > 50)[0]; X0 = np.asarray(cyc[keep][:, 0], np.float32); Y0 = np.asarray(em[keep], np.float32); cache = Path("data/cache/pseudo_adult.npz")
if cache.exists():
    z = np.load(cache); PX, PY = z["x"], z["y"]
else:
    cfg = yaml.safe_load(open("runs/b32d4_edonly_s4000/config.yaml")); trk = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda(); trk.load_state_dict(torch.load("runs/b32d4_edonly_s4000/model.pt")); trk.eval(); PX, PY = [], []; t0 = time.time()
    for n_, i in enumerate(keep[:N]):
        x = torch.from_numpy(cyc[i].astype(np.float32)).cuda(); m = em[i]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda()
        with torch.no_grad():
            D = chain_fields(predict_fields(trk, x))
        D = refine(x, D, steps=20, lam=0.5, inc_mask=torch.from_numpy(band_masks(m[None], 7)[0])[None, None].cuda(), lam_inc=20.0, lam_fold=100.0).detach()
        with torch.no_grad():
            w = (warp(e.expand(len(D), -1, -1, -1), D)[:, 0] > 0.5).cpu().numpy()
        PX.append(cyc[i][6:].astype(np.float16)); PY.append(w[6:])
        if n_ % 200 == 0:
            print("pseudo", n_, N, f"[{time.time()-t0:.0f}s]", flush=True)
    PX, PY = np.concatenate(PX), np.concatenate(PY); np.savez(cache, x=PX, y=PY)
PX = PX.astype(np.float16); print("human ED frames", len(X0), "pseudo frames", len(PX), flush=True)
torch.manual_seed(0); np.random.seed(0); net = SegUNet(in_ch=1, base=base, depth=4).cuda(); opt = torch.optim.Adam(net.parameters(), lr=1e-3); nb = (len(X0) + int(len(PX) * 0.25)) // 32; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * nb, eta_min=1e-5); t0 = time.time()
for ep in range(EP):
    net.train()
    for b in range(nb):
        jh = np.random.randint(0, len(X0), 20); jp = np.random.randint(0, len(PX), 12); x = torch.from_numpy(np.concatenate([X0[jh], PX[jp].astype(np.float32)]))[:, None].cuda(); y = torch.from_numpy(np.concatenate([Y0[jh], PY[jp].astype(np.float32)]))[:, None].cuda(); wt = torch.cat([torch.ones(20), torch.full((12,), W)]).cuda()
        sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(sh), (2, 3)); y = torch.roll(y, tuple(sh), (2, 3)); x = x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device="cuda")) + 0.1 * torch.randn(len(x), 1, 1, 1, device="cuda")
        o = net(x); pr = torch.sigmoid(o); bce = Fn.binary_cross_entropy_with_logits(o, y, reduction="none").mean((1, 2, 3)); dice = 1 - (2 * (pr * y).sum((1, 2, 3)) + 1) / (pr.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1); loss = ((bce + dice) * wt).sum() / wt.sum(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 5 == 4:
        print(f"epoch {ep+1} loss {loss.item():.3f} [{time.time()-t0:.0f}s]", flush=True)
net.eval(); Path(f"runs/segED_adult{tag}").mkdir(parents=True, exist_ok=True); torch.save(dict(state=net.state_dict(), base=base, depth=4), f"runs/segED_adult{tag}/model.pt")
d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); A, ef_, dc = [], [], []
with torch.no_grad():
    for i in range(len(d["ef"])):
        if d["ed"][i].sum() < 50:
            continue
        x = torch.from_numpy(d["cycle"][i].astype(np.float32))[:, None].cuda(); pm = (torch.sigmoid(net(x))[:, 0] > 0.5); A.append(pm.sum((1, 2)).cpu().numpy().astype(float)); ef_.append(float(d["ef"][i])); es = d["es"][i]; dc.append(float(2 * (pm[-1].cpu().numpy() & es).sum() / (pm[-1].sum().item() + es.sum() + 1e-6)))
A, ef_ = np.array(A), np.array(ef_); k = (ef_ < 40) | (ef_ >= 50); au = lambda s_: round(float(roc_auc_score(ef_[k] < 40, s_[k])), 3)
print(f"adult VAL [{tag}, W={W}]: AUROC last frame {au(-(1 - A[:, -1] / A[:, 0]))} | ES = min area over the window {au(-(1 - A.min(1) / A[:, 0]))} | Dice(pred ES, human ES) {np.mean(dc):.3f} | corr with EF {np.corrcoef(1 - A.min(1) / A[:, 0], ef_)[0, 1]:.3f}")
