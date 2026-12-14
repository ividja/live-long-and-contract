"""ED-trained cavity segmenter applied to the ES frame (uses only the human ED outlines of the training videos; no ES, EF or motion labels). Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 python -m scripts.seg_ed SOURCE [BASE=32] [EPOCHS=20]
SOURCE = adult | ped_a4c | camus | ped_psax | acdc (the dataset of the ED frames / outlines used for training; get(SOURCE, 'train'), normal hearts only). Model: SegUNet (1 channel), BCE + Dice, shift / brightness augmentation, trained on ED frames only (window frame 0). Output runs/segED_{SOURCE}/model.pt.
Development check on adult VAL (SOURCE adult): cavity area at ES / area at ED from the predicted masks of the first and last frame of each labelled window -> fractional area change -> AUROC EF<40 vs >=50, Dice of the predicted ES mask against the human ES mask (evaluation only)."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.matrix_ours import ROOT, get  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402

CONTRACT = float(os.environ.get("CONTRACT", "0"))  # synthetic end-systolic-like augmentation: smooth inward contraction of image and mask by the SAME field (exact masks), strength up to CONTRACT


def contract(x, y):
    B, _, H, W = x.shape; yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij"); P = torch.stack([xx, yy], 0).float()[None]; m = y; cx = (m * P[:, 0:1]).sum((2, 3), keepdim=True) / m.sum((2, 3), keepdim=True).clamp_min(1); cy = (m * P[:, 1:2]).sum((2, 3), keepdim=True) / m.sum((2, 3), keepdim=True).clamp_min(1)
    r = torch.sqrt(m.sum((2, 3), keepdim=True).clamp_min(1) / np.pi); v = torch.cat([P[:, 0:1] - cx, P[:, 1:2] - cy], 1); dist = v.norm(dim=1, keepdim=True); a = CONTRACT * torch.rand(B, 1, 1, 1, device=x.device) * (torch.rand(B, 1, 1, 1, device=x.device) < 0.7).float()
    w = torch.exp(-(dist / (2.0 * r)) ** 2); disp = v * (1 / (1 - a * w) - 1); return warp(x, disp), (warp(y, disp) > 0.5).float()

src = sys.argv[1]; base = int(sys.argv[2]) if len(sys.argv) > 2 else 32; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 20; DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]
srcs = [s for s in DS if s != src[4:]] if src.startswith("loo:") else (DS if src == "all" else [src])  # loo:TARGET = pooled ED frames / outlines of the other four datasets
Xs, Ys = [], []
for s_ in srcs:
    c_, e_, _, _ = get(s_, "train"); Xs.append(np.asarray(c_[:, 0], np.float32)); Ys.append(np.asarray(e_, np.float32))
X, Y = np.concatenate(Xs), np.concatenate(Ys); tag = src.replace(":", "_") + (sys.argv[4] if len(sys.argv) > 4 else ""); keep = Y.sum((1, 2)) > 50; X, Y = X[keep], Y[keep]; print("train ED frames", len(X), flush=True)
SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED); np.random.seed(SEED); net = SegUNet(in_ch=1, base=base, depth=4 if base >= 32 else 3).cuda(); opt = torch.optim.Adam(net.parameters(), lr=1e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * (len(X) // 32), eta_min=1e-5); t0 = time.time()
for ep in range(EP):
    p = np.random.permutation(len(X)); net.train()
    for b in range(0, len(p) - 31, 32):
        j = p[b:b + 32]; x = torch.from_numpy(X[j])[:, None].cuda(); y = torch.from_numpy(Y[j])[:, None].cuda(); sh = np.random.randint(-6, 7, 2); x = torch.roll(x, tuple(sh), (2, 3)); y = torch.roll(y, tuple(sh), (2, 3)); x = x * (0.85 + 0.3 * torch.rand(len(j), 1, 1, 1, device="cuda")) + 0.1 * torch.randn(len(j), 1, 1, 1, device="cuda")
        if CONTRACT > 0:
            x, y = contract(x, y)
        o = net(x); pr = torch.sigmoid(o); loss = Fn.binary_cross_entropy_with_logits(o, y) + 1 - (2 * (pr * y).sum() + 1) / (pr.sum() + y.sum() + 1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"epoch {ep+1} loss {loss.item():.3f} [{time.time()-t0:.0f}s]", flush=True)
net.eval(); Path(f"runs/segED_{tag}").mkdir(parents=True, exist_ok=True); torch.save(dict(state=net.state_dict(), base=base, depth=4 if base >= 32 else 3), f"runs/segED_{tag}/model.pt")
if src == "adult":
    d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); A, ef_, dice = [], [], []
    with torch.no_grad():
        for i in range(len(d["ef"])):
            if d["ed"][i].sum() < 50:
                continue
            x = torch.from_numpy(d["cycle"][i].astype(np.float32))[:, None].cuda(); pm = (torch.sigmoid(net(x))[:, 0] > 0.5); a = pm.sum((1, 2)).cpu().numpy().astype(float); A.append(a); ef_.append(float(d["ef"][i])); es = d["es"][i]; dice.append(float(2 * (pm[-1].cpu().numpy() & es).sum() / (pm[-1].sum().item() + es.sum() + 1e-6)))
    A, ef_ = np.array(A), np.array(ef_); k = (ef_ < 40) | (ef_ >= 50); au = lambda s_: round(float(roc_auc_score(ef_[k] < 40, s_[k])), 3)
    print(f"adult VAL [{tag}]: AUROC last frame {au(-(1 - A[:, -1] / A[:, 0]))} | ES = min area over the window {au(-(1 - A.min(1) / A[:, 0]))} | Dice(pred ES, human ES) {np.mean(dice):.3f} | corr with EF {np.corrcoef(1 - A.min(1) / A[:, 0], ef_)[0, 1]:.3f}")
