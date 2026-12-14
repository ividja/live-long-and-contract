"""SUPERVISED baseline trained on the TARGET dataset: the published EchoNet-Dynamic R(2+1)D-18 EF regressor (Ouyang et al. 2020; weights from the project's release) fine-tuned with the target's EF labels. Standalone (isolated venv).
Usage: python -I scripts/finetune_supervised.py DATASET WEIGHTS ADULT_ROOT OUT_PREFIX      DATASET: ped_a4c | ped_psax | camus
Clips = the whole video (pediatric) or the mirrored ED->ES->ED sequence (CAMUS) resampled to 32 frames; pixel normalisation from 400 adult training videos; AdamW lr 1e-4, batch 8, 10 epochs, cosine; model selection on the VALIDATION split (lowest EF MAE);
the TEST split is scored once with the selected weights. Writes OUT_PREFIX_test_predictions.csv and prints EF MAE, AUROC EF<40 vs >=50 and EF<50 vs >=50 on val and test."""
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import roc_auc_score

dataset, weights, adult_root, out = sys.argv[1:5]; torch.manual_seed(0); np.random.seed(0); L = 32


def read(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release(); return np.stack(fr).astype(np.float32)


def clip(v):  # (T,H,W) -> (L,H,W): whole video resampled to L frames
    idx = np.round(np.linspace(0, len(v) - 1, L)).astype(int); return v[idx]


fl = pd.read_csv(f"{adult_root}/FileList.csv"); px = np.concatenate([read(f"{adult_root}/Videos/{f}.avi").ravel()[::50] for f in fl[fl.Split == "TRAIN"].FileName.iloc[:400]]); mean, std = float(px.mean()), float(px.std())
if dataset.startswith("ped"):
    T = dict(np.load(f"data/cache/targets_{dataset}.npz", allow_pickle=True)); root = str(T["root"])
    load = lambda names: [clip(read(f"{root}/Videos/{n}" if str(n).endswith(".avi") else f"{root}/Videos/{n}.avi")) for n in names]
    data = {s: (load(T[f"names_{s}"]), T[f"ef_{s}"].astype(float), np.array([str(n) for n in T[f"names_{s}"]])) for s in ("tr", "va", "te")}
else:
    A, B = np.load("data/cache/camus_native_4ch.npz", allow_pickle=True), np.load("data/cache/camus_native_test_4ch.npz", allow_pickle=True); mirror = lambda s: clip(np.concatenate([s, s[-2::-1]]).astype(np.float32))
    seqs = [mirror(A[f"s{i}"]) for i in range(450)]; ef = A["ef"].astype(float); nm = A["names"]; data = {"tr": (seqs[:400], ef[:400], nm[:400]), "va": (seqs[400:], ef[400:], nm[400:]), "te": ([mirror(B[f"s{i}"]) for i in range(int(B["n"]))], B["ef"].astype(float), B["names"])}
print({k: len(v[0]) for k, v in data.items()}, flush=True)
model = torchvision.models.video.r2plus1d_18(weights=None); model.fc = torch.nn.Linear(model.fc.in_features, 1)
ck = torch.load(weights, map_location="cpu", weights_only=False)  # legacy checkpoint, pickles audited earlier (only torch/numpy/collections/codecs globals)
model.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}); model.cuda()
prep = lambda arr: torch.from_numpy((np.stack(arr) - mean) / std).float().cuda()[:, None].repeat(1, 3, 1, 1, 1)


@torch.no_grad()
def predict(vids):
    model.eval(); out_ = []
    for i in range(0, len(vids), 16):
        with torch.autocast("cuda", dtype=torch.float16):
            out_.append(model(prep(vids[i:i + 16])).float().cpu().numpy()[:, 0])
    return np.concatenate(out_)


def report(p, ef):
    k = (ef < 40) | (ef >= 50); return np.abs(p - ef).mean(), roc_auc_score(ef[k] < 40, -p[k]), roc_auc_score(ef < 50, -p)


opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4); EP = 10; vtr, eftr, _ = data["tr"]; n = len(vtr); steps = EP * (n // 8); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5); scaler = torch.cuda.amp.GradScaler(); best = (1e9, None)
for ep in range(EP):
    model.train(); perm = np.random.permutation(n)
    for b in range(n // 8):
        ids = perm[b * 8:(b + 1) * 8]; arr = []
        for i in ids:
            v = vtr[i]; dx, dy = np.random.randint(-6, 7, 2); v = np.roll(v, (dy, dx), (1, 2)) * np.random.uniform(0.9, 1.1); arr.append(v)
        x = prep(arr); y = torch.from_numpy(eftr[ids]).float().cuda()  # EF in percent, the scale of the pretrained output
        with torch.autocast("cuda", dtype=torch.float16):
            loss = (model(x).float()[:, 0] - y).abs().mean() / 10.0
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    pv = predict(data["va"][0]); mae, a40, a50 = report(pv, data["va"][1]); print(f"epoch {ep+1} val MAE {mae:.2f} AUROC40 {a40:.3f} AUROC50 {a50:.3f}", flush=True)
    if mae < best[0]:
        best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()})
model.load_state_dict(best[1]); pt = predict(data["te"][0]); mae, a40, a50 = report(pt, data["te"][1])
pd.DataFrame(dict(name=data["te"][2], ef_true=data["te"][1], ef_pred=pt)).to_csv(f"{out}_test_predictions.csv", index=False)
print(f"TEST (selected on val) {dataset}: MAE {mae:.2f}  AUROC EF<40 vs >=50 {a40:.3f}  EF<50 vs >=50 {a50:.3f}  (n {len(pt)})")
