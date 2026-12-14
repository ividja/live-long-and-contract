"""Supervised video baselines under the SAME protocol as scripts/matrix_supervised.py (R(2+1)D-18, Ouyang et al. EchoNet): one model per SOURCE trained on the source's training split with EF labels (L1 on EF/100, AdamW, batch 8, cosine, shift + brightness augmentation, model selection by lowest validation EF MAE), then predicts the TEST split of ALL five datasets (ACDC: mean per patient).
Usage (isolated env): scratchpad/ev/bin/python -I scripts/baseline_train.py ARCH SOURCE      ARCH: r3d18 | swin3d_t | cnn_tf ;  SOURCE: adult | ped_a4c | ped_psax | camus | acdc
r3d18   = torchvision 3D ResNet-18, Kinetics-400 initialisation.
swin3d_t = torchvision Video Swin-T, Kinetics-400 initialisation (clips upsampled to 224 x 224).
cnn_tf  = ResNet-18 (ImageNet) frame encoder + 2-layer temporal transformer (d = 256, 4 heads, learned time embedding) + linear head.
Adult source: random 32-frame clips (period 2) from the 7,465 training videos, validation on a fixed 600-video subset of the 1,288 validation videos (centre clips); adult test: multi-clip period-2 windows, stride 16, averaged.
Output reports/phase4/matrix_bl/{ARCH}_{SOURCE}_{TARGET}.csv"""
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision
from torchvision.models.video import R3D_18_Weights, Swin3D_T_Weights, r3d_18, swin3d_t

import os
arch, source = sys.argv[1], sys.argv[2]; SEED = int(os.environ.get('SEED', '0')); TAG = arch if SEED == 0 else f'{arch}-s{SEED}'; torch.manual_seed(SEED); np.random.seed(SEED); L = 32; ADULT = "data/EchoNet/raw/EchoNet-Dynamic"


def read(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release(); return np.stack(fr)


def whole(v):
    return v[np.round(np.linspace(0, len(v) - 1, L)).astype(int)]


def mirror(c):
    return whole(np.concatenate([c, c[-2::-1]]))


def std(x):
    x = x.astype(np.float32); return (x - x.mean()) / (x.std() + 1e-6)


def ped_set(view, nm):
    T = np.load(f"data/cache/targets_ped_{view}.npz", allow_pickle=True); root = str(T["root"]); return [whole(read(f"{root}/Videos/{n}")) for n in (T[f"names_{nm}"] if str(T[f"names_{nm}"][0]).endswith(".avi") else [f"{n}.avi" for n in T[f"names_{nm}"]])], T[f"ef_{nm}"].astype(float), np.array([str(p) for p in T[f"patient_{nm}"]])


def camus_set(nm):
    if nm == "te":
        B = np.load("data/cache/camus_native_test_4ch.npz", allow_pickle=True); return [mirror(B[f"s{i}"]) for i in range(int(B["n"]))], B["ef"].astype(float), np.arange(int(B["n"])).astype(str)
    A = np.load("data/cache/camus_native_4ch.npz", allow_pickle=True); sl = slice(0, 400) if nm == "tr" else slice(400, 450); ids = list(range(450))[sl]; return [mirror(A[f"s{i}"]) for i in ids], A["ef"].astype(float)[sl], np.array(ids).astype(str)


def acdc_set(nm):
    z = np.load("data/cache/acdc_test_sax.npz" if nm == "te" else "data/cache/acdc_train_sax.npz", allow_pickle=True); pats = np.array([str(p) for p in z["patient"]]); grp = {p: g for p, g in zip(pats, z["group"])}
    if nm == "te":
        sel = np.ones(len(pats), bool)
    else:
        val = set()
        for g in ("NOR", "MINF", "DCM", "HCM", "RV"):
            val |= set(sorted({p for p in pats if grp[p] == g})[::5])
        sel = np.array([(p in val) == (nm == "va") for p in pats])
    return [mirror(c) for c in z["cycle"][sel].astype(np.float32)], z["ef"][sel].astype(float), pats[sel]


fl = pd.read_csv(f"{ADULT}/FileList.csv"); NEED = (L - 1) * 2 + 1


class AdultTrain(torch.utils.data.Dataset):
    def __init__(self, names, ef):
        self.n, self.e = names, ef

    def __len__(self):
        return len(self.n)

    def __getitem__(self, i):
        v = read(f"{ADULT}/Videos/{self.n[i]}.avi")
        if len(v) < NEED:
            v = np.concatenate([v, np.repeat(v[-1:], NEED - len(v), 0)])
        s = np.random.randint(0, len(v) - NEED + 1); c = v[s:s + NEED:2][:L].astype(np.float32); c = np.roll(c, tuple(np.random.randint(-6, 7, 2)), (1, 2)) * np.random.uniform(0.9, 1.1); return torch.from_numpy(std(c)), torch.tensor(self.e[i] / 100.0, dtype=torch.float32)


def adult_val_clips(n=600):
    d = fl[fl.Split == "VAL"].iloc[:n]; V = []
    for nm in d.FileName:
        v = read(f"{ADULT}/Videos/{nm}.avi")
        if len(v) < NEED:
            v = np.concatenate([v, np.repeat(v[-1:], NEED - len(v), 0)])
        s = (len(v) - NEED) // 2; V.append(v[s:s + NEED:2][:L])
    return V, d.EF.values.astype(float)


class CnnTf(nn.Module):
    def __init__(self):
        super().__init__(); r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); r.fc = nn.Identity(); self.enc = r; self.proj = nn.Linear(512, 256); self.pos = nn.Parameter(torch.zeros(1, L, 256)); self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 512, 0.1, batch_first=True, norm_first=True), 2); self.head = nn.Linear(256, 1)

    def forward(self, x):  # (B,3,T,H,W)
        B, C, T, H, W = x.shape; f = self.enc(x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)).reshape(B, T, 512); h = self.tf(self.proj(f) + self.pos[:, :T]); return self.head(h.mean(1))


if arch == "r3d18":
    model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1); model.fc = nn.Linear(model.fc.in_features, 1); LR = 1e-4
elif arch == "swin3d_t":
    model = swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1); model.head = nn.Linear(model.head.in_features, 1); LR = 5e-5
else:
    model = CnnTf(); LR = 1e-4
model.cuda(); BS = 4 if arch == "swin3d_t" else 8


def prep(x):
    x = x.float().cuda()[:, None].repeat(1, 3, 1, 1, 1)
    if arch == "swin3d_t":
        x = Fn.interpolate(x, size=(x.shape[2], 224, 224), mode="trilinear", align_corners=False)
    return x


stdarr = lambda arr: torch.from_numpy(np.stack([std(a) for a in arr]))


@torch.no_grad()
def predict(vids):
    model.eval(); out = []
    for i in range(0, len(vids), 8):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(prep(stdarr(vids[i:i + 8]))).float().cpu().numpy()[:, 0] * 100.0)
    return np.concatenate(out)


if source == "adult":
    tr = fl[fl.Split == "TRAIN"]; ds = AdultTrain(list(tr.FileName), tr.EF.values.astype(float)); dl = torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True); vva, efva = adult_val_clips(); EP = {"r3d18": 8, "swin3d_t": 5, "cnn_tf": 8}[arch]; nb = len(dl); print("adult train", len(ds), "val", len(vva), flush=True)
else:
    sets = {"ped_a4c": lambda nm: ped_set("a4c", nm), "ped_psax": lambda nm: ped_set("psax", nm), "camus": camus_set, "acdc": acdc_set}; vtr, eftr, _ = sets[source]("tr"); vva, efva, _ = sets[source]("va"); EP = {"ped_a4c": 12, "ped_psax": 10, "camus": 40, "acdc": 40}[source]; nb = len(vtr) // BS; print(source, "train", len(vtr), "val", len(vva), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * nb, eta_min=LR / 10); scaler = torch.amp.GradScaler(); best = (1e9, None)
for ep in range(EP):
    model.train()
    if source == "adult":
        it = ((x, y) for x, y in dl)
    else:
        perm = np.random.permutation(len(vtr)); it = ((stdarr([np.roll(vtr[i], tuple(np.random.randint(-6, 7, 2)), (1, 2)).astype(np.float32) * np.random.uniform(0.9, 1.1) for i in perm[b * BS:(b + 1) * BS]]), torch.from_numpy(eftr[perm[b * BS:(b + 1) * BS]]).float() / 100.0) for b in range(nb))
    for x, y in it:
        with torch.autocast("cuda", dtype=torch.float16):
            loss = (model(prep(x)).float()[:, 0] - y.cuda()).abs().mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    mae = np.abs(predict(vva) - efva).mean(); print(f"epoch {ep + 1} val MAE {mae:.2f}", flush=True)
    if mae < best[0]:
        best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()})
model.load_state_dict(best[1]); print("selected val MAE", round(best[0], 2), flush=True)
sets_te = {"ped_a4c": lambda nm: ped_set("a4c", nm), "ped_psax": lambda nm: ped_set("psax", nm), "camus": camus_set, "acdc": acdc_set}
for tgt in ("ped_a4c", "ped_psax", "camus", "acdc"):
    v, ef, g = sets_te[tgt]("te"); p = predict(v)
    d = pd.DataFrame(dict(patient=g, ef=ef, pred=p))
    if tgt == "acdc":
        d = d.groupby("patient").mean().reset_index()
    d["group"] = d["patient"]; d.to_csv(f"reports/phase4/matrix_bl/{TAG}_{source}_{tgt}.csv", index=False); print("predicted", tgt, len(d), flush=True)
te = fl[fl.Split == "TEST"]; names, ef = list(te.FileName), te.EF.values.astype(float); P = []
for i, nme in enumerate(names):
    v = read(f"{ADULT}/Videos/{nme}.avi")
    if len(v) < NEED:
        v = np.concatenate([v, np.repeat(v[-1:], NEED - len(v), 0)])
    starts = list(range(0, len(v) - NEED + 1, 16)) or [0]; clips = [v[s:s + NEED:2][:L] for s in starts]; P.append(float(np.mean(np.concatenate([predict(clips[j:j + 8]) for j in range(0, len(clips), 8)]))))
    if i % 200 == 0:
        print("adult", i, len(names), flush=True)
d = pd.DataFrame(dict(patient=np.arange(len(names)).astype(str), ef=ef, pred=np.array(P))); d["group"] = d["patient"]; d.to_csv(f"reports/phase4/matrix_bl/{TAG}_{source}_adult.csv", index=False); print("done")
