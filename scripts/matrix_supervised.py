"""Source x target matrix, SUPERVISED method (standalone, isolated venv). Usage: python -I scripts/matrix_supervised.py SOURCE      SOURCE: ped_a4c | ped_psax | camus | acdc   (adult = the released EchoNet checkpoint, already evaluated)
R(2+1)D-18 initialised from Kinetics-400 ONLY (no echo or MRI data), trained on SOURCE's training split with EF labels (L1 on EF/100, AdamW 1e-4, batch 8, cosine, shift + brightness augmentation, model selection by lowest validation EF MAE on the source's validation split;
ACDC: 80 training patients, 20 validation patients = every 5th patient of each group). Clips: 32 frames = the whole video (pediatric), the mirrored ED->ES->ED sequence (CAMUS, ACDC mid slices), or multi-clip period-2 windows with stride 16 averaged (adult long videos), per-clip standardisation.
After training, predicts the TEST split of ALL five datasets (adult, ped_a4c, ped_psax, camus, acdc; ACDC = human-mask mid slices, mean per patient) -> reports/phase4/matrix/sup_{SOURCE}_{TARGET}.csv."""
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

import os
source = sys.argv[1]; SEED = int(os.environ.get('SEED', '0')); TAGS = 'sup' if SEED == 0 else f'sup-s{SEED}'; torch.manual_seed(SEED); np.random.seed(SEED); L = 32; ADULT = "data/EchoNet/raw/EchoNet-Dynamic"; PED = "data/EchoNetPediatric/echonetpediatric/pediatric_echo_avi/pediatric_echo_avi"


def read(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release(); return np.stack(fr)


def whole(v):  # (T,H,W) -> (32,H,W) uint8/float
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


def adult_test():
    fl = pd.read_csv(f"{ADULT}/FileList.csv"); fl = fl[fl.Split == "TEST"]; return list(fl.FileName), fl.EF.values.astype(float)


sets = {"ped_a4c": lambda nm: ped_set("a4c", nm), "ped_psax": lambda nm: ped_set("psax", nm), "camus": camus_set, "acdc": acdc_set}
vtr, eftr, _ = sets[source]("tr"); vva, efva, _ = sets[source]("va"); print(source, "train", len(vtr), "val", len(vva), flush=True)
model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1); model.fc = torch.nn.Linear(model.fc.in_features, 1); model.cuda()
prep = lambda arr: torch.from_numpy(np.stack([std(a) for a in arr])).float().cuda()[:, None].repeat(1, 3, 1, 1, 1)


@torch.no_grad()
def predict(vids):
    model.eval(); out = []
    for i in range(0, len(vids), 16):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(prep(vids[i:i + 16])).float().cpu().numpy()[:, 0] * 100.0)
    return np.concatenate(out)


EP = {"ped_a4c": 12, "ped_psax": 10, "camus": 40, "acdc": 40}[source]; opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4); n = len(vtr); steps = EP * (n // 8); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5); scaler = torch.cuda.amp.GradScaler(); best = (1e9, None)
for ep in range(EP):
    model.train(); perm = np.random.permutation(n)
    for b in range(n // 8):
        ids = perm[b * 8:(b + 1) * 8]; arr = [np.roll(vtr[i], tuple(np.random.randint(-6, 7, 2)), (1, 2)).astype(np.float32) * np.random.uniform(0.9, 1.1) for i in ids]; y = torch.from_numpy(eftr[ids]).float().cuda() / 100.0
        with torch.autocast("cuda", dtype=torch.float16):
            loss = (model(prep(arr)).float()[:, 0] - y).abs().mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    mae = np.abs(predict(vva) - efva).mean(); print(f"epoch {ep+1} val MAE {mae:.2f}", flush=True)
    if mae < best[0]:
        best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()})
model.load_state_dict(best[1]); print("selected val MAE", round(best[0], 2), flush=True)
for tgt in ("ped_a4c", "ped_psax", "camus", "acdc"):
    v, ef, g = sets[tgt]("te"); p = predict(v)
    if tgt == "acdc":
        d = pd.DataFrame(dict(patient=g, ef=ef, pred=p)).groupby("patient").mean().reset_index(); d["group"] = d["patient"]
    else:
        d = pd.DataFrame(dict(patient=g, ef=ef, pred=p)); d["group"] = d["patient"]
    d.to_csv(f"reports/phase4/matrix/{TAGS}_{source}_{tgt}.csv", index=False); print("predicted", tgt, len(d), flush=True)
names, ef = adult_test(); P = []
with torch.no_grad():
    for i, nme in enumerate(names):
        v = read(f"{ADULT}/Videos/{nme}.avi"); need = (L - 1) * 2 + 1
        if len(v) < need:
            v = np.concatenate([v, np.repeat(v[-1:], need - len(v), 0)])
        starts = list(range(0, len(v) - need + 1, 16)) or [0]; clips = [v[s:s + need:2][:L] for s in starts]
        P.append(float(np.mean([predict(clips[j:j + 8]) for j in range(0, len(clips), 8)][0] if False else np.concatenate([predict(clips[j:j + 8]) for j in range(0, len(clips), 8)]))))
        if i % 200 == 0:
            print("adult", i, len(names), flush=True)
d = pd.DataFrame(dict(patient=np.arange(len(names)).astype(str), ef=ef, pred=np.array(P))); d["group"] = d["patient"]; d.to_csv(f"reports/phase4/matrix/{TAGS}_{source}_adult.csv", index=False); print("done")
