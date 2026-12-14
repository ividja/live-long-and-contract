"""SUPERVISED baselines on ACDC (standalone, isolated venv). Usage: python -I scripts/eval_supervised_acdc.py WEIGHTS OUT_PREFIX
(1) source-trained: the published EchoNet-Dynamic R(2+1)D-18 EF regressor applied zero-shot to the AUTOMATIC mid-ventricular short-axis cine slices of the 50 TEST patients (mirrored ED->ES->ED, 32 frames, per-video standardised), EF predicted per slice, mean per patient;
    AUROC (EF<40 vs >=50, EF from the human 3D masks) with -predicted EF.
(2) target-trained: the same network fine-tuned as a 5-group classifier (NOR/MINF/DCM/HCM/RV) on the TRAIN patients' slices (16 training patients per group, 4 per group held out for epoch selection), slice probabilities averaged per patient on the TEST patients.
Writes OUT_PREFIX_{source,target}.csv (per-patient), prints macro one-vs-rest AUROC / accuracy."""
import sys

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import accuracy_score, roc_auc_score

weights, out = sys.argv[1:3]; torch.manual_seed(0); np.random.seed(0); GROUPS = ["NOR", "MINF", "DCM", "HCM", "RV"]; L = 32
ck = torch.load(weights, map_location="cpu", weights_only=False)  # legacy checkpoint, pickles audited earlier
sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
def clipify(c):  # (25,H,W) per-video z-scored -> mirrored, 32 frames
    v = np.concatenate([c, c[-2::-1]]).astype(np.float32); return v[np.round(np.linspace(0, len(v) - 1, L)).astype(int)]
def load(split):
    z = np.load(f"data/cache/acdc_auto_{split}_sax.npz", allow_pickle=True) if split == "test" else np.load("data/cache/acdc_train_sax.npz", allow_pickle=True)
    return np.stack([clipify(c) for c in z["cycle"]]), z["patient"], z["group"], z["ef"]
Xte, pte, gte, efte = load("test"); Xtr, ptr, gtr, eftr = load("train")
def make(nout):
    m = torchvision.models.video.r2plus1d_18(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 1); m.load_state_dict(sd)
    if nout != 1:
        m.fc = torch.nn.Linear(m.fc.in_features, nout)
    return m.cuda()
prep = lambda a: torch.from_numpy(a).float().cuda()[:, None].repeat(1, 3, 1, 1, 1)
@torch.no_grad()
def predict(m, X):
    m.eval(); o = []
    for i in range(0, len(X), 16):
        with torch.autocast("cuda", dtype=torch.float16):
            o.append(m(prep(X[i:i + 16])).float().cpu().numpy())
    return np.concatenate(o)
# (1) source-trained zero-shot EF regressor
m1 = make(1); p = predict(m1, Xte)[:, 0]; df = pd.DataFrame(dict(patient=pte, ef=efte, pred=p)).groupby("patient").mean(); k = (df.ef < 40) | (df.ef >= 50)
a40 = roc_auc_score(df.ef[k] < 40, -df.pred[k]); a50 = roc_auc_score(df.ef < 50, -df.pred); df.to_csv(f"{out}_source.csv"); print(f"SOURCE-trained EchoNet EF model on ACDC test patients (n={len(df)}): AUROC EF<40 vs >=50 {a40:.3f}  EF<50 vs >=50 {a50:.3f}")
# (2) target-trained 5-group classifier
pats = sorted(set(ptr)); grp = {pt: g for pt, g in zip(ptr, gtr)}; val_pats = set(); rng = np.random.default_rng(0)
for g in GROUPS:
    ps = [pt for pt in pats if grp[pt] == g]; val_pats |= set(rng.choice(ps, 4, replace=False))
isval = np.array([pt in val_pats for pt in ptr]); ytr = np.array([GROUPS.index(g) for g in gtr]); yte = np.array([GROUPS.index(g) for g in gte])
m2 = make(5); opt = torch.optim.AdamW(m2.parameters(), lr=1e-4, weight_decay=1e-4); tri = np.nonzero(~isval)[0]; best = (-1, None)
def patient_probs(P, pats_):
    d = pd.DataFrame(P); d["p"] = pats_; return d.groupby("p").mean()
for ep in range(15):
    m2.train(); perm = np.random.permutation(tri)
    for b in range(0, len(perm) - 7, 8):
        ids = perm[b:b + 8]; arr = np.stack([np.roll(Xtr[i], tuple(np.random.randint(-6, 7, 2)), (1, 2)) for i in ids]); y = torch.from_numpy(ytr[ids]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(m2(prep(arr)).float(), y)
        opt.zero_grad(); loss.backward(); opt.step()
    pv = torch.softmax(torch.from_numpy(predict(m2, Xtr[isval])), 1).numpy(); P = patient_probs(pv, ptr[isval]); yy = np.array([GROUPS.index(grp[q]) for q in P.index]); acc = accuracy_score(yy, P.values.argmax(1)); print(f"epoch {ep+1} val-patient accuracy {acc:.2f}", flush=True)
    if acc >= best[0]:
        best = (acc, {k_: v.detach().clone() for k_, v in m2.state_dict().items()})
m2.load_state_dict(best[1]); pt_ = torch.softmax(torch.from_numpy(predict(m2, Xte)), 1).numpy(); P = patient_probs(pt_, pte); gt = pd.Series(gte, index=pte).groupby(level=0).first().loc[P.index]; y = np.array([GROUPS.index(g) for g in gt])
macro = roc_auc_score(y, P.values, multi_class="ovr", average="macro", labels=list(range(5))); acc = accuracy_score(y, P.values.argmax(1)); P.assign(group=gt.values).to_csv(f"{out}_target.csv")
print(f"TARGET-trained supervised classifier (EchoNet-initialised R(2+1)D) on ACDC test patients (n={len(y)}): macro AUROC {macro:.3f}  accuracy {acc:.2f}")
