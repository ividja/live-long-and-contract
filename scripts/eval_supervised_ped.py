"""Run the published supervised EchoNet-Dynamic (ADULT) EF model (R(2+1)D-18, Ouyang et al. 2020) zero-shot on EchoNet-Pediatric A4C dev folds 0-7 (TEST folds not used).
Standalone (needs torch, torchvision, cv2, pandas, sklearn). Usage:
  python -I scripts/eval_supervised_ped.py WEIGHTS ADULT_ROOT PED_VIDEO_ROOT NAMES_NPZ OUT_CSV  (ADULT_ROOT only supplies the pixel mean/std; PED_VIDEO_ROOT has Videos/)
Clips: 32 frames, period 2, start positions every 16 frames, predictions averaged per video. Weights were audited (see comment at load) before loading. Pixel mean/std are computed from 400 training videos."""
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import roc_auc_score

weights, root, ped_root, names_npz, out_csv = sys.argv[1:6]
L, P, STRIDE = 32, 2, 16


def read(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.stack(fr).astype(np.float32)


fl = pd.read_csv(f"{root}/FileList.csv")
train = fl[fl.Split == "TRAIN"].FileName.iloc[:400]
px = np.concatenate([read(f"{root}/Videos/{f}.avi").ravel()[::50] for f in train])
mean, std = float(px.mean()), float(px.std()); print("pixel mean/std", round(mean, 2), round(std, 2))

model = torchvision.models.video.r2plus1d_18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 1)
# This legacy-format checkpoint cannot be read with weights_only=True (it pickles a NumPy scalar under its old name). Its pickles were
# audited with pickletools before loading: the only globals referenced are torch._utils._rebuild_tensor_v2, torch.FloatStorage,
# torch.LongStorage, collections.OrderedDict, numpy.dtype, numpy.core.multiarray.scalar and _codecs.encode (no os/subprocess/eval).
ck = torch.load(weights, map_location="cpu", weights_only=False)
sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
model.load_state_dict(sd); model.eval().cuda()

z = np.load(names_npz, allow_pickle=True); names = [str(n) for n in z["names"]]; ef = z["ef"].astype(float)
pred = []
with torch.no_grad():
    for i, n in enumerate(names):
        v = read(f"{ped_root}/Videos/{n}" if n.endswith(".avi") else f"{ped_root}/Videos/{n}.avi")
        need = (L - 1) * P + 1
        if len(v) < need:
            v = np.concatenate([v, np.repeat(v[-1:], need - len(v), 0)])
        starts = list(range(0, len(v) - need + 1, STRIDE)) or [0]
        clips = np.stack([v[s:s + need:P][:L] for s in starts])  # (C,L,H,W)
        x = torch.from_numpy((clips - mean) / std).float().cuda()[:, None].repeat(1, 3, 1, 1, 1)  # (C,3,L,H,W)
        pred.append(float(torch.cat([model(x[j:j + 8]) for j in range(0, len(x), 8)]).mean().item()))  # chunks of 8 clips: same result, lower peak memory
        if i % 200 == 0:
            print(i, len(names), flush=True)
pred = np.array(pred)
pd.DataFrame(dict(name=names, ef_true=ef, ef_pred=pred)).to_csv(out_csv, index=False)
keep = (ef < 40) | (ef >= 50)
print("EF prediction: MAE %.2f  R2 %.3f" % (np.abs(pred - ef).mean(), 1 - ((pred - ef) ** 2).sum() / ((ef - ef.mean()) ** 2).sum()))
print("AUROC EF<40 vs EF>=50 (score = -predicted EF): %.3f  (n abnormal %d, normal %d)" % (roc_auc_score(ef[keep] < 40, -pred[keep]), (ef < 40).sum(), (ef >= 50).sum()))
print("AUROC EF<50 vs EF>=50 (published HFrEF definition): %.3f" % roc_auc_score(ef < 50, -pred))
