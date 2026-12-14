"""Published supervised EchoNet-Dynamic EF model (Ouyang et al. 2020) run zero-shot on CAMUS A4C sequences (standalone; run in the isolated venv). Usage:
  python -I scripts/eval_supervised_camus.py WEIGHTS ECHONET_ROOT CAMUS_NATIVE_NPZ OUT_CSV
Protocol follows the published CAMUS external test (arXiv 2210.11291): each ED->ES sequence is doubled by mirroring in time; clips are 32 frames, period 2 (short
sequences padded with the last frame), predictions averaged. CAMUS EF is biplane Simpson, EchoNet single-plane, so MAE has a protocol offset; AUROC does not."""
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import roc_auc_score

weights, root, npz, out_csv = sys.argv[1:5]
L, P = 32, 2


def read(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.stack(fr).astype(np.float32)


fl = pd.read_csv(f"{root}/FileList.csv"); train = fl[fl.Split == "TRAIN"].FileName.iloc[:400]
px = np.concatenate([read(f"{root}/Videos/{f}.avi").ravel()[::50] for f in train]); mean, std = float(px.mean()), float(px.std())
model = torchvision.models.video.r2plus1d_18(weights=None); model.fc = torch.nn.Linear(model.fc.in_features, 1)
# Legacy checkpoint; pickles audited earlier with pickletools (only torch/numpy/collections/codecs globals), so weights_only=False.
ck = torch.load(weights, map_location="cpu", weights_only=False)
model.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}); model.eval().cuda()
z = np.load(npz, allow_pickle=True); n = int(z["n"]); ef = z["ef"].astype(float); q = z["quality"]; names = z["names"]; pred = []
with torch.no_grad():
    for i in range(n):
        s = z[f"s{i}"].astype(np.float32); v = np.concatenate([s, s[-2::-1]]); need = (L - 1) * P + 1
        if len(v) < need:
            v = np.concatenate([v, np.repeat(v[-1:], need - len(v), 0)])
        starts = list(range(0, len(v) - need + 1, 16)) or [0]
        x = torch.from_numpy((np.stack([v[s0:s0 + need:P][:L] for s0 in starts]) - mean) / std).float().cuda()[:, None].repeat(1, 3, 1, 1, 1)
        pred.append(float(model(x).mean().item()))
pred = np.array(pred); df = pd.DataFrame(dict(name=names, quality=q, ef_true=ef, ef_pred=pred)); df.to_csv(out_csv, index=False)
print("EF MAE %.2f  bias(pred-true) %.2f  corr %.3f" % (np.abs(pred - ef).mean(), (pred - ef).mean(), np.corrcoef(pred, ef)[0, 1]))
for qq in ("Good", "Medium", "Poor"):
    m = q == qq; print(" ", qq, "MAE %.2f" % np.abs(pred[m] - ef[m]).mean())
keep = (ef < 40) | (ef >= 50)
print("AUROC EF<40 vs >=50: %.3f (n %d vs %d)" % (roc_auc_score(ef[keep] < 40, -pred[keep]), (ef < 40).sum(), (ef >= 50).sum()))
print("AUROC EF<50 vs >=50: %.3f" % roc_auc_score(ef < 50, -pred))
