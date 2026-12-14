"""EchoCLIP zero-shot LVH text scores on EchoNet-LVH ED frames (judge / baseline). Run: scratchpad/ev/bin/python -I scripts/echoclip_lvh.py"""
from pathlib import Path

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch

R = Path("data/echonet_lvh_raw"); S = pd.read_csv(R / "subset.csv", index_col=0); M = pd.read_csv(R / "MeasurementsList.csv"); L = M[M.Calc == "LVIDd"].groupby("HashedFileName").first()
model, _, pre = open_clip.create_model_and_transforms("hf-hub:mkaichristensen/echo-clip"); tok = open_clip.get_tokenizer("hf-hub:mkaichristensen/echo-clip"); model = model.cuda().eval()
mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).cuda()
P = ["SEVERE LEFT VENTRICULAR HYPERTROPHY.", "MODERATE LEFT VENTRICULAR HYPERTROPHY.", "MILD LEFT VENTRICULAR HYPERTROPHY.", "NORMAL LEFT VENTRICULAR WALL THICKNESS.", "THE INTERVENTRICULAR SEPTUM IS THICKENED.", "NORMAL SEPTAL THICKNESS."]
with torch.no_grad():
    T = model.encode_text(tok(P).cuda()); T = T / T.norm(dim=-1, keepdim=True)
names, S_ = [], []
for n in S.index:
    f = R / "videos" / f"{n}.avi"
    if not f.exists() or n not in L.index:
        continue
    cap = cv2.VideoCapture(str(f)); cap.set(1, int(L.loc[n].Frame)); ok, fr = cap.read(); cap.release()
    if not ok:
        continue
    x = torch.from_numpy(fr[:, :, 0].astype(np.float32) / 255).cuda()[None, None]; x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bicubic").clamp(0, 1).repeat(1, 3, 1, 1); x = (x - mean) / std
    with torch.no_grad():
        e = model.encode_image(x); e = e / e.norm(dim=-1, keepdim=True)
    S_.append((e @ T.T).cpu().numpy()[0] * 100); names.append(n)
np.savez("reports/phase3/lvh/echoclip.npz", names=np.array(names), S=np.stack(S_), prompts=np.array(P)); print("done", len(names))
