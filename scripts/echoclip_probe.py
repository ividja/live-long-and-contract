"""EchoCLIP (Christensen et al. 2024, MIT; open_clip hf-hub:mkaichristensen/echo-clip) as an INDEPENDENT JUDGE on EchoNet-Dynamic videos (NOT a component of the method): mean image embedding over 8 frames per video; zero-shot text scores for EF phrases, LV hypertrophy and hyperdynamic function. Run with the isolated env: scratchpad/ev/bin/python -I scripts/echoclip_probe.py VAL|TEST
Output reports/phase3/echoclip/{split}.npz (names, ef, img_emb (n,512), text prompts and their embeddings)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch

split = sys.argv[1]; R = "data/EchoNet/raw/EchoNet-Dynamic"; fl = pd.read_csv(f"{R}/FileList.csv"); fl = fl[fl.Split == split]; model, _, pre = open_clip.create_model_and_transforms("hf-hub:mkaichristensen/echo-clip"); tok = open_clip.get_tokenizer("hf-hub:mkaichristensen/echo-clip"); model = model.cuda().eval()
mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).cuda()
PROMPTS = [f"THE LEFT VENTRICULAR EJECTION FRACTION IS ESTIMATED TO BE {k} %." for k in range(10, 91, 5)] + ["SEVERE LEFT VENTRICULAR HYPERTROPHY.", "MODERATE LEFT VENTRICULAR HYPERTROPHY.", "MILD LEFT VENTRICULAR HYPERTROPHY.", "NORMAL LEFT VENTRICULAR WALL THICKNESS.", "HYPERDYNAMIC LEFT VENTRICULAR SYSTOLIC FUNCTION.", "NORMAL LEFT VENTRICULAR SYSTOLIC FUNCTION.", "SEVERELY REDUCED LEFT VENTRICULAR SYSTOLIC FUNCTION.", "SMALL LEFT VENTRICULAR CAVITY SIZE.", "NORMAL LEFT VENTRICULAR CAVITY SIZE.", "DILATED LEFT VENTRICLE."]
with torch.no_grad():
    T = model.encode_text(tok(PROMPTS).cuda()); T = (T / T.norm(dim=-1, keepdim=True)).cpu().numpy()
E_, names, ef = [], [], []
for _, r in fl.iterrows():
    cap = cv2.VideoCapture(f"{R}/Videos/{r.FileName}.avi"); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f[:, :, 0])
    cap.release(); idx = np.linspace(0, len(fr) - 1, 8).astype(int); x = torch.from_numpy(np.stack([fr[i] for i in idx])).float().cuda() / 255; x = torch.nn.functional.interpolate(x[:, None].repeat(1, 3, 1, 1), size=224, mode="bicubic", align_corners=False).clamp(0, 1); x = (x - mean) / std
    with torch.no_grad():
        e = model.encode_image(x); e = e / e.norm(dim=-1, keepdim=True)
    E_.append(e.cpu().numpy()); names.append(r.FileName); ef.append(r.EF)
    if len(E_) % 200 == 0:
        print(len(E_), flush=True)
Path("reports/phase3/echoclip").mkdir(parents=True, exist_ok=True); np.savez(f"reports/phase3/echoclip/{split}.npz", names=np.array(names), ef=np.array(ef), emb=np.stack(E_), prompts=np.array(PROMPTS), text=T); print("done", flush=True)
