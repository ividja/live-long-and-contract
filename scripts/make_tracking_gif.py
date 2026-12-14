"""GIF of tracked LV contours through the ED->ES half beat. Usage: python -m scripts.make_tracking_gif OUT.gif
Rows: one normal (EF>=60) and one low-EF (EF<30) VAL video. Columns: Baseline B tracker | our learned-conservation tracker (g5 seed 1).
Red = ED contour carried forward by the composed displacement field; cyan = true ED contour; green = true ES contour."""
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load, predict_fields  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402

S = 3  # upscale


def contour(img, mask, colour, thick=1):
    m = cv2.resize(mask.astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, colour, thick)


@torch.no_grad()
def track(model, cyc, ed):
    d = predict_fields(model, cyc); D = d[0:1]; Ds = [torch.zeros_like(D), D]
    for t in range(1, len(d)):
        D = compose(d[t:t + 1], D); Ds.append(D)
    edt = torch.from_numpy(ed.astype(np.float32))[None, None].cuda()
    return [(warp(edt, x)[0, 0] > 0.5).cpu().numpy() for x in Ds], [float(warp(edt, x).sum() / edt.sum()) for x in Ds]


def load_model(path, key=None):
    sd = torch.load(path); sd = sd[key] if key else sd
    m = RegUNet(base=16, depth=3).cuda(); m.load_state_dict(sd); m.eval(); return m


def main(out):
    cfg = yaml.safe_load(open("runs/echo_B_s0/config.yaml")); va = load(cfg, "VAL", 300); ef = va["ef"]
    models = [("Baseline B tracker", load_model("runs/echo_B_s0/model.pt")), ("Ours: learned conservation (g5)", load_model("runs/g5_s1/model.pt", "model"))]
    picks = [int(np.nonzero(ef >= 60)[0][1]), int(np.nonzero(ef < 30)[0][0])]
    rows = []
    for i in picks:
        cyc = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()
        rows.append((i, [track(m, cyc, va["ed"][i]) for _, m in models]))
    T = len(va["cycle"][picks[0]]); frames = []
    for t in list(range(T)) + [T - 1] * 6:  # hold the last frame
        row_imgs = []
        for i, res in rows:
            panels = []
            for (name, _), (masks, ratios) in zip(models, res):
                g = va["cycle"][i][t].astype(np.float32); g = np.clip((g - g.min()) / (np.ptp(g) + 1e-6) * 255, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(cv2.resize(g, None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
                contour(img, va["ed"][i], (0, 220, 255)); contour(img, va["es"][i], (0, 255, 0)); contour(img, masks[t], (255, 40, 40), 2)
                cv2.putText(img, f"{name}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(img, f"cavity area vs ED: {ratios[t]:.2f}  (true ES: {va['es'][i].sum() / va['ed'][i].sum():.2f})", (4, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
                cv2.putText(img, f"EF {ef[i]:.0f}%   frame {t + 1}/{T}", (4, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                panels.append(img)
            row_imgs.append(np.hstack(panels))
        frames.append(np.vstack(row_imgs))
    imageio.mimsave(out, frames, duration=0.12, loop=0)
    print("wrote", out, len(frames), "frames", frames[0].shape)


if __name__ == "__main__":
    main(sys.argv[1])
