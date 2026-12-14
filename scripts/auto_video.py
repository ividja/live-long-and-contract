"""B4: fully automatic EF-like measure from the WHOLE video with the weakly supervised segmentation network: cavity area per frame, beat
detection from the area curve (peaks = ED, troughs = ES), score = median over beats of trough/preceding-peak area (larger = abnormal).
Uses neither the human ED outline nor the labelled ED/ES frame indices at test time. Usage: python -m scripts.auto_video RUN NAME [dev|check]"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.datasets.echonet import read_video  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402


@torch.no_grad()
def main(run, name, half="dev"):
    root = "data/EchoNet/raw/EchoNet-Dynamic"
    va = load({"data_seed": 0, "data_root": root}, "VAL", 1300); idx = np.arange(1 if half == "check" else 0, len(va["ef"]), 2)
    b, d = (int(v) for v in Path(f"runs/{run}/seg_cfg.txt").read_text().split()); net = SegUNet(base=b, depth=d).cuda(); net.load_state_dict(torch.load(f"runs/{run}/model.pt")); net.eval()
    out, nbeats = [], []
    for i in idx:
        v = read_video(f"{root}/Videos/{va['names'][i]}.avi")  # whole video, 112x112
        x = std_frames(torch.from_numpy(v).cuda()[:, None]); a = []
        for j in range(0, len(x), 128):
            a.append((torch.sigmoid(net(x[j:j + 128])) > 0.5).flatten(1).sum(1).float().cpu().numpy())
        a = np.concatenate(a); sm = np.convolve(a, np.ones(5) / 5, mode="same")
        prom = 0.1 * (sm.max() - sm.min()) + 1e-6
        pk, _ = find_peaks(sm, distance=12, prominence=prom); tr, _ = find_peaks(-sm, distance=12, prominence=prom); ratios = []
        for t in tr:
            prev = pk[pk < t]
            if len(prev):
                ratios.append(sm[t] / max(sm[prev[-1]], 1.0))
        out.append(float(np.median(ratios)) if ratios else float(sm.min() / max(sm.max(), 1.0))); nbeats.append(len(ratios))
    np.save(f"data/cache/variants/{name}{'@check' if half == 'check' else ''}.npy", np.array(out)); print(name, "done", len(out), "median beats per video", float(np.median(nbeats)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
