"""Score the segmentation network on the cached ED->ES cycles of adult val (even = dev half, odd = check half). Usage:
  python -m scripts.eval_seg RUN NAME [dev|check]     saves data/cache/variants/NAME[@check].npy = predicted ES/ED cavity area ratio (larger = abnormal)
Also prints Dice of the predicted last-frame mask vs the human ES outline and of the first frame vs the ED outline (evaluation only)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import load  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.metrics.tracking import dice  # noqa: E402
from src.metrics.volume import disc_volume  # noqa: E402
from src.models.unet import SegUNet  # noqa: E402


@torch.no_grad()
def main(run, name, half="dev"):
    va = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "VAL", 1300); idx = np.arange(1 if half == "check" else 0, len(va["ef"]), 2)
    cfgp = Path(f"runs/{run}/seg_cfg.txt"); b, d = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3)
    net = SegUNet(base=b, depth=d).cuda(); net.load_state_dict(torch.load(f"runs/{run}/model.pt")); net.eval(); ratios, vratios, d_ed, d_es = [], [], [], []
    for i in idx:
        x = std_frames(torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda()[:, None]); m = (torch.sigmoid(net(x)) > 0.5)[:, 0].cpu().numpy()
        a = m.reshape(len(m), -1).sum(1).astype(float); ratios.append(a[-1] / max(a[0], 1.0)); vratios.append(disc_volume(m[-1]) / max(disc_volume(m[0]), 1.0)); d_ed.append(dice(m[0], va["ed"][i])); d_es.append(dice(m[-1], va["es"][i]))
    sfx = '@check' if half == 'check' else ''; np.save(f"data/cache/variants/{name}{sfx}.npy", np.array(ratios)); np.save(f"data/cache/variants/{name}_vol{sfx}.npy", np.array(vratios))
    print(f"{name} [{half}] Dice ED {np.mean(d_ed):.3f}  Dice ES {np.mean(d_es):.3f}  (published supervised segmentation Dice 0.92)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
