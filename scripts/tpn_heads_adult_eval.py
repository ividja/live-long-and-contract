"""T3 scoring on adult A4C: local heads reading the wall or the cavity wedge; global 'least change = abnormal' rule (a = -mean_s,t z of the break
||q - q_ED||, z vs 500 normal reference hearts per segment and frame). Direction fixed in advance. Development (even) and check (odd) halves of val.
Usage: python -m scripts.tpn_heads_adult_eval OUT_PREFIX"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from scripts.train_local_adult import region_masks  # noqa: E402
from src.models.local_noether import LocalHeads  # noqa: E402


def auroc(ef, s):
    keep = (ef < 40) | (ef >= 50)
    return float(roc_auc_score(ef[keep] < 40, s[keep]))


def main(prefix):
    cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}
    va, tr = load(cfg, "VAL", 1300), load(cfg, "TRAIN", 2500); Fv, Ft = dict(np.load("data/cache/fields_adult_val.npz")), dict(np.load("data/cache/fields_adult_train.npz"))
    nrm = np.nonzero(Ft["ef"] >= 50)[0][:500]; bv, bt = band_masks(va["ed"], 7), band_masks(tr["ed"], 7); ef = va["ef"]
    halves = {"dev": np.arange(0, len(ef), 2), "check": np.arange(1, len(ef), 2)}; rows = []
    for foot in ("wall", "cavity"):
        for seed in range(3):
            path = Path(f"runs/lna_shared_{foot}_s{seed}/model.pt")
            if not path.exists():
                continue
            heads = LocalHeads("shared", 6, 4).cuda(); heads.load_state_dict(torch.load(path)); heads.eval()
            Qr = np.stack([qtraj(heads, tr["cycle"][i], region_masks(tr["ed"][i], bt[i], foot), Ft["fields"][i]) for i in nrm])
            Qv = np.stack([qtraj(heads, va["cycle"][i], region_masks(va["ed"][i], bv[i], foot), Fv["fields"][i]) for i in range(len(ef))])
            brk = lambda Q: np.linalg.norm(Q[:, :, 1:] - Q[:, :, :1], axis=-1)
            Br = brk(Qr); z = (brk(Qv) - Br.mean(0)) / (Br.std(0) + 1e-6); a = -z.mean((1, 2))
            for h, idx in halves.items():
                rows.append(dict(foot=foot, seed=seed, half=h, score="local heads, least change = abnormal", auroc=auroc(ef[idx], a[idx])))
            print(foot, seed, "dev %.3f check %.3f" % (auroc(ef[halves["dev"]], a[halves["dev"]]), auroc(ef[halves["check"]], a[halves["check"]])), flush=True)
            np.save(f"data/cache/variants/heads_{foot}_s{seed}_score.npy", a)
    df = pd.DataFrame(rows); df.to_csv(f"{prefix}_results.csv", index=False); print(df.groupby(["foot", "half"]).auroc.agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
