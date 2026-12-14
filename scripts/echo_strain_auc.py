"""Label-free abnormality baseline on EchoNet: regional strain from a trained baseline -> Mahalanobis distance from normal
training hearts -> AUROC for EF<40 vs EF>=50 on the VAL split. Usage: python scripts/echo_strain_auc.py RUN_NAME [n_normal_train]"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.metrics.strain import segment_masks, segment_strain, total_field  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402


@torch.no_grad()
def features(model, data, band_k, idx):
    out = []
    bands = band_masks(data["ed"], band_k)
    for i in idx:
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()
        D = total_field(predict_fields(model, cyc))
        seg, u, v = segment_masks(data["ed"][i], bands[i])
        out.append(segment_strain(D, seg, u, v))  # (6,2)
    return np.stack(out)  # (N,6,2)


def mahalanobis_auc(ftr, fva, ef_va, flat):
    xtr, xva = flat(ftr), flat(fva)
    lw = LedoitWolf().fit(xtr)
    score = lw.mahalanobis(xva) ** 0.5
    keep = (ef_va < 40) | (ef_va >= 50)
    return roc_auc_score(ef_va[keep] < 40, score[keep])


def main(name, n_norm=2000):
    cfg = yaml.safe_load(open(f"runs/{name}/config.yaml"))
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda()
    model.load_state_dict(torch.load(f"runs/{name}/model.pt")); model.eval()
    tr, va = load(cfg, "TRAIN", cfg["n_train"]), load(cfg, "VAL", 1300)
    normal = np.nonzero(tr["ef"] >= 50)[0][:n_norm]
    ftr = features(model, tr, cfg["band_k"], normal)
    fva = features(model, va, cfg["band_k"], range(len(va["cycle"])))
    res = {"regional_12": mahalanobis_auc(ftr, fva, va["ef"], lambda f: f.reshape(len(f), -1)),
           "global_2": mahalanobis_auc(ftr, fva, va["ef"], lambda f: f.mean(1)),
           "n_val": int(len(va["ef"])), "n_abnormal": int((va["ef"] < 40).sum()), "n_normal": int((va["ef"] >= 50).sum())}
    yaml.safe_dump(res, open(f"runs/{name}/strain_auc.yaml", "w"))
    print(name, res)


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
