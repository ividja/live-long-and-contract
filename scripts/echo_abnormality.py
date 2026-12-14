"""Label-free abnormality scores on EchoNet from a trained baseline; fit on normal TRAIN hearts only, AUROC on VAL
(EF<40 vs EF>=50). Usage: python -m scripts.echo_abnormality RUN_NAME"""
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
from src.models.warp import warp  # noqa: E402


@torch.no_grad()
def extract(model, data, band_k, idx):
    bands = band_masks(data["ed"], band_k); strain, ratio = [], []
    for i in idx:
        cyc = torch.from_numpy(data["cycle"][i].astype(np.float32)).cuda()
        D = total_field(predict_fields(model, cyc))
        seg, u, v = segment_masks(data["ed"][i], bands[i])
        strain.append(segment_strain(D, seg, u, v))
        ed = torch.from_numpy(data["ed"][i].astype(np.float32))[None, None].cuda()
        ratio.append(float(warp(ed, D).sum() / ed.sum()))  # tracked ES/ED cavity area
    return np.stack(strain).reshape(len(idx), -1), np.array(ratio)


def robust_z(x, ref, clip=5):
    med = np.median(ref, 0); mad = np.median(np.abs(ref - med), 0) * 1.4826 + 1e-8
    return np.clip((x - med) / mad, -clip, clip)


def scores(ftr, rtr, fva, rva):
    out = {}
    out["mahalanobis"] = LedoitWolf().fit(ftr).mahalanobis(fva) ** 0.5
    ztr, zva = robust_z(ftr, ftr), robust_z(fva, ftr)
    out["robust_mahalanobis"] = LedoitWolf().fit(ztr).mahalanobis(zva) ** 0.5
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-8
    a_tr, a_va = (ftr - mu) / sd, (fva - mu) / sd
    pc1 = np.linalg.svd(a_tr, full_matrices=False)[2][0]
    sign = np.sign(np.corrcoef(a_tr @ pc1, 1 - rtr)[0, 1])  # orient by tracked cavity shrinkage, not by disease labels
    out["reduced_deformation_pc1"] = -sign * (a_va @ pc1)
    out["tracked_cavity_area_ratio"] = rva  # larger ES/ED area ratio = less ejection
    return out


def main(name, n_norm=2000):
    cfg = yaml.safe_load(open(f"runs/{name}/config.yaml"))
    model = RegUNet(base=cfg["base"], depth=cfg["depth"]).cuda()
    model.load_state_dict(torch.load(f"runs/{name}/model.pt")); model.eval()
    tr, va = load(cfg, "TRAIN", cfg["n_train"]), load(cfg, "VAL", 1300)
    normal = np.nonzero(tr["ef"] >= 50)[0][:n_norm]
    ftr, rtr = extract(model, tr, cfg["band_k"], normal)
    fva, rva = extract(model, va, cfg["band_k"], range(len(va["ef"])))
    keep = (va["ef"] < 40) | (va["ef"] >= 50)
    res = {k: float(roc_auc_score(va["ef"][keep] < 40, s[keep])) for k, s in scores(ftr, rtr, fva, rva).items()}
    yaml.safe_dump(res, open(f"runs/{name}/abnormality_auc.yaml", "w")); print(name, res)


if __name__ == "__main__":
    main(sys.argv[1])
