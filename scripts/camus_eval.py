"""Zero-shot evaluation of the EchoNet-trained models on CAMUS A4C (ED -> ES half beat). Nothing is trained or tuned on CAMUS.
Usage: python -m scripts.camus_eval [SEG_RUN] [TRACKER_RUN]   (default seg_n100, trk6_s0). Uses the CAMUS TRAIN+VAL patients (450); the official TEST split is not touched.
Per patient: segmentation Dice at ED/ES; tracker (chained, and refined) Dice of the warped ED mask vs the human ES mask, with the human ED mask
(development protocol) and with the predicted ED mask (automatic); tracked/segmented cavity-area ratio for EF AUROC. Output: reports/camus/zeroshot.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.train_baseline import band_masks, predict_fields  # noqa: E402
from scripts.train_seg import std_frames  # noqa: E402
from src.metrics.tracking import dice  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402
from src.models.warp import warp  # noqa: E402


def main(seg_run="seg_n100", trk_run="trk6_s0"):
    z = [np.load(f"data/cache/camus_{s}_4ch.npz") for s in ("train", "val")]
    cyc = np.concatenate([a["cycle"] for a in z]); ed = np.concatenate([a["ed"] for a in z]); es = np.concatenate([a["es"] for a in z])
    ef = np.concatenate([a["ef"] for a in z]); q = np.concatenate([a["quality"] for a in z]); names = np.concatenate([a["names"] for a in z])
    b, d = (int(v) for v in Path(f"runs/{seg_run}/seg_cfg.txt").read_text().split())
    seg = SegUNet(base=b, depth=d).cuda(); seg.load_state_dict(torch.load(f"runs/{seg_run}/model.pt")); seg.eval()
    trk = RegUNet(base=16, depth=3).cuda(); trk.load_state_dict(torch.load(f"runs/{trk_run}/model.pt")); trk.eval()
    rows = []
    for i in range(len(cyc)):
        x = torch.from_numpy(cyc[i].astype(np.float32)).cuda()
        with torch.no_grad():
            pm = (torch.sigmoid(seg(std_frames(x[:, None]))) > 0.5)[:, 0].cpu().numpy()
            D0 = chain_fields(predict_fields(trk, x))
        pm0 = largest_component(pm[0]); r = dict(name=names[i], quality=q[i], ef=ef[i], dice_noop=dice(ed[i], es[i]),
                                                 seg_dice_ed=dice(pm0, ed[i]), seg_dice_es=dice(largest_component(pm[-1]), es[i]),
                                                 seg_ratio=pm[-1].sum() / max(pm[0].sum(), 1.0))
        for tag, m0 in (("hum", ed[i]), ("pred", pm0)):
            band = torch.from_numpy(band_masks(m0[None], 7))[None].cuda()[0]
            m = torch.from_numpy(m0.astype(np.float32))[None, None].cuda()
            D1 = refine(x, D0, steps=100, lam=0.5, inc_mask=band[None], lam_inc=20.0, lam_fold=100.0)
            for k, D in (("raw", D0), ("ref", D1)):
                w = warp(m, D[-1:])[0, 0].cpu().numpy() > 0.5
                r[f"dice_{tag}_{k}"] = dice(w, es[i]); r[f"ratio_{tag}_{k}"] = w.sum() / max(m0.sum(), 1.0)
        rows.append(r)
        if i % 25 == 0:
            print(i, flush=True)
    df = pd.DataFrame(rows); Path("reports/camus").mkdir(parents=True, exist_ok=True); df.to_csv("reports/camus/zeroshot.csv", index=False)
    print(df.drop(columns=["name"]).groupby("quality").mean(numeric_only=True).round(3).T); print("ALL"); print(df.mean(numeric_only=True).round(3))
    for lab, sel in (("EF<40 vs >=50", (df.ef < 40) | (df.ef >= 50)),):
        y = (df.ef[sel] < 40).astype(int)
        for c in [c for c in df.columns if c.startswith("ratio") or c == "seg_ratio"]:
            print(f"AUROC {lab} {c}: {roc_auc_score(y, df[c][sel]):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
