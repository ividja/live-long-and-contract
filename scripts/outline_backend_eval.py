"""Does the tracker's deficit score survive when the GIVEN human ED outline is replaced by an outline from another model?
For each backend the ED outline of every adult-VAL video is replaced; we report (i) Dice against the human ED outline and (ii) the AUROC (EF < 40 % vs >= 50 %) of the tracker deficit score s_trk = -(1 - A_ES/A_ED), with the tracker of seed 0 and the outline as the only change.
Backends (callable: uint8 image (112,112) -> bool mask (112,112)):
  given      the human ED outline (reference)
  segmenter  our ED-trained segmenter (segED_adult_b48e40_c50), first frame
  external   any model registered in EXTERNAL below (BiomedParse, MedSAM2, MemSAM, SAMUS, ...): add a function that loads the model once and returns the LV-cavity mask; nothing else changes.
Output reports/outline_backends/{backend}.json.   Usage (uses adult VAL only; TPN_ALLOW_TEST=1 is needed only to import the shared modules): TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.outline_backend_eval BACKEND [N_VIDEOS]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = "data/EchoNet/raw/EchoNet-Dynamic"
from scripts.ring_echo import fac_of  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402

EXTERNAL = {}  # name -> factory returning fn(img_uint8) -> bool mask; e.g. EXTERNAL["biomedparse"] = lambda: make_biomedparse()


def to_uint8(f):
    lo, hi = np.percentile(f, [1, 99]); return (255 * np.clip((f - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


def backend(name):
    if name == "given": return None
    if name == "segmenter":
        from scripts.seg_ed_matrix import load_model
        net = load_model("adult_b48e40_c50")

        @torch.no_grad()
        def fn(img, raw):
            return (torch.sigmoid(net(torch.from_numpy(raw[None, None].astype(np.float32)).cuda()))[0, 0] > 0.5).cpu().numpy()
        return fn
    if name.startswith("cached:"):  # masks computed in another environment (scripts/outline_external_runner.py): array (n, 112, 112) in the order of `keep`
        M = np.load(f"reports/outline_backends/masks_{name[7:]}.npz")["masks"]; it = iter(range(len(M)))
        return lambda img, raw: M[next(it)]
    if name in EXTERNAL:
        f = EXTERNAL[name](); return lambda img, raw: f(img)
    raise SystemExit(f"unknown backend {name}; register it in EXTERNAL")


if __name__ == "__main__":
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 600; fn = backend(name); tag = name.replace(":", "_")
    d = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300); cy, em, ef = d["cycle"], d["ed"], d["ef"].astype(float)
    keep = np.where(((ef < 40) | (ef >= 50)) & (em.sum((1, 2)) >= 50))[0]; keep = np.random.default_rng(0).permutation(keep)[:n]
    c = yaml.safe_load(open("runs/b32d4_edonly_s4000/config.yaml")); trk = RegUNet(base=c["base"], depth=c["depth"]).cuda(); trk.load_state_dict(torch.load("runs/b32d4_edonly_s4000/model.pt")); trk.eval()
    if len(sys.argv) > 3 and sys.argv[3] == "export":  # write the frames the external environment must segment
        np.savez(sys.argv[4], frames=np.stack([to_uint8(cy[i][0]) for i in keep]), keep=keep); raise SystemExit
    dice, fac, ys = [], [], []
    for i in keep:
        m = em[i].astype(bool) if fn is None else fn(to_uint8(cy[i][0]), cy[i][0]).astype(bool)
        g = em[i].astype(bool); dice.append(2 * (m & g).sum() / (m.sum() + g.sum() + 1e-6))
        if m.sum() < 50: continue
        fac.append(fac_of(trk, cy[i], m)); ys.append(ef[i] < 40)
    fac = np.array(fac); ys = np.array(ys); res = dict(backend=name, n=int(len(fac)), dice_vs_human=float(np.mean(dice)), dice_sd=float(np.std(dice)), auroc_tracker_deficit=float(roc_auc_score(ys, fac)), n_outline_failed=int(len(keep) - len(fac)))
    Path("reports/outline_backends").mkdir(parents=True, exist_ok=True); json.dump(res, open(f"reports/outline_backends/{tag}.json", "w"), indent=1); print(res)
