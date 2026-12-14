"""Motion-gated label-free outline (diagnostic). Usage: python -m scripts.motion_gate_outline [N_VIDEOS]
The crude outline over-segments into dark regions that do not pulsate; the true cavity contracts strongly between ED and ES. Steps (fixed in advance):
(1) track ED->ES with the tracker + per-video refinement on the REVERSED window (ES first), so the final field lives on the ED grid and pulls from ES;
(2) contraction map C(p) = -log det(I + grad D)(p) on the ED grid; (3) Otsu threshold of C inside the crude ED outline (label-free); (4) gated outline =
crude outline intersected with {C > threshold}, largest component, holes filled; ES outline = the gated ED outline carried to the ES frame by the field.
Tracker: runs/trk7_ss (itself trained with weak label-free outlines). Human outlines are used only for the Dice evaluation at the end."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.crude_outline import crude_cavity  # noqa: E402
from scripts.multibeat_auto import largest_component  # noqa: E402
from scripts.train_baseline import band_masks, load, predict_fields  # noqa: E402
from src.losses.registration import jacobian_det  # noqa: E402
from src.models.refine import chain_fields, refine  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402


def fill(m):
    ff = m.astype(np.uint8).copy(); cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 2); return m | (ff == 0)


def gated_outline(model, cyc, tracker_device="cuda"):
    """cyc (T,H,W) ED->ES window. Returns (crude ED mask, gated ED mask, gated ES mask)."""
    crude = crude_cavity(cyc[0].astype(np.float32))
    if crude.sum() < 150:
        return crude, crude, crude
    rev = torch.from_numpy(cyc[::-1].astype(np.float32).copy()).cuda(); band = band_masks(crude[None], 7)[0]
    with torch.no_grad():
        D = chain_fields(predict_fields(model, rev))
    D = refine(rev, D, steps=100, lam=0.5, inc_mask=torch.from_numpy(band)[None, None].cuda(), lam_inc=20.0, lam_fold=100.0)[-1:]  # (1,2,H,W): ED grid, pulls from ES
    det = jacobian_det(D)[0].clamp_min(1e-3).cpu().numpy(); C = np.zeros(crude.shape, np.float32); C[:det.shape[0], :det.shape[1]] = -np.log(det)  # >0: contraction
    v = C[crude]; lo, hi = np.percentile(v, 2), np.percentile(v, 98); u8 = np.clip((C - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(u8[crude].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); gate = (u8 > thr) & (C > 0)
    ed = fill(largest_component(cv2.morphologyEx((crude & gate).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)))
    ys, xs = np.nonzero(ed); Dn = D[0].cpu().numpy(); es = np.zeros_like(ed)
    px = np.clip(np.round(xs + Dn[0][ys, xs]).astype(int), 0, ed.shape[1] - 1); py = np.clip(np.round(ys + Dn[1][ys, xs]).astype(int), 0, ed.shape[0] - 1); es[py, px] = True
    es = fill(cv2.morphologyEx(es.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)); return crude, ed, es


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trk7_ss/model.pt")); model.eval()
    va = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "VAL", 1300); dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1); R = []; GE, GS = [], []
    for i in range(0, 2 * n, 2):
        c, e, s = gated_outline(model, va["cycle"][i]); GE.append(e); GS.append(s); R.append([dice(c, va["ed"][i]), dice(e, va["ed"][i]), dice(c, va["es"][i]), dice(s, va["es"][i]), e.sum() / max(c.sum(), 1)])
    np.savez("data/cache/gated_val.npz", ed=np.stack(GE), es=np.stack(GS), idx=np.arange(0, 2 * n, 2))
    R = np.array(R); print(f"{n} validation videos (human outlines for evaluation only): Dice ED crude {R[:,0].mean():.3f} -> motion-gated {R[:,1].mean():.3f}   ES crude {R[:,2].mean():.3f} -> gated+carried {R[:,3].mean():.3f}   (gated/crude area {np.median(R[:,4]):.2f})")
    print("gated Dice > 0.8 at ED in %.0f%% of videos, at ES in %.0f%%" % (100 * (R[:, 1] > 0.8).mean(), 100 * (R[:, 3] > 0.8).mean()))
