"""Export a released bundle (scripts/export_release_models.py) to ONNX for the in-browser demo (demo/web): unet.onnx (ED outline) and motion.onnx
(tracker -> chained fields -> tracked wedges -> circuit breaks, and the deviation features), plus stats.json. Checks ONNX against PyTorch on test windows.
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. python -m scripts.export_onnx camus|acdc  -> release_models/{ds}/web/"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.core import Bundle, circuit_breaks, circuit_inputs, deviation_features, ring, track, wedges  # noqa: E402
from src.models.refine import chain_fields  # noqa: E402
from src.models.warp import warp  # noqa: E402

ds = sys.argv[1]; OUT = Path(f"release_models/{ds}/web"); OUT.mkdir(parents=True, exist_ok=True); bd = Bundle(f"release_models/{ds}/llc_{ds}.pt", "cpu")


def grad(f, dim):  # torch.gradient with unit spacing and edge_order 1
    n = f.shape[dim]; i = lambda a, b: f.narrow(dim, a, b - a)
    inner = (i(2, n) - i(0, n - 2)) / 2; first = i(1, 2) - i(0, 1); last = i(n - 1, n) - i(n - 2, n - 1)
    return torch.cat([first, inner, last], dim)


class Motion(torch.nn.Module):
    """win (25,112,112), ed (112,112), wedges (6,112,112), ring (112,112) -> breaks (6,24), area ratio A_ES/A_ED under the tracker, mean |div D| in the tracked ring at ES, ring pixels."""

    def __init__(self, tracker, circuit):
        super().__init__(); self.trk, self.circ = tracker, circuit

    def forward(self, win, ed, wedge, rng):
        x = win[:, None]; D = chain_fields(self.trk(torch.cat([x[1:], x[:-1]], 1))); T = D.shape[0]
        foot = warp(wedge[None].expand(T, -1, -1, -1), D).permute(1, 0, 2, 3); q = self.circ(win[None, None] * foot[None])[0]
        b = torch.linalg.vector_norm(q[:, 1:] - q[:, :1], dim=-1)
        e = ed[None, None]; A = warp(e.expand(T, -1, -1, -1), D)[:, 0].flatten(1).sum(1); t = torch.argmin(A)
        d = torch.index_select(D, 0, t.reshape(1))[0]; dx = (grad(d[0], 0), grad(d[0], 1)); dy = (grad(d[1], 0), grad(d[1], 1)); div = dx[1] + dy[0]
        rw = (warp(rng[None, None], d[None])[0, 0] > 0.5).float(); absdiv = (div.abs() * rw).sum() / rw.sum().clamp(min=1)
        ratio = warp(e, D[-1:]).sum() / e.sum()
        return b, ratio, absdiv, rw.sum()


m = Motion(bd.tracker, bd.circuit).eval(); w0 = torch.zeros(25, 112, 112); e0 = torch.zeros(112, 112); e0[30:80, 40:70] = 1
torch.onnx.export(m, (w0, e0, torch.zeros(6, 112, 112), torch.zeros(112, 112)), OUT / "motion.onnx", input_names=["win", "ed", "wedges", "ring"], output_names=["breaks", "ratio", "absdiv", "ring_px"], opset_version=18, dynamo=False)
torch.onnx.export(bd.unet, (torch.zeros(1, 1, 112, 112),), OUT / "unet.onnx", input_names=["frame"], output_names=["logits"], opset_version=18, dynamo=False)
S = {k: np.asarray(v).tolist() for k, v in bd.stats.items()}; json.dump(dict(meta=bd.meta, stats=S), open(OUT / "stats.json", "w"))

# check: ONNX (onnxruntime) against PyTorch on test windows
import onnxruntime as ort  # noqa: E402
from scripts.matrix_ours import get  # noqa: E402
so = ort.InferenceSession(str(OUT / "motion.onnx")); su = ort.InferenceSession(str(OUT / "unet.onnx")); cy, em, _, _ = get(ds, "test"); err = []
for i in [i for i in range(len(cy)) if em[i].sum() >= 50][:5]:
    w = cy[i].astype(np.float32); m_ = em[i].astype(bool); x, D = track(bd.tracker, w); b_pt = circuit_breaks(bd.circuit, circuit_inputs(x, D, m_, bd.view)); v_pt = deviation_features(x, D, m_)
    b, r, a, _ = so.run(None, dict(win=w, ed=m_.astype(np.float32), wedges=wedges(m_, bd.view).astype(np.float32), ring=ring(m_, 7)))
    u_pt = bd.unet(torch.from_numpy(w[:1][None])).detach().numpy(); u = su.run(None, dict(frame=w[:1][None]))[0]
    err.append([np.abs(b - b_pt).max(), abs((1 - r) - v_pt[0]), abs(a - v_pt[1]), np.abs(u - u_pt).max()])
E = np.max(err, 0); print(f"max |ONNX - PyTorch|: breaks {E[0]:.2e}, area change {E[1]:.2e}, |div| {E[2]:.2e}, U-Net logits {E[3]:.2e}")
print({f.name: round(f.stat().st_size / 1e6, 1) for f in OUT.iterdir()})
