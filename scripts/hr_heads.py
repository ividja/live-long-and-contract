"""Heart rate from the Noether heads (Penrose replication): adult tracker -> chained fields D from frame 0 -> wedge footprints of the frame-0 segmenter mask -> shared head q (6 wedges, T, 4).
  hd_q  : autocorrelation of the centred head trajectory q_t (summed over wedges and outputs)
  hd_brk: autocorrelation of the break signal |q_t - q_0| (mean over wedges)
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_heads"""
import cv2, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, pearsonr
from scripts.hr_estimate import load, read
from scripts.hr_tracker import load_trk, hr_ac
from scripts.hr_hmcqu_ref import ITEMS
from scripts.train_baseline import predict_fields
from src.metrics.strain import segment_masks
from src.models.conservation import ConsHead
from src.models.local_noether import LocalHeads, sector_footprints
from src.models.refine import chain_fields
from scripts.multibeat_auto import largest_component


class Shared(LocalHeads):
    def __init__(self):
        torch.nn.Module.__init__(self); self.kind = "shared"; self.n_seg = 6; self.heads = torch.nn.ModuleList([ConsHead(k=4)])


@torch.no_grad()
def run(v, trk, seg, head):
    z = torch.from_numpy(((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)).cuda(); m0 = (torch.sigmoid(seg(z[:1, None]))[:, 0] > .5).cpu().numpy()[0]; m0 = largest_component(m0)
    if m0.sum() < 100: return None
    D = chain_fields(predict_fields(trk, z)); sg = torch.from_numpy(segment_masks(m0, m0.astype(np.float32), 3)[0]).cuda(); X = (z[None] * sector_footprints(sg, D)).float(); q = head(X[None])[0].cpu().numpy()  # (6,T,4)
    return q


if __name__ == "__main__":
    trk = load_trk("b32d4_edonly_s4000"); seg = load("adult_b48e40_c50"); head = Shared().cuda(); head.load_state_dict(torch.load("runs/v2seedhead_adult_s0.pt")); head.eval(); out = []
    for name, p, a, b in ITEMS:
        v, fps = read(p); v = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in v]); q = run(v, trk, seg, head)
        if q is None: continue
        print(q.shape, len(v)) if not out else None; T = q.shape[1]; qc = q - q.mean(1, keepdims=True); brk = np.linalg.norm(q - q[:, :1], axis=-1).mean(0)
        # trajectory autocorrelation summed over wedges/outputs
        lo = 2; ac = np.array([np.mean(np.sum(qc[:, :T - l] * qc[:, l:], axis=-1)) for l in range(int(.6 * T) + 2)]); ac = ac / (ac[0] + 1e-9)
        from scripts.hr_estimate import best_lag
        l0 = max(2, int(round(60 * fps / 160))); l1 = min(int(round(60 * fps / 40)), int(.6 * T)); hi_ = min(l1, len(ac) - 1)
        if hi_ <= l0 + 1: continue
        lag, _ = best_lag(ac, np.arange(l0, hi_ + 1))
        out.append(dict(name=name, ref=60 * fps / (b - a), hd_q=60 * fps / lag, hd_brk=hr_ac(brk, fps)))
    df = pd.DataFrame(out).merge(pd.read_csv("reports/hr/hr_hmcqu.csv")[["name", "seg_ac"]], on="name").merge(pd.read_csv("reports/hr/hr_tracker_hmcqu.csv")[["name", "trk_spd"]], on="name"); df.to_csv("reports/hr/hr_heads_hmcqu.csv", index=False)
    for k in ["hd_q", "hd_brk", "trk_spd", "seg_ac"]:
        m = df[["ref", k]].dropna(); e = m[k] - m.ref
        print(k, "n", len(m), "MAE %.1f" % e.abs().mean(), "bias %.1f" % e.mean(), "within10 %.2f" % (e.abs() < 10).mean(), "r %.2f" % pearsonr(m.ref, m[k])[0], "rho %.2f" % spearmanr(m.ref, m[k])[0])
