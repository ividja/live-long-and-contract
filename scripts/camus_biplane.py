"""Single-plane bias test on CAMUS with HUMAN cavity masks (no tracker noise): EF label (expert biplane Simpson) vs (a) A4C area fraction, (b) A4C single-plane method of discs, (c) A2C only, (d) biplane method of discs from both views' human ED/ES masks. Correlation and AUROC EF<40 vs >=50 and high-EF (>=65 vs 50-60 because few EF>=70)."""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.camus import read_cfg  # noqa: E402

R = Path("data/camus/CAMUS_public/database_nifti"); NB = 20


def widths(m):
    """principal axis of the mask; widths of NB slices along it (pixel units) and long-axis length."""
    ys, xs = np.nonzero(m)
    if len(ys) < 20:
        return None, 0
    P = np.stack([xs, ys], 1).astype(float); c = P.mean(0); ev, evec = np.linalg.eigh(np.cov((P - c).T)); u = evec[:, -1]; v = evec[:, 0]; a = (P - c) @ u; b = (P - c) @ v; lo, hi = a.min(), a.max(); edges = np.linspace(lo, hi, NB + 1); w = np.zeros(NB)
    for k in range(NB):
        s = (a >= edges[k]) & (a < edges[k + 1] + (1e-6 if k == NB - 1 else 0)); w[k] = b[s].max() - b[s].min() if s.sum() else 0
    return w, hi - lo


rows = []
for p in sorted(R.glob("patient*")):
    pid = p.name
    try:
        ef = float(read_cfg(p / "Info_4CH.cfg")["EF"]); o = {}
        for view in ("4CH", "2CH"):
            for ph in ("ED", "ES"):
                m = np.asarray(nib.load(str(p / f"{pid}_{view}_{ph}_gt.nii.gz")).dataobj).T == 1; o[(view, ph)] = (m.sum(), *widths(m))
    except Exception:
        continue
    if any(o[k][1] is None for k in o):
        continue
    a4 = 1 - o[("4CH", "ES")][0] / o[("4CH", "ED")][0]; a2 = 1 - o[("2CH", "ES")][0] / o[("2CH", "ED")][0]
    V = lambda ph, v: np.pi / 4 * np.sum(o[(v, ph)][1] ** 2) * o[(v, ph)][2] / NB; v4 = 1 - V("ES", "4CH") / V("ED", "4CH"); v2 = 1 - V("ES", "2CH") / V("ED", "2CH")
    Vb = lambda ph: np.pi / 4 * np.sum(o[("4CH", ph)][1] * o[("2CH", ph)][1]) * (o[("4CH", ph)][2] + o[("2CH", ph)][2]) / 2 / NB; vb = 1 - Vb("ES") / Vb("ED")
    rows.append([ef, a4, v4, a2, v2, vb])
D = np.array(rows); ef = D[:, 0]; names = ["A4C area fraction", "A4C single-plane discs", "A2C area fraction", "A2C single-plane discs", "biplane discs"]; lo = ef < 40; k = lo | (ef >= 50); r = lambda v: round(float(v), 3)
print("patients", len(D), "EF range", ef.min(), ef.max(), "n EF>=65:", int((ef >= 65).sum()), " n EF<40:", int(lo.sum()))
for j, n in enumerate(names):
    x = D[:, 1 + j]; hi = ef >= 60; mid = (ef >= 50) & (ef < 60); print(f" {n:26s} Pearson {r(np.corrcoef(x, ef)[0,1])}  Spearman {r(spearmanr(x, ef)[0])}  AUROC EF<40 vs >=50 {r(A(lo[k], -x[k]))}  EF>=60 vs 50-60 {r(A(hi[hi|mid], x[hi|mid]))}")
