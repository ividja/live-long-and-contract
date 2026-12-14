"""Optical-flow deficit score (training-free): Farneback flow (OpenCV) chained over the ED->ES window warps the given ED outline; score = area of the warped outline at ES / ED area. Variants for the review: outline source (human / BiomedParse), outline and image perturbations, frame subsampling, flow parameters.
Usage: TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_flow [VARIANT ...]   (default: all)  -> reports/rev_flow/{VARIANT}_{TGT}.npz (fac, ef, group); then  -m scripts.rev_flow table -> reports/rev_flow/flow_table.csv"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("reports/rev_flow"); OUT.mkdir(parents=True, exist_ok=True); DS = ["adult", "ped_a4c", "camus", "ped_psax", "acdc"]
P0 = dict(pyr=0.5, levels=3, win=15, iters=3, poly_n=5, poly_s=1.2)
VARIANTS = {"human": {}, "bp": dict(outline="bp"),
            **{f"dilate{k}": dict(pert=("dilate", k)) for k in (1, 2, 3)}, **{f"erode{k}": dict(pert=("erode", k)) for k in (1, 2, 3)}, **{f"shift{k}": dict(pert=("shift", k)) for k in (2, 4)},
            **{f"noise{k}": dict(noise=k) for k in (0.25, 0.5)}, **{f"every{k}": dict(every=k) for k in (2, 3)},
            **{f"win{k}": dict(flow=dict(win=k)) for k in (9, 21, 31)}, **{f"levels{k}": dict(flow=dict(levels=k)) for k in (1, 5)}, **{f"dis_{k}": dict(flow=dict(algo="dis", preset=k)) for k in ("ultrafast", "fast", "medium")}}


def u8w(win):
    lo, hi = np.percentile(win, [1, 99]); return (255 * np.clip((win - lo) / (hi - lo + 1e-6), 0, 1)).astype(np.uint8)


def ratio(args):
    win, m, flow = args
    if m.sum() < 50:
        return np.nan
    p = {**P0, **flow}; w = u8w(win); H, W = m.shape; gy, gx = np.mgrid[0:H, 0:W].astype(np.float32); cur = m.astype(np.float32)
    for t in range(1, len(w)):
        if p.get("algo") == "dis":  # DIS optical flow (OpenCV), preset as given
            fb = cv2.DISOpticalFlow_create({"ultrafast": 0, "fast": 1, "medium": 2}[p["preset"]]).calc(w[t], w[t - 1], None)
        else:
            fb = cv2.calcOpticalFlowFarneback(w[t], w[t - 1], None, p["pyr"], p["levels"], p["win"], p["iters"], p["poly_n"], p["poly_s"], 0)
        cur = cv2.remap(cur, gx + fb[..., 0], gy + fb[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(cur.sum() / m.sum())


def perturb(m, how):
    kind, k = how
    if kind == "dilate":
        return binary_dilation(m, iterations=k)
    if kind == "erode":
        return binary_erosion(m, iterations=k)
    return np.roll(m, k, axis=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        import pandas as pd
        from sklearn.metrics import roc_auc_score as AU
        rows = []
        for f in sorted(OUT.glob("*_*.npz")):
            v, t = f.stem.rsplit("_", 1) if not f.stem.endswith(("ped_a4c", "ped_psax")) else (f.stem[: -len("_ped_a4c")], f.stem[-len("ped_a4c"):]) if f.stem.endswith("ped_a4c") else (f.stem[: -len("_ped_psax")], "ped_psax")
            z = np.load(f, allow_pickle=True); h = np.load(OUT / f"human_{t}.npz", allow_pickle=True)
            ok = ~np.isnan(z["fac"]) & ~np.isnan(h["fac"])  # common windows with the unperturbed human-outline run
            for nm, src in (("auc", z["fac"]), ("auc_human_common", h["fac"])):
                df = pd.DataFrame(dict(s=src[ok], ef=z["ef"][ok].astype(float), g=z["group"][ok]))
                if t == "acdc":
                    df = df.groupby("g").mean()
                k = (df.ef < 40) | (df.ef >= 50); rows.append(dict(variant=v, target=t, metric=nm, value=float(AU(df.ef[k] < 40, df.s[k])), n_missing=float(np.isnan(z["fac"]).mean())))
        d = pd.DataFrame(rows); d.to_csv(OUT / "flow_table.csv", index=False); print(d.pivot_table(index="variant", columns=["metric", "target"], values="value").round(3).to_string()); raise SystemExit
    from scripts.matrix_ours import get
    todo = sys.argv[1:] or list(VARIANTS)
    for t in DS:
        cy, em, ef, grp = get(t, "test"); bpm = np.load(f"reports/outline_backends/masks_bp_{t}.npz")["masks"] if "bp" in todo else None
        for v in todo:
            if (OUT / f"{v}_{t}.npz").exists():
                continue
            c = VARIANTS[v]; rng = np.random.default_rng(0); jobs = []
            for i in range(len(cy)):
                win = np.asarray(cy[i], np.float32); m = em[i].astype(bool)
                if m.sum() < 50:
                    jobs.append((win, np.zeros_like(m), {})); continue
                if c.get("outline") == "bp":
                    m = bpm[i].astype(bool)
                if "pert" in c:
                    m = perturb(m, c["pert"])
                if "noise" in c:
                    win = win + c["noise"] * win.std() * rng.standard_normal(win.shape).astype(np.float32)
                if "every" in c:
                    win = win[:: c["every"]] if (len(win) - 1) % c["every"] == 0 else np.concatenate([win[:: c["every"]], win[-1:]])  # keep the ES frame
                jobs.append((win, m, c.get("flow", {})))
            with Pool(16) as pool:
                fac = np.array(pool.map(ratio, jobs, chunksize=8))
            np.savez(OUT / f"{v}_{t}.npz", fac=fac, ef=ef, group=np.asarray(grp).astype(str)); print(v, t, "done", flush=True)
