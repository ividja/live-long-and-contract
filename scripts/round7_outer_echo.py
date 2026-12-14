"""Round 7 part A: does the OUTER field carry information? (reports/improve2/PREREG_ROUND7.md). Usage: python -m scripts.round7_outer_echo extract train|val | eval
Same windows as round 6 (trkW_all direct fields; train = 2,500 labelled ED->ES cycles with human ED outline; val = fully automatic windows). Distance rings from the ED cavity: inner 0-7 px (the wall band), r1 7-20, r2 20-45, r3 >45 (inside the fan).
Per ring from the ES field: mean area ratio (Jacobian), mean |D|, mean dx, dy, curl, std|D|; basal-plane (mitral annulus) displacement along the long axis (also as a fraction of the long-axis length) and apex displacement; frozen
label-free cavity heads applied to the OUTER ring footprint (7-20 px ring, 6 angular sectors, warped by the field). eval: ridge on EF with matched controls [ratio] and [ratio + inner-ring features]; paired bootstrap, full val."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.local_noether_eval import qtraj  # noqa: E402
from scripts.multibeat_auto import ROOT, auto_beats, largest_component  # noqa: E402
from scripts.round6_extract import TRK, load_heads  # noqa: E402
from scripts.train_baseline import load  # noqa: E402
from src.datasets import echonet  # noqa: E402
from src.datasets.common import resample_time, zscore  # noqa: E402
from src.metrics.segfeatures import a4c_segments  # noqa: E402
from src.models.unet import RegUNet, SegUNet  # noqa: E402


def ring_stats(D, J, curl, mask):
    if mask.sum() < 20:
        return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mag = np.hypot(D[0], D[1]); return [J[mask].mean(), mag[mask].mean(), D[0][mask].mean(), D[1][mask].mean(), curl[mask].mean(), mag[mask].std()]


def outer_feats(cyc, m, Dn, heads):
    D = Dn[-1]; dd = ndi.distance_transform_edt(~m); fan = cyc.std(0) > 1e-3; dx_y, dx_x = np.gradient(D[0]); dy_y, dy_x = np.gradient(D[1]); J = (1 + dx_x) * (1 + dy_y) - dx_y * dy_x; curl = dy_x - dx_y
    rings = {"inner": (dd > 0) & (dd <= 7), "r1": (dd > 7) & (dd <= 20), "r2": (dd > 20) & (dd <= 45), "r3": dd > 45}; out = {k: np.array(ring_stats(D, J, curl, v & fan), np.float32) for k, v in rings.items()}
    ys, xs = np.nonzero(m); pts = np.stack([xs, ys], 1).astype(np.float64); c = pts.mean(0); u = np.linalg.svd(pts - c, full_matrices=False)[2][0]; u = u if u[1] > 0 else -u  # long axis pointing apex (top) -> base (bottom)
    a = (pts - c) @ u; L = a.max() - a.min(); base = pts[a > a.max() - 0.15 * L]; apex = pts[a < a.min() + 0.15 * L]
    val = lambda P: D[:, P[:, 1].astype(int), P[:, 0].astype(int)].mean(1) @ u; out["axis"] = np.array([val(base), val(base) / max(L, 1.0), val(apex), val(apex) / max(L, 1.0), L, np.hypot(*D[:, fan].mean(1))], np.float32)
    reg = a4c_segments(m, rings["r1"].astype(np.float32))[0]; out["qo"] = np.mean([qtraj(h, cyc, reg, Dn) for h in heads], 0).astype(np.float16); return out


@torch.no_grad()
def extract(which):
    cfgp = Path(f"runs/{TRK}/cfg.txt"); bb, dd = (int(v) for v in cfgp.read_text().split()) if cfgp.exists() else (16, 3); model = RegUNet(base=bb, depth=dd).cuda(); model.load_state_dict(torch.load(f"runs/{TRK}/model.pt")); model.eval(); heads = load_heads("lna_shared_cavity"); R, video = [], []
    def one(cyc, m):
        x = torch.from_numpy(cyc.astype(np.float32)).cuda(); D = direct_fields(model, x); return outer_feats(cyc, m, D.cpu().numpy(), heads)
    if which == "train":
        tr = load({"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}, "TRAIN", 2500)
        for i in range(len(tr["ef"])):
            R.append(one(tr["cycle"][i].astype(np.float32), tr["ed"][i])); video.append(i)
            if i % 250 == 0:
                print(i, flush=True)
    else:
        b_, d_ = (int(v) for v in Path("runs/seg_b1big/seg_cfg.txt").read_text().split()); seg = SegUNet(base=b_, depth=d_).cuda(); seg.load_state_dict(torch.load("runs/seg_b1big/model.pt")); seg.eval(); va = load({"data_seed": 0, "data_root": ROOT}, "VAL", 1300)
        for i in range(len(va["ef"])):
            vid = echonet.read_video(f"{ROOT}/Videos/{va['names'][i]}.avi"); masks, beats = auto_beats(seg, vid)
            for a, e in beats:
                m = largest_component(masks[a])
                if m.sum() < 200:
                    continue
                R.append(one(zscore(resample_time(vid[a:e + 1], 25)).astype(np.float32), m)); video.append(i)
            if i % 200 == 0:
                print(i, len(va["ef"]), flush=True)
    np.savez(f"data/cache/round7_outer_{which}.npz", video=np.array(video), **{k: np.stack([r[k] for r in R]) for k in R[0]}); print("saved", len(R))


def evaluate():
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T6, V6 = dict(np.load("data/cache/round6_train.npz")), dict(np.load("data/cache/round6_val.npz")); TO, VO = dict(np.load("data/cache/round7_outer_train.npz")), dict(np.load("data/cache/round7_outer_val.npz"))
    assert (V6["video"] == VO["video"]).all(); vid = V6["video"]; ef = V6["ef"]; n = len(ef); k = (ef < 40) | (ef >= 50); y = ef < 40; idx = np.arange(n); ok_v = np.array([(vid == i).any() for i in range(n)]); ok = ok_v & k
    per_video = lambda p: np.array([np.median(p[vid == i]) if ok_v[i] else np.nan for i in range(n)]); au = lambda s, sel: roc_auc_score(y[sel & ok], s[sel & ok]); rng = np.random.default_rng(0); ii = np.nonzero(ok)[0]; BI = [rng.choice(ii, len(ii)) for _ in range(1000)]
    ridge = lambda a, b: -make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 14))).fit(a, T6["ef"]).predict(b)
    f = lambda W, W6, names: np.hstack([W[nm].reshape(len(W[nm]), -1).astype(np.float32) for nm in names]); R_tr, R_va = T6["r"][:, None], V6["r"][:, None]
    sets = {"[ratio]": ([], []), "[ratio + inner ring 0-7 px]": (["inner"], []), "[ratio + r1 7-20 px]": (["r1"], []), "[ratio + r2 20-45 px]": (["r2"], []), "[ratio + r3 >45 px]": (["r3"], []), "[ratio + annulus/apex axis motion]": (["axis"], []),
            "[ratio + ALL outer: r1 r2 r3 axis]": (["r1", "r2", "r3", "axis"], []), "[ratio + inner + ALL outer]": (["inner", "r1", "r2", "r3", "axis"], []), "[ratio + frozen heads on the outer ring]": (["qo"], [])}
    def qfeat(W):
        q = W["qo"].astype(np.float32); dq = q[:, :, -1] - q[:, :, 0]; return np.concatenate([dq.mean(1), np.abs(dq).mean(1), dq.std(1)], 1)
    S = {}
    for nm, (names, _) in sets.items():
        if names == ["qo"]:
            Xa, Xb = np.hstack([R_tr, qfeat(TO)]), np.hstack([R_va, qfeat(VO)])
        else:
            Xa, Xb = np.hstack([R_tr] + [TO[x].reshape(len(TO[x]), -1) for x in names]), np.hstack([R_va] + [VO[x].reshape(len(VO[x]), -1) for x in names])
        S[nm] = per_video(ridge(Xa, Xb))
    rows = []; base, inner = S["[ratio]"], S["[ratio + inner ring 0-7 px]"]
    for nm, s in S.items():
        dr = [roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], base[j]) for j in BI if y[j].min() != y[j].max()]; di = [roc_auc_score(y[j], s[j]) - roc_auc_score(y[j], inner[j]) for j in BI if y[j].min() != y[j].max()]
        rows.append(dict(model=nm, dev=round(au(s, idx % 2 == 0), 3), check=round(au(s, idx % 2 == 1), 3), full=round(au(s, idx >= 0), 3), vs_ratio=round(float(np.mean(dr)), 3), vs_ratio_lo=round(float(np.percentile(dr, 2.5)), 3), vs_ratio_hi=round(float(np.percentile(dr, 97.5)), 3),
                         vs_inner=round(float(np.mean(di)), 3), vs_inner_lo=round(float(np.percentile(di, 2.5)), 3), vs_inner_hi=round(float(np.percentile(di, 97.5)), 3)))
    df = pd.DataFrame(rows); df.to_csv("reports/improve2/round7_outer_echo.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); print(df.to_string(index=False))


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2]), "eval": evaluate}[sys.argv[1]]()
