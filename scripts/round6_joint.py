"""Round 6 idea 4: JOINT end-to-end training of tracker + Noether heads + shared circuit with EF-only supervision (reports/improve2/PREREG_ROUND6.md). Usage: python -m scripts.round6_joint joint|control
Both start from the EF-only tracker trkW_all and are fine-tuned for the same steps with the same tracker loss (NCC + smoothness + ED->t->ED cycle + frozen wall-head conservation loss + ES area-ratio EF loss).
joint  : in addition, a reader (shared head on the 6 cavity-wedge footprints x frames -> one circuit shared by all segments, EF = 1 - r^1.5 + g(appearance)) predicts EF for 4 full videos per step; its L1 loss backpropagates into the tracker AND the reader.
control: the same 4 videos with the plain ratio EF = 1 - r^1.5 (no heads, no circuit), same loss weight -> isolates the contribution of our parts.
Eval (val, labelled windows, human ED outline): AUROC (EF<40 vs >=50) of each model's tracked ratio and of the joint reader; paired bootstrap. Output reports/improve2/round6_joint.csv"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.improve_s2_auto import direct_fields  # noqa: E402
from scripts.round5_reader import Reader  # noqa: E402
from scripts.train_baseline import band_masks, load  # noqa: E402
from src.losses.registration import incompressibility, ncc, smoothness  # noqa: E402
from src.metrics.segfeatures import a4c_segments  # noqa: E402
from src.models.local_noether import LocalHeads, sector_footprints  # noqa: E402
from src.models.unet import RegUNet  # noqa: E402
from src.models.warp import compose, warp  # noqa: E402


def main(mode):
    torch.manual_seed(0); np.random.seed(0); cfg = {"data_seed": 0, "data_root": "data/EchoNet/raw/EchoNet-Dynamic"}; tr, va = load(cfg, "TRAIN", 7000), load(cfg, "VAL", 1300); n, T = tr["cycle"].shape[:2]
    model = RegUNet(base=16, depth=3).cuda(); model.load_state_dict(torch.load("runs/trkW_all/model.pt")); model.train()
    wall = LocalHeads("shared", 6, 4).cuda(); wall.load_state_dict(torch.load("runs/lna_shared_wall_s0/model.pt")); wall.eval(); [p.requires_grad_(False) for p in wall.parameters()]
    ring = torch.from_numpy(band_masks(tr["ed"], 7)); SEGW = torch.from_numpy(np.stack([a4c_segments(tr["ed"][i], ring[i].numpy())[0] for i in range(n)]).astype(np.float16)); C = torch.from_numpy(tr["cycle"]); ED = torch.from_numpy(tr["ed"]); EF = torch.from_numpy(tr["ef"]).float()
    reader = None
    if mode == "joint":
        reader = Reader(use_ratio=True, res=True).cuda(); reader.heads.load_state_dict(torch.load("runs/lna_shared_cavity_s0/model.pt"))
    params = [{"params": model.parameters(), "lr": 1e-4}] + ([{"params": reader.parameters(), "lr": 3e-4}] if reader is not None else []); opt = torch.optim.Adam(params); steps, LAM = 1500, 3.0
    for step in range(1, steps + 1):
        B = 32; v = torch.randint(0, n, (B,)); last = torch.rand(B) < 0.5; t = torch.where(last, torch.full((B,), T - 1), torch.randint(1, T, (B,))); mov = C[v, 0].float()[:, None].cuda(); fix = C[v, t].float()[:, None].cuda()
        d = model(torch.cat([fix, mov], 1)); loss = ncc(warp(mov, d), fix) + smoothness(d)
        d_b = model(torch.cat([mov, fix], 1)); loss = loss + ncc(warp(fix, d_b), mov) + 0.1 * (compose(d_b, d) ** 2).mean()
        sg = SEGW[v].float().cuda(); fp0 = sg[:, :, None]; fpt = torch.stack([warp(sg[:, s_:s_ + 1], d)[:, 0] for s_ in range(6)], 1)[:, :, None]; qq = wall(torch.cat([mov[:, None] * fp0, fix[:, None] * fpt], 2)); loss = loss + 1.0 * ((qq[:, :, 1] - qq[:, :, 0]) ** 2).mean()
        sel = last.nonzero().flatten()
        if len(sel):
            e = ED[v[sel]].float()[:, None].cuda(); r = warp(e, d[sel.cuda()]).sum((1, 2, 3)) / e.sum((1, 2, 3)).clamp_min(1); loss = loss + 5.0 * (r - (1 - EF[v[sel]].cuda() / 100) ** (2 / 3)).abs().mean()
        # whole-video EF loss on 4 videos (joint: with our reader; control: ratio only)
        vr = torch.randint(0, n, (4,)); L = 0.0
        for b in vr.tolist():
            x = C[b].float().cuda(); m = tr["ed"][b]; f0 = x[:1].expand(T - 1, -1, -1)[:, None]; D = torch.cat([torch.zeros(1, 2, 112, 112, device="cuda"), model(torch.cat([x[1:, None], f0], 1))]); e = ED[b].float()[None, None].cuda()
            r = warp(e, D[-1:]).sum() / e.sum().clamp_min(1)
            if reader is not None:
                seg = torch.from_numpy(a4c_segments(m, m.astype(np.float32))[0]).cuda(); pred = reader((x[None] * sector_footprints(seg, D))[None], r[None])[0]
            else:
                pred = 1 - r.clamp_min(1e-3) ** 1.5
            L = L + (pred - EF[b].cuda() / 100).abs()
        loss = loss + LAM * L / 4; opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(mode, step, "loss %.3f" % loss.item(), flush=True)
    model.eval(); reader and reader.eval(); nv = len(va["ef"]); ratio, pred = np.zeros(nv), np.zeros(nv)
    with torch.no_grad():
        for i in range(nv):
            x = torch.from_numpy(va["cycle"][i].astype(np.float32)).cuda(); D = direct_fields(model, x); m = va["ed"][i]; e = torch.from_numpy(m.astype(np.float32))[None, None].cuda(); r = warp(e, D[-1:]).sum() / e.sum(); ratio[i] = float(r)
            if reader is not None:
                seg = torch.from_numpy(a4c_segments(m, m.astype(np.float32))[0]).cuda(); pred[i] = float(reader((x[None] * sector_footprints(seg, D))[None], r[None])[0])
    ef = va["ef"]; k = (ef < 40) | (ef >= 50); y = ef < 40; idx = np.arange(nv); S = {f"{mode} tracker ratio": ratio}
    if reader is not None:
        S["joint reader (heads + circuit + ratio)"] = -pred
    rng = np.random.default_rng(0); ii = np.nonzero(k)[0]; bi = [rng.choice(ii, len(ii)) for _ in range(1000)]; rows = []
    for nm, s in S.items():
        au = lambda sel: roc_auc_score(y[sel & k], s[sel & k]); rows.append(dict(model=mode, score=nm, dev=round(au(idx % 2 == 0), 3), check=round(au(idx % 2 == 1), 3), full=round(au(idx >= 0), 3)))
    np.savez(f"data/cache/round6_joint_{mode}.npz", ratio=ratio, pred=pred, ef=ef); df = pd.DataFrame(rows); df.to_csv("reports/improve2/round6_joint.csv", mode="a", header=not os.path.exists("reports/improve2/round6_joint.csv"), index=False); print(df.to_string(index=False))
    torch.save(model.state_dict(), f"runs/round6_joint_{mode}_trk.pt")


if __name__ == "__main__":
    main(sys.argv[1])
