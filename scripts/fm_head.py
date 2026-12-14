"""Head on frozen foundation-model features, same protocol as the other supervised baselines: trained on SOURCE's training split with EF labels (L1 on EF/100), model selection by validation MAE; predicts the TEST split of all five datasets (ACDC: patient mean; adult: mean over clips per video).
Usage (isolated env): scratchpad/ev/bin/python -I scripts/fm_head.py ENC SOURCE     -> reports/phase4/matrix_bl/{ENC}_{SOURCE}_{TARGET}.csv
Head = LayerNorm -> Linear(D, 256) + learned time embedding -> 2-layer transformer encoder (4 heads) -> mean over time -> Linear -> EF / 100 (AdamW 3e-4, weight decay 1e-2, batch 64, cosine, 60 epochs; 150 epochs for the small sets)."""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import os
enc, source = sys.argv[1], sys.argv[2]; SEED = int(os.environ.get('SEED', '0')); TAG = enc if SEED == 0 else f'{enc}-s{SEED}'; torch.manual_seed(SEED); np.random.seed(SEED); DS = ["adult", "ped_a4c", "ped_psax", "camus", "acdc"]
Z = {d: np.load(f"data/cache/fm_{enc}_{d}.npz", allow_pickle=True) for d in DS}; D_ = Z[source]["F_tr"].shape[-1]; T_ = Z[source]["F_tr"].shape[1]


class Head(nn.Module):
    def __init__(self):
        super().__init__(); self.ln = nn.LayerNorm(D_); self.proj = nn.Linear(D_, 256); self.pos = nn.Parameter(torch.zeros(1, T_, 256)); self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 512, 0.1, batch_first=True, norm_first=True), 2); self.out = nn.Linear(256, 1)

    def forward(self, x):
        return self.out(self.tf(self.proj(self.ln(x)) + self.pos).mean(1))


tt = lambda a: torch.from_numpy(a.astype(np.float32)).cuda()
Ftr, ytr = tt(Z[source]["F_tr"]), tt(Z[source]["ef_tr"][Z[source]["vid_tr"]] / 100.0); Fva, yva = tt(Z[source]["F_va"]), Z[source]["ef_va"][Z[source]["vid_va"]]
n = len(Ftr); EP = 60 if n > 3000 else 150; model = Head().cuda(); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-2); nb = max(n // 64, 1); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * nb, eta_min=3e-5); best = (1e9, None)
for ep in range(EP):
    model.train(); perm = torch.randperm(n, device="cuda")
    for b in range(nb):
        ids = perm[b * 64:(b + 1) * 64]; loss = (model(Ftr[ids])[:, 0] - ytr[ids]).abs().mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        mae = float(np.abs(model(Fva)[:, 0].cpu().numpy() * 100 - yva).mean())
    if mae < best[0]:
        best = (mae, {k: v.detach().clone() for k, v in model.state_dict().items()})
model.load_state_dict(best[1]); model.eval(); print(enc, source, "selected val MAE", round(best[0], 2), flush=True)
for tgt in DS:
    z = Z[tgt]; F = tt(z["F_te"])
    with torch.no_grad():
        p = np.concatenate([model(F[i:i + 256])[:, 0].cpu().numpy() * 100 for i in range(0, len(F), 256)])
    vid = z["vid_te"]; ef = z["ef_te"]; pat = z["pat_te"]; d = pd.DataFrame(dict(vid=vid, pred=p)).groupby("vid").pred.mean()
    df = pd.DataFrame(dict(patient=pat if tgt != "adult" else np.arange(len(ef)).astype(str), ef=ef, pred=d.reindex(range(len(ef))).values))
    if tgt == "acdc":
        df = df.groupby("patient").mean().reset_index()
    df["group"] = df["patient"]; df.to_csv(f"reports/phase4/matrix_bl/{TAG}_{source}_{tgt}.csv", index=False)
print("done", enc, source)
