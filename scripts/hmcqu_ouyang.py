"""The supervised EchoNet-Dynamic model (Ouyang et al. 2020, R(2+1)D-18 EF regressor, released weights) on HMC-QU A4C. Standalone (isolated venv: torch, torchvision, numpy, sklearn). Usage:
  python -I scripts/hmcqu_ouyang.py zeroshot WEIGHTS OUT_CSV      the released EF model as is (trained on EchoNet-Dynamic only): predicted EF per recording; the MI score is minus the predicted EF.
  python -I scripts/hmcqu_ouyang.py fewshot WEIGHTS OUT_CSV     the same fine-tuning with only m labelled recordings (data/cache/hmcqu_fewshot_subsets.npz: budgets 5..80, 3 repeats, same folds): steps = max(60, 15 m / 8); long CSV of out-of-fold probabilities.
  python -I scripts/hmcqu_ouyang.py cv WEIGHTS OUT_CSV             the same network FINE-TUNED on HMC-QU, 5-fold cross-validation by recording (data/cache/hmcqu_raw112.npz folds): fc -> 6 outputs (the 6 wall-segment MI labels, BCE), out-of-fold probabilities.
Input: the marked cardiac cycle resampled to 32 frames, 112 x 112, normalised with the adult EchoNet pixel mean/std (32.42 / 50.03), replicated to 3 channels. Fine-tuning: AdamW lr 1e-4, batch 8, 15 epochs, cosine, shift and brightness augmentation, model after the last epoch (no selection on the held-out fold).
Weights were audited with pickletools before loading (only torch/numpy/collections/codecs globals)."""
import sys

import numpy as np
import pandas as pd
import torch
import torchvision

import os
mode, weights, out_csv = sys.argv[1:4]; SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED); np.random.seed(SEED); L = 32; MEAN, STD = 32.42, 50.03
import os  # noqa: E402
d = np.load(os.environ.get("HMCQU_RAW", "data/cache/hmcqu_raw112.npz"), allow_pickle=True); frames = [np.asarray(f, np.float32) for f in d["frames"]]; labels = d["labels"].astype(np.float32); names = [str(n) for n in d["names"]]; fold = d["fold"]; n = len(frames)
clip = lambda v: v[np.round(np.linspace(0, len(v) - 1, L)).astype(int)]; vids = [clip(f) for f in frames]; prep = lambda arr: torch.from_numpy((np.stack(arr) - MEAN) / STD).float().cuda()[:, None].repeat(1, 3, 1, 1, 1)


def make(n_out):
    m = torchvision.models.video.r2plus1d_18(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 1)
    ck = torch.load(weights, map_location="cpu", weights_only=False); m.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()})
    if n_out != 1:
        m.fc = torch.nn.Linear(m.fc.in_features, n_out)
    return m.cuda()


@torch.no_grad()
def predict(m, v):
    m.eval(); o = []
    for i in range(0, len(v), 16):
        with torch.autocast("cuda", dtype=torch.float16):
            o.append(m(prep(v[i:i + 16])).float().cpu().numpy())
    return np.concatenate(o)


def finetune(tr, steps):
    m = make(6); opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5); scaler = torch.amp.GradScaler(); m.train(); perm = np.concatenate([np.random.permutation(tr) for _ in range(steps * 8 // len(tr) + 2)])
    for st in range(steps):
        ids = perm[st * 8:(st + 1) * 8]; arr = [np.roll(vids[i], tuple(np.random.randint(-6, 7, 2)), (1, 2)) * np.random.uniform(0.9, 1.1) for i in ids]; y = torch.from_numpy(labels[ids]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(prep(arr)).float(), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    return m


if mode == "zeroshot":
    p = predict(make(1), vids)[:, 0]; pd.DataFrame(dict(name=names, ef_pred=p)).to_csv(out_csv, index=False); print("EF pred mean %.1f sd %.1f" % (p.mean(), p.std()))
elif mode == "fewshot":
    Z = np.load(os.environ.get("HMCQU_SUBSETS", "data/cache/hmcqu_fewshot_subsets.npz")); S, B = Z["subsets"], Z["budgets"]; rows = []
    for bi, m_ in enumerate(B):
        for r in range(S.shape[1]):
            torch.manual_seed(r); np.random.seed(r)
            for k in range(5):
                tr = S[bi, r, k, :m_]; te = np.nonzero(fold == k)[0]; net = finetune(tr, max(60, int(round(15 * m_ / 8)))); p = 1 / (1 + np.exp(-predict(net, [vids[i] for i in te])))
                for j, i in enumerate(te):
                    rows.append([int(m_), r, k, i] + list(p[j]))
            print("budget", m_, "repeat", r, "done", flush=True)
    pd.DataFrame(rows, columns=["m", "rep", "fold", "idx"] + [f"seg{j}" for j in range(6)]).to_csv(out_csv, index=False)
else:
    oof = np.zeros((n, 6), np.float32)
    for k in range(5):
        tr = np.nonzero(fold != k)[0]; te = np.nonzero(fold == k)[0]; m = make(6); opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4); EP = 15; steps = EP * (len(tr) // 8); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5); scaler = torch.amp.GradScaler()
        for ep in range(EP):
            m.train(); perm = np.random.permutation(tr)
            for b in range(len(tr) // 8):
                ids = perm[b * 8:(b + 1) * 8]; arr = [np.roll(vids[i], tuple(np.random.randint(-6, 7, 2)), (1, 2)) * np.random.uniform(0.9, 1.1) for i in ids]; y = torch.from_numpy(labels[ids]).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(m(prep(arr)).float(), y)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        oof[te] = 1 / (1 + np.exp(-predict(m, [vids[i] for i in te]))); print("fold", k, "done", flush=True)
    pd.DataFrame(oof, columns=[f"seg{j}" for j in range(6)]).assign(name=names).to_csv(out_csv, index=False)
