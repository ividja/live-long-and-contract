"""Frozen ultrasound foundation-model features for the baseline matrix. Usage (isolated env): scratchpad/ev/bin/python -I scripts/fm_features.py ENC DATASET      ENC: echoclip | echofm ; DATASET: adult | ped_a4c | ped_psax | camus | acdc
echoclip = EchoCLIP image encoder (Christensen et al. 2024, MIT; open_clip hf-hub:mkaichristensen/echo-clip), per-frame embeddings (32 x 512), frames upsampled to 224, CLIP normalisation.
echofm   = EchoFM ViT-L video MAE (Kim et al., IEEE TMI 2025, CC BY-NC-ND 4.0), 32-frame clips at 224 x 224 in [0, 1]: 8 phase embeddings + the mean token (9 x 1024).
Clips as scripts/baseline_train.py (pediatric / CAMUS / ACDC: the 32-frame clip; adult: period-2 clips, train 2 random clips per video, val 1 centre clip for 600 videos, test multi-clip stride 16). Output data/cache/fm_{ENC}_{DATASET}.npz with F_{split}, vid_{split}, ef_{split}, pat_{split} for split in tr / va / te."""
import sys

sys.path.insert(0, "scripts"); sys.path.insert(0, "external/echofm_repo")
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

enc, ds_name = sys.argv[1], sys.argv[2]; L = 32; NEED = 63; ADULT = "data/EchoNet/raw/EchoNet-Dynamic"; rng = np.random.default_rng(0); fl = pd.read_csv(f"{ADULT}/FileList.csv")


def read(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release(); return np.stack(fr)


def whole(v):
    return v[np.round(np.linspace(0, len(v) - 1, L)).astype(int)]


def mirror(c):
    return whole(np.concatenate([c, c[-2::-1]]))


def ped_set(view, nm):
    T = np.load(f"data/cache/targets_ped_{view}.npz", allow_pickle=True); root = str(T["root"]); return [whole(read(f"{root}/Videos/{n}")) for n in (T[f"names_{nm}"] if str(T[f"names_{nm}"][0]).endswith(".avi") else [f"{n}.avi" for n in T[f"names_{nm}"]])], T[f"ef_{nm}"].astype(float), np.array([str(p) for p in T[f"patient_{nm}"]])


def camus_set(nm):
    if nm == "te":
        B = np.load("data/cache/camus_native_test_4ch.npz", allow_pickle=True); return [mirror(B[f"s{i}"]) for i in range(int(B["n"]))], B["ef"].astype(float), np.arange(int(B["n"])).astype(str)
    A = np.load("data/cache/camus_native_4ch.npz", allow_pickle=True); sl = slice(0, 400) if nm == "tr" else slice(400, 450); ids = list(range(450))[sl]; return [mirror(A[f"s{i}"]) for i in ids], A["ef"].astype(float)[sl], np.array(ids).astype(str)


def acdc_set(nm):
    z = np.load("data/cache/acdc_test_sax.npz" if nm == "te" else "data/cache/acdc_train_sax.npz", allow_pickle=True); pats = np.array([str(p) for p in z["patient"]]); grp = {p: g for p, g in zip(pats, z["group"])}
    if nm == "te":
        sel = np.ones(len(pats), bool)
    else:
        val = set()
        for g in ("NOR", "MINF", "DCM", "HCM", "RV"):
            val |= set(sorted({p for p in pats if grp[p] == g})[::5])
        sel = np.array([(p in val) == (nm == "va") for p in pats])
    return [mirror(c) for c in z["cycle"][sel].astype(np.float32)], z["ef"][sel].astype(float), pats[sel]


class AdultClips(torch.utils.data.Dataset):
    def __init__(self, names, mode):
        self.n, self.mode = names, mode

    def __len__(self):
        return len(self.n)

    def __getitem__(self, i):
        v = read(f"{ADULT}/Videos/{self.n[i]}.avi")
        if len(v) < NEED:
            v = np.concatenate([v, np.repeat(v[-1:], NEED - len(v), 0)])
        r = np.random.default_rng(i)
        if self.mode == "tr":
            starts = [int(r.integers(0, len(v) - NEED + 1)) for _ in range(2)]
        elif self.mode == "va":
            starts = [(len(v) - NEED) // 2]
        else:
            starts = list(range(0, len(v) - NEED + 1, 16)) or [0]
        return i, np.stack([v[s:s + NEED:2][:L] for s in starts])


if enc == "echoclip":
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("hf-hub:mkaichristensen/echo-clip"); model = model.cuda().eval(); MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).cuda(); STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).cuda()
else:
    from EchoFM import models_mae
    from huggingface_hub import hf_hub_download
    ck = torch.load(hf_hub_download(repo_id="sekeun/EchoFM", filename="echofm_vitl.pth"), map_location="cpu"); model = models_mae.mae_vit_large_patch16(**{k: ck["model_args"][k] for k in ["num_frames", "t_patch_size", "pred_t_dim", "sep_pos_embed", "cls_embed", "norm_pix_loss"]}); model.load_state_dict(ck["model"], strict=False); model = model.cuda().eval()


@torch.no_grad()
def embed(clips):  # (B,32,H,W) uint8/float -> features
    x = torch.from_numpy(np.asarray(clips, np.float32)).cuda() / 255.0; B = x.shape[0]
    if enc == "echoclip":
        f = Fn.interpolate(x.reshape(B * L, 1, *x.shape[-2:]), size=224, mode="bicubic", align_corners=False).clamp(0, 1).repeat(1, 3, 1, 1); f = (f - MEAN) / STD
        with torch.autocast("cuda", dtype=torch.float16):
            e = model.encode_image(f)
        return e.float().reshape(B, L, -1).cpu().numpy().astype(np.float16)
    v = Fn.interpolate(x.reshape(B * L, 1, *x.shape[-2:]), size=224, mode="bicubic", align_corners=False).clamp(0, 1).reshape(B, L, 224, 224)[:, None].repeat(1, 3, 1, 1, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        latent, _, _ = model.forward_encoder(v, mask_ratio=0.0); cls = torch.stack(model.forward_prj(latent), dim=1)
    return torch.cat([cls.float(), latent.float().mean(1, keepdim=True)], 1).cpu().numpy().astype(np.float16)


out = {}
for split in ("tr", "va", "te"):
    F, V = [], []
    if ds_name == "adult":
        sp = {"tr": "TRAIN", "va": "VAL", "te": "TEST"}[split]; d = fl[fl.Split == sp]; d = d.iloc[:600] if split == "va" else d; ef = d.EF.values.astype(float); pat = np.array(d.FileName); dl = torch.utils.data.DataLoader(AdultClips(list(d.FileName), split), batch_size=None, num_workers=6, shuffle=False)
        for k, (i, cl) in enumerate(dl):
            for j in range(0, len(cl), 4):
                F.append(embed(cl[j:j + 4])); V += [i] * len(cl[j:j + 4])
            if k % 500 == 0:
                print(enc, ds_name, split, k, len(d), flush=True)
    else:
        sets = {"ped_a4c": lambda nm: ped_set("a4c", nm), "ped_psax": lambda nm: ped_set("psax", nm), "camus": camus_set, "acdc": acdc_set}; vids, ef, pat = sets[ds_name](split)
        for j in range(0, len(vids), 4):
            F.append(embed(np.stack(vids[j:j + 4]))); V += list(range(j, min(j + 4, len(vids))))
    out[f"F_{split}"] = np.concatenate(F); out[f"vid_{split}"] = np.array(V); out[f"ef_{split}"] = ef; out[f"pat_{split}"] = pat; print(enc, ds_name, split, out[f"F_{split}"].shape, flush=True)
np.savez(f"data/cache/fm_{enc}_{ds_name}.npz", **out); print("done")
