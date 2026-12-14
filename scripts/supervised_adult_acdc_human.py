"""Released EchoNet-Dynamic checkpoint (adult-trained) zero-shot on the ACDC TEST human-mask mid-slice cine (isolated venv). Usage: python -I scripts/supervised_adult_acdc_human.py WEIGHTS"""
import sys
import numpy as np, pandas as pd, torch, torchvision
w = sys.argv[1]; ck = torch.load(w, map_location="cpu", weights_only=False)  # audited legacy checkpoint
m = torchvision.models.video.r2plus1d_18(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 1); m.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}); m.cuda().eval()
z = np.load("data/cache/acdc_test_sax.npz", allow_pickle=True); P = []
with torch.no_grad():
    for c in z["cycle"].astype(np.float32):
        v = np.concatenate([c, c[-2::-1]]); v = v[np.round(np.linspace(0, len(v) - 1, 32)).astype(int)]; x = torch.from_numpy(v).float().cuda()[None, None].repeat(1, 3, 1, 1, 1)
        P.append(float(m(x).float().cpu().numpy()[0, 0]))
d = pd.DataFrame(dict(patient=[str(p) for p in z["patient"]], ef=z["ef"].astype(float), pred=P)).groupby("patient").mean().reset_index(); d["group"] = d["patient"]; d.to_csv("reports/phase4/matrix/sup_adult_acdc.csv", index=False); print("saved", len(d))
