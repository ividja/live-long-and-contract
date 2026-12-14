"""Heart rate vs the HMC-QU marked cycle (Reference Frame -> End of Cycle, A4C.xlsx): reference HR = 60 fps / (end - ref).
Usage: TPN_ALLOW_TEST=1 PYTHONPATH=. .venv/bin/python -m scripts.hr_hmcqu"""
import re, zipfile, glob, os, cv2
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
from scripts.hr_estimate import load, read, estimate

R = "data/hmcqu_raw/extracted/HMC-QU Dataset-Kaggle v1.0"
z = zipfile.ZipFile(f"{R}/A4C.xlsx"); ss = [re.sub("<.*?>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode(), re.S)]
rows = []
for r in re.findall(r"<row .*?</row>", z.read("xl/worksheets/sheet1.xml").decode(), re.S)[2:]:
    d = {}
    for m in re.finditer(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', r, re.S):
        v = re.search(r"<v>(.*?)</v>", m.group(3) or "")
        if v: d[m.group(1)] = ss[int(v.group(1))] if 't="s"' in m.group(2) else v.group(1)
    if "A" in d and "H" in d and "I" in d: rows.append((d["A"].replace(" ", ""), float(d["H"]), float(d["I"])))
net = load("adult_b48e40_c50") if os.path.isdir("runs/segED_adult_b48e40_c50") else None
if net is None: raise SystemExit("segmenter tag")
files = {os.path.basename(p).replace(" ", "")[:-4]: p for p in glob.glob(f"{R}/HMC-QU/A4C/*.avi")}
out = []
for name, a, b in rows:
    p = files.get(name)
    if p is None or b <= a: continue
    v, fps = read(p); v = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in v]); e = estimate(v, fps, net, (40, 160)); out.append(dict(name=name, fps=fps, frames=len(v), ref=60 * fps / (b - a), **{k: e[k] for k in ["seg_ac", "seg_pk", "ss"]}))
df = pd.DataFrame(out); df.to_csv("reports/hr/hr_hmcqu.csv", index=False); print(len(df), df.ref.describe().round(1).to_dict())
for k in ["seg_ac", "seg_pk", "ss"]:
    m = df[["ref", k]].dropna(); e = m[k] - m.ref
    print(k, "n", len(m), "MAE %.1f" % e.abs().mean(), "bias %.1f" % e.mean(), "within10 %.2f" % (e.abs() < 10).mean(), "within15%% %.2f" % ((e.abs() / m.ref) < .15).mean(), "r %.2f" % pearsonr(m.ref, m[k])[0], "rho %.2f" % spearmanr(m.ref, m[k])[0])
