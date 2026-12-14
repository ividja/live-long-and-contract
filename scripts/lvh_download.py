"""Download a working subset of EchoNet-LVH (PLAX) from the AIMI blob zip by HTTP range (no full 69 GB download). The SAS URL is read from a private file outside the repo (path in env LVH_URL_FILE). Subset: all VAL + TEST videos with IVSd, LVPWd, LVIDd and LVIDs measured, plus 600 random TRAIN videos. Output data/echonet_lvh_raw/videos/*.avi and subset.csv."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from remotezip import RemoteZip

url = open(os.environ["LVH_URL_FILE"]).read().replace("/echonetlvh?", "/echonetlvh/EchoNet-LVH.zip?"); out = Path("data/echonet_lvh_raw"); (out / "videos").mkdir(parents=True, exist_ok=True)
d = pd.read_csv(out / "MeasurementsList.csv"); p = d.pivot_table(index="HashedFileName", columns="Calc", values="CalcValue", aggfunc="first"); p["split"] = d.groupby("HashedFileName").split.first(); full = p.dropna(subset=["IVSd", "LVPWd", "LVIDd", "LVIDs"]); rng = np.random.default_rng(0)
if os.environ.get("LVH_SUBSET"):
    sel = list(pd.read_csv(os.environ["LVH_SUBSET"], index_col=0).index)
else:
    sel = list(full[full.split.isin(["val", "test"])].index) + list(rng.permutation(full[full.split == "train"].index)[:600]); full.loc[sel].to_csv(out / "subset.csv")
print("videos", len(sel), flush=True)
with RemoteZip(url, support_suffix_range=False) as z:
    path = {Path(i.filename).stem: i.filename for i in z.infolist() if i.filename.endswith(".avi")}
    shard, nsh = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    for k, n in enumerate(sel):
        if k % nsh != shard:
            continue
        dst = out / "videos" / f"{n}.avi"
        if dst.exists():
            continue
        with z.open(path[n]) as f, open(str(dst) + ".part", "wb") as g:
            g.write(f.read())
        os.replace(str(dst) + ".part", dst)
        if k % 100 == 0:
            print(k, flush=True)
print("done", flush=True)
