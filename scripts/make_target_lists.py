"""File lists with EF for the supervised fine-tuning baselines (TEST lists are only written here, not evaluated). Usage: python scripts/make_target_lists.py
Pediatric A4C / PSAX: train folds 0-6, val fold 7, test folds 8-9 (patients never shared). Output data/cache/targets_{ped_a4c,ped_psax}.npz"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import echonet_pediatric as ped  # noqa: E402
from src.datasets.ped_cache import ROOT  # noqa: E402

for view, tag in (("A4C", "ped_a4c"), ("PSAX", "ped_psax")):
    fl, _ = ped.load_index(ROOT, view); out = {"root": f"{ROOT}/{view}"}
    for nm, folds in (("tr", range(0, 7)), ("va", [7]), ("te", [8, 9])):
        d = fl[fl.Split.isin(list(folds))]; out[f"names_{nm}"] = d.FileName.values; out[f"ef_{nm}"] = d.EF.values.astype(float); out[f"patient_{nm}"] = d.patient.values
    np.savez(f"data/cache/targets_{tag}.npz", **out); print(tag, {k: len(v) for k, v in out.items() if k != "root"})
