"""Test 1: Penrose circuits trained on ALL training hearts (no EF filter). Usage: python -m scripts.train_circuits_all
Same recipe as scripts/tpn_circuit_eval.py (shared circuit, 3 seeds, patient-level inner split) but over every training video of adultW_train;
saves runs/circ_adultW_all_shared_s{0,1,2} (model + scoring params). Orientation of the learned-quantity score still uses the tracker's own shrinkage."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p2_circuits import DEV, STEPS, Std, load_feats, patient_split, train  # noqa: E402
from scripts.tpn_circuit_eval import save_circuit  # noqa: E402
from src.models.segcircuit import make_model  # noqa: E402

SFX = os.environ.get("TPN_SUFFIX", ""); tr = load_feats("adultW_train" + SFX); allidx = np.arange(len(tr["ef"])); print("training hearts used:", len(allidx), "of which EF<50:", int((tr["ef"] < 50).sum()))
for seed in range(3):
    fit_i, inner_i = patient_split(tr["key"], allidx, 0.2, np.random.default_rng(seed + 100)); std = Std(tr["feats"][fit_i]); T = lambda f: torch.from_numpy(std(f)).float().to(DEV)
    xtr, xin = T(tr["feats"][fit_i]), T(tr["feats"][inner_i]); torch.manual_seed(seed)
    model = make_model("shared", 6, f=tr["feats"].shape[-1]).to(DEV); train(model, xtr, xin, STEPS)
    save_circuit(model, std, xtr, tr["cav"][fit_i][:, -1], seed, name="circ_adultW_all_shared" + SFX); print("seed", seed, "saved", flush=True)
