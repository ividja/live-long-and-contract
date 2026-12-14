#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python scripts/train_tracker.py configs/psaxR_B_s0.yaml > logs/runs_psaxR_B_s0.log 2>&1
.venv/bin/python -m scripts.p2_features trk6_s0 ped_a4c TRAIN 2100 pedA4CR_train 1 > logs/feats_pedA4CR_train.log 2>&1
.venv/bin/python -m scripts.p2_features trk6_s0 ped_a4c VAL 340 pedA4CR_val 1 > logs/feats_pedA4CR_val.log 2>&1
.venv/bin/python -I - <<PY
import numpy as np
a=np.load("data/cache/feats_pedA4CR_train.npz",allow_pickle=True); b=np.load("data/cache/feats_pedA4CR_val.npz",allow_pickle=True)
np.savez("data/cache/feats_pedA4CR_dev.npz",**{k:np.concatenate([a[k],b[k]]) for k in a.files})
PY
.venv/bin/python -m scripts.p2_circuits adultRT reports/phase2/adultRT_results.csv > logs/p2_adultRT.log 2>&1
.venv/bin/python -m scripts.p2_features psaxR_B_s0 ped_psax TRAIN 3100 psaxR_train 1 > logs/feats_psaxR_train.log 2>&1
.venv/bin/python -m scripts.p2_features psaxR_B_s0 ped_psax VAL 500 psaxR_val 1 > logs/feats_psaxR_val.log 2>&1
.venv/bin/python -m scripts.p2_circuits psaxR reports/phase2/psaxR_results.csv > logs/p2_psaxR.log 2>&1
echo DONE > logs/ped_refined.done
