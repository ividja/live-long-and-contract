#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m scripts.p2_features trk6_s0 echonet VAL 1300 adultR_val 1 > logs/feats_adultR_val.log 2>&1
.venv/bin/python -m scripts.p2_features trk6_s0 echonet TRAIN 2500 adultR_train 1 > logs/feats_adultR_train.log 2>&1
.venv/bin/python -m scripts.p2_circuits adultR reports/phase2/adultR_results.csv > logs/p2_adultR.log 2>&1
echo DONE > logs/abn_refined.done
