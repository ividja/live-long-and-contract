#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m scripts.cache_fields trk6_s0 echonet VAL 1300 adult_val 0 2000 > logs/cache_adult_val.log 2>&1
.venv/bin/python -m scripts.cache_fields trk6_s0 echonet TRAIN 2500 adult_train 0 2500 > logs/cache_adult_train.log 2>&1
echo DONE > logs/adult_fields.done
