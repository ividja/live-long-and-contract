#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for w in train val; do for t in $(seq 1 20); do .venv/bin/python -m scripts.round7_outer_echo extract $w > logs/round7_outer_$w.log 2>&1 && break; sleep 90; done; done
.venv/bin/python -m scripts.round7_outer_echo eval > logs/round7_outer_eval.log 2>&1
