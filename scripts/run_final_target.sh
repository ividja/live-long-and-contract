#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for d in "$@"; do for t in $(seq 1 20); do .venv/bin/python -m scripts.final_ours_target $d > logs/final_target_$d.log 2>&1 && grep -q "ratio_EFonly_tracker" logs/final_target_$d.log && break; sleep 90; done; done
