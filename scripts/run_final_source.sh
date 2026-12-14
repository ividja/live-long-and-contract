#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for d in camus ped_a4c psax adult; do for t in $(seq 1 20); do .venv/bin/python -m scripts.final_ours_source $d > logs/final_source_$d.log 2>&1 && break; sleep 90; done; done
