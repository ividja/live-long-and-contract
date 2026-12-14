#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in control joint; do for t in $(seq 1 20); do .venv/bin/python -m scripts.round6_joint $m > logs/round6_joint_$m.log 2>&1 && break; sleep 90; done; done
