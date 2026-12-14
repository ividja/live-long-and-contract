#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in prep run; do for t in $(seq 1 20); do .venv/bin/python -m scripts.idea5_pooled $m > logs/idea5_$m.log 2>&1 && break; sleep 90; done; done
