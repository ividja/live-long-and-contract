#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for s in "$@"; do for t in $(seq 1 20); do .venv/bin/python -m scripts.matrix_labelfree cross $s > logs/matrix_lf_cross_$s.log 2>&1 && grep -q "cross-view" logs/matrix_lf_cross_$s.log && break; sleep 90; done; done
