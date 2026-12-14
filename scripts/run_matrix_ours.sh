#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for s in "$@"; do while [ "$s" = acdc ] && [ ! -f runs/tgt_acdc_weak/model.pt ]; do sleep 60; done; for t in $(seq 1 20); do .venv/bin/python -m scripts.matrix_ours $s > logs/matrix_ours_$s.log 2>&1 && [ -f reports/phase4/matrix/ours_${s}_auroc.csv ] && break; sleep 90; done; done
