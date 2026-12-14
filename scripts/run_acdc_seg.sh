#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for f in "$@"; do for t in $(seq 1 20); do .venv/bin/python -m scripts.acdc_seg_train $f 3000 > logs/acdc_seg_f$f.log 2>&1 && [ -f runs/acdcseg_f$f/model.pt ] && break; sleep 90; done; done
