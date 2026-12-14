#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for s in acdc_features acdc_features_outer; do for t in $(seq 1 20); do .venv/bin/python -m scripts.$s test > logs/${s}_test.log 2>&1 && break; sleep 90; done; done
.venv/bin/python -m scripts.acdc_classify_test > logs/acdc_classify_test.log 2>&1
