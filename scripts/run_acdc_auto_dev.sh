#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ACDC_TAG=_auto
for s in acdc_features acdc_features_outer; do for t in $(seq 1 20); do .venv/bin/python -m scripts.$s train > logs/${s}_auto_train.log 2>&1 && break; sleep 90; done; done
.venv/bin/python -m scripts.acdc_classify > logs/acdc_classify_auto.log 2>&1
.venv/bin/python -m scripts.acdc_classify_outer > logs/acdc_classify_outer_auto.log 2>&1
