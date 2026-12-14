#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in $(seq 1 20); do .venv/bin/python -m scripts.acdc_features_outer train > logs/acdc_features_outer_train.log 2>&1 && break; sleep 90; done
