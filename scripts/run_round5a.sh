#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in $(seq 1 20); do .venv/bin/python -m scripts.round5_auto trkW_all seg_b1big > logs/round5a.log 2>&1 && break; sleep 90; done
