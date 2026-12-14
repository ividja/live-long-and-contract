#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in $(seq 1 30); do .venv/bin/python -m scripts.camus_datasize cache > logs/camus/datasize_cache.log 2>&1 && break; sleep 90; done
for t in $(seq 1 30); do .venv/bin/python -m scripts.camus_datasize run 360 0 360 1 360 2 100 0 1000 0 2500 0 > logs/camus/datasize.log 2>&1 && break; sleep 90; done
