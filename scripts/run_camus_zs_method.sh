#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in $(seq 1 30); do .venv/bin/python -m scripts.camus_zeroshot_method > logs/camus/zeroshot_method.log 2>&1 && break; sleep 120; done
