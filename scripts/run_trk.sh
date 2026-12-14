#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in "$@"; do
  for try in 1 2; do .venv/bin/python scripts/train_tracker.py configs/$n.yaml > logs/runs_$n.log 2>&1 && [ -f runs/$n/model.pt ] && break; sleep 20; done
done
