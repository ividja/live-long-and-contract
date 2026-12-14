#!/bin/bash
# runs the given configs strictly one after another (GPU is shared with other users), retrying a failed run once
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in "$@"; do
  for try in 1 2; do
    .venv/bin/python scripts/train_phase1.py configs/$n.yaml > logs/runs_$n.log 2>&1 && [ -f runs/$n/model.pt ] && break
    sleep 20
  done
  .venv/bin/python -m scripts.p1_interpret $n 500 > logs/interpret_$n.log 2>&1
done
