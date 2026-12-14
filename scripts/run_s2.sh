#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in sup weak none; do
  for t in $(seq 1 20); do .venv/bin/python -m scripts.train_tracker_sup trkS_$m $m 6000 > logs/improve_trkS_$m.log 2>&1 && [ -f runs/trkS_$m/model.pt ] && break; sleep 90; done
done
