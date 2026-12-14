#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do for m in joint seq; do
  for t in $(seq 1 20); do .venv/bin/python -m scripts.joint_ring $m $s 3000 1.0 > logs/joint_${m}_s$s.log 2>&1 && break; sleep 60; done
done; done
