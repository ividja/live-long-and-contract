#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for tr in trkS_sup trkS_weak; do for sg in seg_b1big seg_n100; do
  for t in $(seq 1 20); do .venv/bin/python -m scripts.improve_s2_auto $tr $sg > logs/improve_s2auto_${tr}_${sg}.log 2>&1 && break; sleep 90; done
done; done
