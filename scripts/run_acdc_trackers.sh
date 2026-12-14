#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in sup weak; do
  if [ $m = weak ]; then export TPN_LINC=0 TPN_CYC=0.1; else unset TPN_LINC TPN_CYC; fi
  for t in $(seq 1 20); do .venv/bin/python -m scripts.train_tracker_sup tgt_acdc_$m $m 6000 acdc > logs/matrix_tgt_acdc_$m.log 2>&1 && [ -f runs/tgt_acdc_$m/model.pt ] && break; sleep 90; done
done
