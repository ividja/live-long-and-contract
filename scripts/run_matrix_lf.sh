#!/bin/bash
# label-free components are trained on NORMAL hearts only (TPN_NORMALS_ONLY=1 for the training stage; EF >= 50%, ACDC: NOR group)
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for s in "$@"; do
  for t in $(seq 1 20); do TPN_NORMALS_ONLY=1 .venv/bin/python -m scripts.matrix_labelfree train $s > logs/matrix_lf_train_$s.log 2>&1 && [ -f runs/lf_${s}_circ.pt ] && break; sleep 90; done
  for t in $(seq 1 20); do .venv/bin/python -m scripts.matrix_labelfree score $s > logs/matrix_lf_score_$s.log 2>&1 && [ -f reports/phase4/matrix/lf_${s}_auroc.csv ] && break; sleep 90; done
done
