#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for foot in cavity wall; do for s in 0 1 2; do
  for try in 1 2; do .venv/bin/python scripts/train_local_adult.py shared $foot $s 3000 > logs/runs_lna_shared_${foot}_s$s.log 2>&1 && [ -f runs/lna_shared_${foot}_s$s/model.pt ] && break; sleep 20; done
done; done
echo DONE > logs/adult_heads.done
