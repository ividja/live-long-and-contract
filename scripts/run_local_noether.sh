#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m scripts.cache_fields psaxR_B_s0 ped_psax VAL 500 psax_val 0 1000 > logs/cache_psax_val.log 2>&1
.venv/bin/python -m scripts.cache_fields psaxR_B_s0 ped_psax TRAIN 3100 psax_refnormals 1 500 > logs/cache_psax_ref.log 2>&1
for kind in shared independent; do for s in 0 1 2; do
  for try in 1 2; do .venv/bin/python scripts/train_local_noether.py $kind $s 3000 > logs/runs_ln_${kind}_s$s.log 2>&1 && [ -f runs/ln_${kind}_s$s/model.pt ] && break; sleep 20; done
done; done
echo DONE > logs/local_noether_train.done
