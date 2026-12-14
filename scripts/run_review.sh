#!/bin/bash
# Review experiments, sequential on the shared GPU; idempotent (skips finished cells), passes retried for GPU out-of-memory. Log: logs/review.log
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT="$(pwd)"
DS="adult ped_a4c camus ped_psax acdc"
# 1) BiomedParse on all frames (one volume per window; source-independent, 5 targets)
for pass in 1 2; do for t in camus acdc ped_a4c ped_psax adult; do
  [ -f external/allframes_${t}_bpvol.npz ] || (cd external/BiomedParse && PYTHONPATH=. ../bp/bin/python "$ROOT"/scripts/rev_bp_runner_vol.py "$ROOT"/external/allframes_${t}.npz "$ROOT"/external/allframes_${t}_bpvol.npz > "$ROOT"/logs/rev_bpvol_${t}.log 2>&1)
done; done
.venv/bin/python -m scripts.rev_bp_allframes score
# 2) tracker without incompressibility, 3 seeds x 5 sources
for pass in 1 2 3; do for s in 0 1 2; do for src in $DS; do .venv/bin/python -m scripts.rev_noinc $s $src; done; done; done
# 3) normal-only autoencoder, 3 seeds x 5 sources
for pass in 1 2 3; do for s in 0 1 2; do for src in $DS; do .venv/bin/python -m scripts.rev_ae $s $src; done; done; done
echo ALL_DONE
