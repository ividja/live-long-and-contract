#!/bin/bash
# All-dataset end-to-end run: BiomedParse outlines for CAMUS / PSAX / ACDC training videos, then train and score every source x seed on all five targets. Idempotent, retried for GPU out-of-memory. Waits for pid $1 first. Log: logs/bp_e2e_full.log
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT="$(pwd)"
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
[ -f external/masks_trainbp2.npz ] || {
  [ -f external/frames_trainbp2.npz ] || .venv/bin/python -m scripts.bp_train_masks2 export
  (cd external/BiomedParse && PYTHONPATH=. ../bp/bin/python "$ROOT"/scripts/outline_external_runner.py "$ROOT"/external/frames_trainbp2.npz "$ROOT"/external/masks_trainbp2.npz "left ventricle")
}
.venv/bin/python - <<'P'
import numpy as np
Z=np.load("data/cache/bp_train_masks.npz"); F=np.load("external/frames_trainbp2.npz")
if not set(F["hashes"]) <= set(Z["hashes"]): raise SystemExit(1)
P
[ $? -eq 0 ] || .venv/bin/python -m scripts.bp_train_masks2 ingest
for pass in 1 2 3; do
  for s in 0 1 2 3 4; do for src in adult ped_a4c camus ped_psax acdc; do
    .venv/bin/python -m scripts.outline_bp_e2e $s $src
  done; done
done; echo ALL_DONE
