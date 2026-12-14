#!/bin/bash
# Detached pipeline: BiomedParse ED outlines of the training videos -> ingest -> train and score the whole pipeline on them (adult, ped_a4c; seeds 0-4). Safe to re-run. Log: logs/bp_e2e.log
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT="$(pwd)"
[ -f data/cache/bp_train_masks.npz ] || {
  [ -f external/frames_trainbp.npz ] || .venv/bin/python -m scripts.bp_train_masks export
  [ -f external/masks_trainbp.npz ] || (cd external/BiomedParse && PYTHONPATH=. ../bp/bin/python "$ROOT"/scripts/outline_external_runner.py "$ROOT"/external/frames_trainbp.npz "$ROOT"/external/masks_trainbp.npz "left ventricle")
  .venv/bin/python -m scripts.bp_train_masks ingest
}
for s in 0 1 2 3 4; do for src in adult ped_a4c; do
  [ -f reports/outline_table_bp/s${s}_${src}_ped_a4c.npz ] || .venv/bin/python -m scripts.outline_bp_e2e $s $src
done; done; echo ALL_DONE
