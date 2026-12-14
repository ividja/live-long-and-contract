#!/bin/bash
# Detached pipeline for the all-dataset outline table; safe to re-run (skips finished steps). Log: logs/outline_all.log
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=.
ROOT="$(pwd)"
while kill -0 "$1" 2>/dev/null; do sleep 20; done
for t in camus ped_psax acdc; do
  [ -f reports/outline_backends/masks_bp_$t.npz ] || (cd external/BiomedParse && PYTHONPATH=. ../bp/bin/python "$ROOT"/scripts/outline_external_runner.py "$ROOT"/external/frames_$t.npz "$ROOT"/reports/outline_backends/masks_bp_$t.npz "left ventricle")
done
for stream in "0 1 2" "3 4"; do
  ( for s in $stream; do for src in adult ped_a4c camus ped_psax acdc; do .venv/bin/python -m scripts.outline_table run $s $src; done; done ) &
done
wait; echo ALL_DONE
