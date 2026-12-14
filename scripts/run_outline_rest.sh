#!/bin/bash
# re-run of the missing outline-table cells (one stream, low GPU memory); skips finished cells. Log: logs/outline_rest.log
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 3 4; do for src in adult ped_a4c camus ped_psax acdc; do .venv/bin/python -m scripts.outline_table run $s $src; done; done; echo ALL_DONE
