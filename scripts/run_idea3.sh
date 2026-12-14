#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in lesions refs; do for t in $(seq 1 20); do .venv/bin/python -m scripts.make_field_lesions $m > logs/idea3_$m.log 2>&1 && break; sleep 90; done; done
for t in $(seq 1 20); do .venv/bin/python -m scripts.field_lesion_eval > logs/idea3_eval.log 2>&1 && break; sleep 90; done
