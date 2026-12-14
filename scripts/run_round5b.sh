#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r() { name=$1; shift; for t in $(seq 1 20); do .venv/bin/python -m scripts.round5_reader "$@" > logs/round5_$name.log 2>&1 && return 0; sleep 90; done; }
r r5_pre r5_pre 2500
r r1_pre_2500 r1_pre 2500
r r1_scratch_2500 r1_scratch 2500
r r1_pre_100 r1_pre 100
r r1_scratch_100 r1_scratch 100
r r5_scratch r5_scratch 2500
