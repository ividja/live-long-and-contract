#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r() { name=$1; shift; for t in $(seq 1 20); do env TPN_STEPS=6000 TPN_B=16 TPN_LR=1e-3 TPN_TAG=_long .venv/bin/python -m scripts.round5_reader "$@" > logs/round5_$name.log 2>&1 && return 0; sleep 90; done; }
r long_pre r1res_pre 2500
r long_scratch r1res_scratch 2500
