#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1  # needed only because scripts.matrix_ours asserts at import; this script loads TRAIN/VAL unless asked for test
for t in $(seq 1 20); do .venv/bin/python -m scripts.turing_extract $1 > logs/turing_extract_$1.log 2>&1 && [ -f data/cache/turing_feats_$1.npz ] && break; sleep 90; done
