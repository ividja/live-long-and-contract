#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
m=$1; N=${2:-256}; B=$3
for te in 0 1 2; do for t in $(seq 1 10); do .venv/bin/python -m scripts.turing_train $m $N 0 $B $te > logs/turing_${m}_N${N}_t${te}.log 2>&1 && grep -q "G3_pass" logs/turing_${m}_N${N}_t${te}.log && break; sleep 60; done; done
