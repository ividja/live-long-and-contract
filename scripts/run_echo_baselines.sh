#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
for s in 0 1 2; do for n in A B; do
  .venv/bin/python scripts/train_baseline.py configs/echo_${n}_s$s.yaml > logs/runs_echo_${n}_s$s.log 2>&1
done; done
