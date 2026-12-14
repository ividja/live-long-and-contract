#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
for s in 0 1 2; do
  .venv/bin/python scripts/train_phase1.py configs/p1s_s$s.yaml > logs/runs_p1s_s$s.log 2>&1
  .venv/bin/python -m scripts.p1_interpret p1s_s$s > logs/interpret_p1s_s$s.log 2>&1
done
