#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f run_echo_baselines >/dev/null; do sleep 10; done
for s in 0 1 2; do for n in A B; do .venv/bin/python -m scripts.echo_strain_auc echo_${n}_s$s > logs/strain_echo_${n}_s$s.log 2>&1; done; done
