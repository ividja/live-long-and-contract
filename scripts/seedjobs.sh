#!/bin/bash
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=.
s=$1; d=$2
[ -f reports/phase3/seeds/s${s}_${d}_acdc.npz ] && grep -q "^done" logs/seed_${s}_${d}.log 2>/dev/null && exit 0
for t in 1 2 3 4; do .venv/bin/python -m scripts.seed_run $s $d > logs/seed_${s}_${d}.log 2>&1 && grep -q "^done" logs/seed_${s}_${d}.log && exit 0; sleep 180; done
