#!/bin/bash
# CAMUS 2CH as an extra target for all 25 seed x source models (reuses trained trackers and segmenters; heads retrained per seed).
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 TARGETS=camus2 PYTHONPATH=.
run() { s=$1; src=$2; f=reports/phase3/seeds/s${s}_${src}_camus2.npz
  for try in 1 2 3 4; do [ -f $f ] && return; .venv/bin/python -m scripts.seed_run $s $src > logs/camus2_${s}_${src}.log 2>&1; [ -f $f ] || sleep 60; done; }
export -f run
for s in 0 1 2 3 4; do for src in adult ped_a4c camus ped_psax acdc; do echo "$s $src"; done; done | xargs -P3 -L1 bash -c 'run $0 $1'
echo finished
