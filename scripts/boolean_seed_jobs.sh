#!/bin/bash
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=.
s=$1; d=$2; f=data/cache/y_scores_test_${d}_N4096_full_r0_s1_refv2s${s}.npz
[ -f $f ] && exit 0
for t in 1 2 3; do
  .venv/bin/python -m scripts.turing_seed_extract $s $d > logs/bool_ext_${s}_${d}.log 2>&1 && TH_REFINE=v2s${s} HEADSONLY=1 NTEACH=1 .venv/bin/python -m scripts.turing_y_train test $d 4096 3000 full 0 1 > logs/bool_y_${s}_${d}.log 2>&1
  [ -f $f ] && exit 0; sleep 180
done
