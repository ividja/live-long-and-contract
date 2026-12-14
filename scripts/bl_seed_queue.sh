#!/bin/bash
cd "$(dirname "$0")/.."; PY=external/ev/bin/python
run() { # kind arch source seed
  k=$1; a=$2; s=$3; sd=$4; tag=$a; [ $sd -gt 0 ] && tag=$a-s$sd
  [ -f reports/phase4/matrix_bl/${tag}_${s}_adult.csv ] && return
  for t in 1 2 3; do
    if [ $k = fm ]; then SEED=$sd $PY -I scripts/fm_head.py $a $s > logs/bls_${tag}_$s.log 2>&1
    elif [ $k = unet ]; then SEED=$sd TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=0 PYTHONPATH=. .venv/bin/python -m scripts.baseline_unet $s > logs/bls_${tag}_$s.log 2>&1
    else SEED=$sd $PY -I scripts/baseline_train.py $a $s > logs/bls_${tag}_$s.log 2>&1; fi
    [ -f reports/phase4/matrix_bl/${tag}_${s}_adult.csv ] && return; sleep 120
  done
}
for sd in 1 2 3 4; do for a in echoclip echofm; do for s in ped_a4c ped_psax camus acdc adult; do run fm $a $s $sd; done; done; done
for sd in 1 2 3 4; do for s in camus acdc ped_a4c ped_psax adult; do run unet unet $s $sd; done; done
for a in cnn_tf r3d18; do for sd in 1 2 3 4; do for s in camus acdc ped_a4c ped_psax; do run vid $a $s $sd; done; done; done
for a in cnn_tf r3d18; do for sd in 1 2 3 4; do run vid $a adult $sd; done; done
