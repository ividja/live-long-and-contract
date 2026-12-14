#!/bin/bash
cd .
for sd in 1 2 3 4; do for s in camus acdc ped_a4c ped_psax; do
  [ -f reports/phase4/matrix/sup-s${sd}_${s}_adult.csv ] && continue
  for t in 1 2 3; do SEED=$sd external/ev/bin/python -I scripts/matrix_supervised.py $s > logs/ouy_s${sd}_$s.log 2>&1; [ -f reports/phase4/matrix/sup-s${sd}_${s}_adult.csv ] && break; sleep 120; done
done; done
