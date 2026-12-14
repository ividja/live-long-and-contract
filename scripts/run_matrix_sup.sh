#!/bin/bash
cd .
for s in "$@"; do for t in $(seq 1 20); do external/ev/bin/python -I scripts/matrix_supervised.py $s > logs/matrix_sup_$s.log 2>&1 && grep -q "^done" logs/matrix_sup_$s.log && break; sleep 90; done; done
