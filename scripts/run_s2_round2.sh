#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tr() { for t in $(seq 1 20); do "$@" && return 0; sleep 90; done; return 1; }
for s in 1 2; do TPN_SEED=$s tr .venv/bin/python -m scripts.train_tracker_sup trkS_sup_s$s sup 6000 > logs/improve_trkS_sup_s$s.log 2>&1; done
TPN_BASE=32 TPN_DEPTH=4 tr .venv/bin/python -m scripts.train_tracker_sup trkS_supbig sup 9000 > logs/improve_trkS_supbig.log 2>&1
for t in trkS_sup_s1 trkS_sup_s2 trkS_supbig; do tr .venv/bin/python -m scripts.improve_s2_auto $t seg_b1big > logs/improve_s2auto_${t}_seg_b1big.log 2>&1; tr .venv/bin/python -m scripts.improve_s2_trainfeats $t > logs/improve_s2train_$t.log 2>&1; done
