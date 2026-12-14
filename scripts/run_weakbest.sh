#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r() { for t in $(seq 1 20); do "$@" && return 0; sleep 90; done; return 1; }
r .venv/bin/python -m scripts.improve_s2_trainfeats trkW_all > logs/weakbest_trainfeats.log 2>&1
for sg in seg_n100 seg_b1big; do
  r .venv/bin/python -m scripts.improve_s2_auto trkW_all $sg > logs/weakbest_auto_$sg.log 2>&1
  r .venv/bin/python -m scripts.improve_s2_readout trkW_all $sg > logs/weakbest_readout_$sg.log 2>&1
done
