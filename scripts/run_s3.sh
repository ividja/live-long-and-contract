#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for cfg in "trkS_sup seg_b1big" "trkS_weak seg_n100"; do set -- $cfg
  for t in $(seq 1 20); do .venv/bin/python -m scripts.improve_s3_tpn $1 $2 > logs/improve_s3_$1_$2.log 2>&1 && break; sleep 90; done
done
