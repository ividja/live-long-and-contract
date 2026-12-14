#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
r() { name=$1; mode=$2; shift 2; for t in $(seq 1 20); do env "$@" .venv/bin/python -m scripts.train_tracker_sup $name $mode 6000 > logs/idea_$name.log 2>&1 && [ -f runs/$name/model.pt ] && return 0; sleep 90; done; }
r trkW_all weak TPN_LINC=0 TPN_CYC=0.1 TPN_HEADLOSS=1.0 TPN_HEADS=lna_shared_wall_s0
r trkS_head sup TPN_HEADLOSS=1.0 TPN_HEADS=lna_shared_wall_s0
