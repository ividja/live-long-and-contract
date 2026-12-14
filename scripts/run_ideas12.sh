#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { name=$1; shift; for t in $(seq 1 20); do env "$@" .venv/bin/python -m scripts.train_tracker_sup $name weak 6000 > logs/idea_$name.log 2>&1 && [ -f runs/$name/model.pt ] && return 0; sleep 90; done; }
run trkW_inc0 TPN_LINC=0
run trkW_inc100 TPN_LINC=100
run trkW_cyc TPN_CYC=0.1
run trkW_head TPN_HEADLOSS=1.0 TPN_HEADS=lna_shared_wall_s0
