#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in $(seq 1 20); do TPN_LINC=0 TPN_CYC=0.1 .venv/bin/python -m scripts.train_tracker_sup trkW_inc0cyc weak 6000 > logs/idea_trkW_inc0cyc.log 2>&1 && [ -f runs/trkW_inc0cyc/model.pt ] && break; sleep 90; done
