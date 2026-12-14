#!/bin/bash
cd .
for d in "$@"; do for t in $(seq 1 30); do external/ev/bin/python -I scripts/finetune_supervised.py $d external/echonet_weights/r2plus1d_18_32_2_pretrained.pt data/EchoNet/raw/EchoNet-Dynamic reports/phase4/supervised_finetuned_$d > logs/finetune_$d.log 2>&1 && grep -q "^TEST" logs/finetune_$d.log && break; sleep 90; done; done
