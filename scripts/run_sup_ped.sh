#!/bin/bash
cd .
for t in $(seq 1 60); do
  external/ev/bin/python -I scripts/eval_supervised_ped.py external/echonet_weights/r2plus1d_18_32_2_pretrained.pt data/EchoNet/raw/EchoNet-Dynamic data/EchoNetPediatric/echonetpediatric/pediatric_echo_avi/pediatric_echo_avi/A4C data/cache/ped_a4c_dev_names.npz reports/phase2/supervised_echonet_ped_a4c_dev_predictions.csv > logs/camus/sup_ped.log 2>&1 && break
  sleep 120
done
