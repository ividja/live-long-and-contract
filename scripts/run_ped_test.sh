#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for t in $(seq 1 40); do external/ev/bin/python -I scripts/eval_supervised_ped.py external/echonet_weights/r2plus1d_18_32_2_pretrained.pt data/EchoNet/raw/EchoNet-Dynamic data/EchoNetPediatric/echonetpediatric/pediatric_echo_avi/pediatric_echo_avi/A4C data/cache/ped_a4c_test_names.npz reports/phase4/supervised_echonet_ped_a4c_test_predictions.csv > logs/camus/ped_test_supervised.log 2>&1 && break; sleep 90; done
for t in $(seq 1 40); do [ -f reports/phase4/ped_a4c_test_scores.csv ] && break; .venv/bin/python -m scripts.ped_a4c_test run > logs/camus/ped_test_run.log 2>&1 && break; sleep 90; done
.venv/bin/python -m scripts.ped_a4c_test report > logs/camus/ped_test_report.log 2>&1
