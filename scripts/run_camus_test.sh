#!/bin/bash
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
for t in $(seq 1 40); do external/ev/bin/python -I scripts/eval_supervised_camus.py external/echonet_weights/r2plus1d_18_32_2_pretrained.pt data/EchoNet/raw/EchoNet-Dynamic data/cache/camus_native_test_4ch.npz reports/camus/supervised_echonet_test.csv > logs/camus/test_supervised.log 2>&1 && break; sleep 90; done
for t in $(seq 1 40); do [ -f data/cache/camus_cv/test.npz ] && break; .venv/bin/python -m scripts.camus_test run > logs/camus/test_run.log 2>&1 && break; sleep 90; done
.venv/bin/python -m scripts.camus_test report > logs/camus/test_report.log 2>&1
