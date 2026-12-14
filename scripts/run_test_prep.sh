#!/bin/bash
# prepares the INPUTS of the one-shot test run (tracking fields, synthetic lesions); no scores or labels are evaluated here
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TPN_ALLOW_TEST=1
.venv/bin/python -m scripts.cache_fields psaxR_B_s0 ped_psax TEST 1000 psax_test 0 2000 > logs/cache_psax_test.log 2>&1
.venv/bin/python -m scripts.make_lesions 100 2 data/cache/lesions_psax_test.npz "" TEST 1000 data/cache/fields_psax_test.npz > logs/make_lesions_test.log 2>&1
echo DONE > logs/test_prep.done
