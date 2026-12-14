#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m scripts.variants A5_intensity base_trk6s0 A1a_lcn A1b_grad A2a_t2_1 A2b_t2_10 A3_trk6s1 A3_trk6s2 A4a_noinc A4b_fine > logs/variants_round1.log 2>&1
echo DONE > logs/round1.done
