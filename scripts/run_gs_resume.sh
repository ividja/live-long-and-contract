#!/bin/bash
# resume of run_gs_pipeline.sh from the student stage (teacher outlines gated_train_2500.npz / sam_train_2500.npz already exist)
cd "$(dirname "$0")/.."
mkdir -p logs/label_free_gs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*" >&2; sleep 180; done; return 1; }
L=logs/label_free_gs
run .venv/bin/python -m scripts.train_seg_teacher seg_gs 2500 8000 > $L/student.log 2>&1 || exit 1
.venv/bin/python -m scripts.eval_seg seg_gs tmp_gs dev > $L/student_dice.log 2>&1
for n in 2500 7000; do run .venv/bin/python -m scripts.predict_train_masks seg_gs $n >> $L/predict_masks.log 2>&1 || exit 1; done
exec scripts/run_label_free_chain_gs.sh
