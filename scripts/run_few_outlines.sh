#!/bin/bash
# Test: how few human ED outlines does the segmentation network need? Train on 10 / 25 / 50 outlines, check Dice, then run the fully automatic
# pipeline on the development half with each (frozen tracker, heads, circuits, reference).
cd "$(dirname "$0")/.."
mkdir -p logs/few_outlines
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*" >&2; sleep 120; done; return 1; }
for n in 10 25 50; do
  run .venv/bin/python scripts/train_seg.py seg_n$n b1 8000 32 4 $n > logs/few_outlines/seg_n$n.log 2>&1
  .venv/bin/python -m scripts.eval_seg seg_n$n tmp_n$n dev > logs/few_outlines/dice_n$n.log 2>&1
done
for n in 10 25 50; do run .venv/bin/python -m scripts.multibeat_auto VAL 1300 auto_n${n}_dev 0 2 2000 seg_n$n > logs/few_outlines/auto_n${n}_dev.log 2>&1 & done
wait
for n in 10 25 50; do TPN_HALVES=dev .venv/bin/python -m scripts.multibeat_eval reports/improve/outlines_n$n auto_n$n > logs/few_outlines/eval_n$n.log 2>&1; done
echo done > logs/few_outlines/DONE
