#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in trk6_s1 trk6_s2; do for try in 1 2; do .venv/bin/python scripts/train_tracker.py configs/$n.yaml > logs/runs_$n.log 2>&1 && [ -f runs/$n/model.pt ] && break; sleep 20; done; done
out=reports/phase0/tracker_fix_confirm.txt; : > $out
for s in 0 1 2; do
  for spec in "echo_B_s$s 1 0 0 old_B_chain" "echo_A_s$s 100 0 0 A_refined" "trk6_s$s 1 20 1 fixedB_chain" "trk6_s$s 100 20 1 fixedB_refined"; do
    set -- $spec
    echo "## seed $s $5" >> $out
    .venv/bin/python -m scripts.eval_refine $1 200 $2 0.5 $3 100 $4 2>&1 | grep -E "^chain|^refined" >> $out
  done
done
echo DONE >> $out
