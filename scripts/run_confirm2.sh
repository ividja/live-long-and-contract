#!/bin/bash
cd "$(dirname "$0")/.."
out=reports/phase0/tracker_fix_confirm_edonly.txt; : > $out
for s in 0 1 2; do
  echo "## seed $s fixedB_refined_EDonly" >> $out
  .venv/bin/python -m scripts.eval_refine trk6_s$s 200 100 0.5 20 100 2 2>&1 | grep -E "^refined" >> $out
done
echo DONE >> $out
