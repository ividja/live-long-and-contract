#!/bin/bash
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=.
for s in 0 1 2 3 4; do
  [ -f paper/tables/sensitivity_outline_s${s}.json ] && continue
  for t in 1 2 3; do SEED=$s .venv/bin/python -m scripts.paper_sensitivity > logs/sens_s${s}.log 2>&1; [ -f paper/tables/sensitivity_outline_s${s}.json ] && break; sleep 120; done
done
