#!/bin/bash
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=.
while pgrep -f "scripts.hmcqu_seeds" >/dev/null; do sleep 30; done
for s in 0 1 2 3 4; do
  for nl in 3 6 12; do
    [ -f reports/phase3/penrose_heads_NL${nl}_s${s}.json ] && continue
    for t in 1 2 3; do SEEDMODE=1 SEED=$s NL=$nl SHAREDONLY=$([ $nl = 3 ] && echo 0 || echo 1) .venv/bin/python -m scripts.penrose_heads > logs/rep_s${s}_nl${nl}.log 2>&1; [ -f reports/phase3/penrose_heads_NL${nl}_s${s}.json ] && break; sleep 120; done
  done
done
