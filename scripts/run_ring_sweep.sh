#!/bin/bash
# Ring-width sweep (k = 3, 5, 10, 14; seeds 0-2; adult and ped_a4c sources); idempotent, retried for GPU out-of-memory. Waits for pid $1 first. Log: logs/ring_sweep.log
cd "$(dirname "$0")/.."; export TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
for pass in 1 2 3; do
  for s in 0 1 2; do for k in 3 5 10 14; do for src in adult ped_a4c; do
    [ -f reports/ring_sweep/k${k}_s${s}_${src}_ped_a4c.npz ] || .venv/bin/python -m scripts.ring_sweep $k $s $src
  done; done; done
done; echo ALL_DONE
