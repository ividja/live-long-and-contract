#!/bin/bash
# waits for pid $1, then re-runs the (idempotent) pipeline once to fill cells that failed (e.g. GPU out-of-memory from other jobs); up to 2 retries. Log: logs/bp_e2e_retry.log
while kill -0 "$1" 2>/dev/null; do sleep 30; done
for k in 1 2; do scripts/run_bp_e2e.sh; done
