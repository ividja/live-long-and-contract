#!/bin/bash
# waits for the frame export (pid $1), then runs the detached pipeline
while kill -0 "$1" 2>/dev/null; do sleep 15; done
scripts/run_bp_e2e.sh
