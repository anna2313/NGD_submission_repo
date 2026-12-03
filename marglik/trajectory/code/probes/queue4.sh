#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s4b_recon uv run python probes/lm_time_avg_target.py --lr 1e-3 --batches 64 256 --beta2s 0.999 --window 3975 --every 25 --spike_factor 10 --out probes/results/lm_time_avg_target_highlr_recon.jsonl
echo "QUEUE4 EMPTY $(date -u +%H:%M)"
