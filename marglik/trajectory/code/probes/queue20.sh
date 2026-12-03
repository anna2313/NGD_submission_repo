#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run p2_muon_seeds_hi_lr uv run python probes/lm_optimizers_compare.py --lrs 3e-3 1e-2 --seeds 1 2 --methods muon --batches 512 --out probes/results/lm_optimizers_compare.jsonl
echo "QUEUE20 EMPTY $(date -u +%H:%M)"
