#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run p2_lr3e3 uv run python probes/lm_optimizers_compare.py --lrs 3e-3 --seeds 0 --out probes/results/lm_optimizers_compare.jsonl
run p2_seeds uv run python probes/lm_optimizers_compare.py --lrs 1e-3 --seeds 1 2 --out probes/results/lm_optimizers_compare.jsonl
echo "QUEUE13 EMPTY $(date -u +%H:%M)"
