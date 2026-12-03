#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t5_rotmnist uv run python probes/rotmnist_multitask.py --out probes/results/rotmnist_multitask.jsonl
run t6a_lm_marglik uv run python probes/lm_marglik.py --out probes/results/lm_marglik.jsonl
echo "QUEUE5 EMPTY $(date -u +%H:%M)"
