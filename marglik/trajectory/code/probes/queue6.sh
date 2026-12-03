#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t5f_kendall uv run python probes/rotmnist_multitask.py --lams 30 1000 --methods kendall --s_lr 0.1 --out probes/results/rotmnist_multitask_t5f.jsonl
echo "QUEUE6 EMPTY $(date -u +%H:%M)"
