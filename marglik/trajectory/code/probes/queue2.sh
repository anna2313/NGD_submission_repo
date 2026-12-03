#!/bin/bash
# Second queue: waits for queue.sh (pid given) to finish, then runs S2b.
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s2b_lr_decay_small uv run python probes/lm_lr_decay.py --batches 32 128 --out probes/results/lm_lr_decay.jsonl
echo "QUEUE2 EMPTY $(date -u +%H:%M)"
