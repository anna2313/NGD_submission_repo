#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run p1e_directions uv run python probes/lm_shampoo_probe.py --ckpts 4000 --direct_K 16 --out probes/results/lm_shampoo_directions.jsonl
echo "QUEUE10 EMPTY $(date -u +%H:%M)"
