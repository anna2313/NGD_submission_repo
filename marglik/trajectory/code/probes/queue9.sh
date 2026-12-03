#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run p1d_shampoo_b09 uv run python probes/lm_shampoo_probe.py --beta2 0.9 --batches 512 32 --direct_K 64 --out probes/results/lm_shampoo_probe_b09.jsonl
run p2_optimizers uv run python probes/lm_optimizers_compare.py --out probes/results/lm_optimizers_compare.jsonl
echo "QUEUE9 EMPTY $(date -u +%H:%M)"
