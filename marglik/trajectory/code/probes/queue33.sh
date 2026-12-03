#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s1_big_lm_shampoo_m64 uv run python probes/lm_shampoo_probe.py --n_layers 12 --n_heads 8 --d_model 512 --batches 64 --chunk 2 --probe_n 2048 --direct_K 64 --out probes/results/lm_shampoo_probe_big.jsonl
echo "QUEUE33 EMPTY $(date -u +%H:%M)"
