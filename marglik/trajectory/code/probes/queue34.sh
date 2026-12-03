#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s2_gpt2_collapse_v2 uv run --with transformers python probes/gpt2_collapse.py --batches 8 32 --probe_n 1024 --out probes/results/gpt2_collapse_v2.jsonl
echo "QUEUE34 EMPTY $(date -u +%H:%M)"
