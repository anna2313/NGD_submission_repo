#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t8g_fixed_1000 uv run --with transformers python probes/gpt2_marglik_closed.py --curvature adamw_fixed --fixed_lambda 1000 --out probes/results/gpt2_marglik_closed.jsonl
echo "QUEUE50 EMPTY $(date -u +%H:%M)"
