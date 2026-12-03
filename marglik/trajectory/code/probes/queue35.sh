#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s2c_gpt2_b095_m8 uv run --with transformers python probes/gpt2_collapse.py --batches 8 --beta2 0.95 --probe_n 1024 --out probes/results/gpt2_collapse_b095_m8.jsonl
run s2c_gpt2_b095_m256 uv run --with transformers python probes/gpt2_collapse.py --batches 256 --accum 8 --beta2 0.95 --probe_n 1024 --out probes/results/gpt2_collapse_b095_m256.jsonl
run s2c_gpt2_b0999_m256 uv run --with transformers python probes/gpt2_collapse.py --batches 256 --accum 8 --beta2 0.999 --probe_n 1024 --out probes/results/gpt2_collapse_b0999_m256.jsonl
echo "QUEUE35 EMPTY $(date -u +%H:%M)"
