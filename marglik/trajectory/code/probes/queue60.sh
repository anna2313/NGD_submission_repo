#!/bin/bash
# X7 38M Shampoo seed 1, m = 128 only, rerun alone with a smaller probe chunk after OOM (m = 32 completed in queue56).
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run x7_big_shampoo_s1_m128 uv run python probes/lm_shampoo_probe.py --n_layers 12 --n_heads 8 --d_model 512 --batches 128 --chunk 2 --probe_n 2048 --direct_K 64 --seed 1 --out probes/results/lm_shampoo_probe_big_x7.jsonl
echo "QUEUE60 EMPTY $(date -u +%H:%M)"
