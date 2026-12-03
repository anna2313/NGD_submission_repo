#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s3_gpt2_shampoo uv run --with transformers python probes/gpt2_shampoo_probe.py --m 8 --steps 1000 --ckpts 250 500 1000 --probe_n 512 --direct_K 16 --precond_every 20 --beta2 0.95 --out probes/results/gpt2_shampoo_probe.jsonl
echo "QUEUE41 EMPTY $(date -u +%H:%M)"
