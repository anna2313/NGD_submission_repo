#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run m1_fixed_d1.5_s1 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 1.5 --seed 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed_d1.5_s2 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 1.5 --seed 2 --out probes/results/cifar_multitask_marglik.jsonl
echo "QUEUE54 EMPTY $(date -u +%H:%M)"
