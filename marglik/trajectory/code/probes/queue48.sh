#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
for lam in 3 10; do run t8c_plain_fixed_$lam uv run python probes/cifar_marglik_adamw.py --model plain --arm fixed --fixed_lambda $lam --out probes/results/cifar_marglik_adamw.jsonl; done
echo "QUEUE48 EMPTY $(date -u +%H:%M)"
