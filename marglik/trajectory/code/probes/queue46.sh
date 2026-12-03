#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t7b_lm_freezec uv run python probes/lm_marglik_adamw.py --arm adamw_free --freeze_c --out probes/results/lm_marglik_adamw.jsonl
run t7b_conv_freezec uv run python probes/cifar_marglik_adamw.py --model plain --arm adamw_free --freeze_c --out probes/results/cifar_marglik_adamw.jsonl
echo "QUEUE46 EMPTY $(date -u +%H:%M)"
