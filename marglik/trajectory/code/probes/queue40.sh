#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
for model in plain ln fixup; do for d in 0 0.5 1 1.5 2 2.5 3; do for seed in 0 1 2; do
  run c6_${model}_d${d}_s${seed} uv run python probes/cifar_marglik_closed.py --model $model --optimizer adam --curvature fixed --fixed_log10_delta $d --seed $seed --out probes/results/cifar_marglik_closed_c6.jsonl
done; done; done
for d in 0.5 1 1.5; do for seed in 1 2; do
  run c6_plain_shampoo_d${d}_s${seed} uv run python probes/cifar_marglik_closed.py --model plain --optimizer shampoo --curvature fixed --fixed_log10_delta $d --seed $seed --out probes/results/cifar_marglik_closed_c6.jsonl
done; done
echo "QUEUE40 EMPTY $(date -u +%H:%M)"
