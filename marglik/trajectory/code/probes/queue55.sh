#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
O=probes/results/cifar_multitask_marglik_m2.jsonl
for s in 0 1 2; do run m2_kfac_mc_task_s$s uv run python probes/cifar_multitask_marglik.py --arm kfac_mc --groups task --seed $s --out $O; done
run m2_diag_pertask_s0 uv run python probes/cifar_multitask_marglik.py --arm pertask --seed 0 --out $O
for s in 0 1 2; do run m2_kfac_mc_layer_s$s uv run python probes/cifar_multitask_marglik.py --arm kfac_mc --groups layer --seed $s --out $O; done
run m2_kfac_task_s0 uv run python probes/cifar_multitask_marglik.py --arm kfac --groups task --seed 0 --out $O
echo "QUEUE55 EMPTY $(date -u +%H:%M)"
