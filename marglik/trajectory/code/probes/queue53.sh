#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }

run m1_smoke uv run python probes/cifar_multitask_marglik.py --arm pertask --steps 40 --burnin 20 --update_every 20 --out probes/results/_smoke_m1.jsonl
run m1_none_s0 uv run python probes/cifar_multitask_marglik.py --arm none --seed 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_pertask_s0 uv run python probes/cifar_multitask_marglik.py --arm pertask --seed 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_shared_s0 uv run python probes/cifar_multitask_marglik.py --arm shared --seed 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_none_s1 uv run python probes/cifar_multitask_marglik.py --arm none --seed 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_pertask_s1 uv run python probes/cifar_multitask_marglik.py --arm pertask --seed 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_shared_s1 uv run python probes/cifar_multitask_marglik.py --arm shared --seed 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_none_s2 uv run python probes/cifar_multitask_marglik.py --arm none --seed 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_pertask_s2 uv run python probes/cifar_multitask_marglik.py --arm pertask --seed 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_shared_s2 uv run python probes/cifar_multitask_marglik.py --arm shared --seed 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed_d0 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed_d0.5 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 0.5 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed_d1 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed_d1.5 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 1.5 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed_d2 uv run python probes/cifar_multitask_marglik.py --arm fixed --fixed_log10_delta 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d0_db0 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 0 --fixed_log10_delta_b 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d0_db1 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 0 --fixed_log10_delta_b 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d0_db2 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 0 --fixed_log10_delta_b 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d0_db3 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 0 --fixed_log10_delta_b 3 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d0_db4 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 0 --fixed_log10_delta_b 4 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d1_db0 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 1 --fixed_log10_delta_b 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d1_db1 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 1 --fixed_log10_delta_b 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d1_db2 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 1 --fixed_log10_delta_b 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d1_db3 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 1 --fixed_log10_delta_b 3 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d1_db4 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 1 --fixed_log10_delta_b 4 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d2_db0 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 2 --fixed_log10_delta_b 0 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d2_db1 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 2 --fixed_log10_delta_b 1 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d2_db2 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 2 --fixed_log10_delta_b 2 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d2_db3 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 2 --fixed_log10_delta_b 3 --out probes/results/cifar_multitask_marglik.jsonl
run m1_fixed2_d2_db4 uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta 2 --fixed_log10_delta_b 4 --out probes/results/cifar_multitask_marglik.jsonl
echo "QUEUE53 EMPTY $(date -u +%H:%M)"
