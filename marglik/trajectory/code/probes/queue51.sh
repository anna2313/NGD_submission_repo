#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }

run t9c_shampoo_smoke uv run python probes/cifar_marglik_adamw.py --optimizer shampoo --arm adamw_free --steps 40 --burnin 20 --update_every 20 --probe_n 64 --out probes/results/_smoke_t9.jsonl
run t9c_muon_smoke uv run python probes/cifar_marglik_adamw.py --optimizer muon --arm adamw_free --steps 40 --burnin 20 --update_every 20 --probe_n 64 --out probes/results/_smoke_t9.jsonl
run t9c_shampoo_adamw_free uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm adamw_free --out probes/results/cifar_marglik_adamw.jsonl
run t9c_shampoo_adamw_probe uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm adamw_probe --chunk 16 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_shampoo_none uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm none --out probes/results/cifar_marglik_adamw.jsonl
run t9c_shampoo_fixed_0.1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm fixed --fixed_lambda 0.1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_shampoo_fixed_0.3 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm fixed --fixed_lambda 0.3 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_shampoo_fixed_1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm fixed --fixed_lambda 1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_shampoo_fixed_3 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer shampoo --arm fixed --fixed_lambda 3 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_adamw_free uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm adamw_free --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_adamw_probe uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm adamw_probe --chunk 16 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_none uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm none --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_fixed_0.1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm fixed --fixed_lambda 0.1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_fixed_0.3 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm fixed --fixed_lambda 0.3 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_fixed_1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm fixed --fixed_lambda 1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_muon_fixed_3 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer muon --arm fixed --fixed_lambda 3 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_adam_adamw_free_s1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer adam --arm adamw_free --seed 1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_adam_adamw_probe_s1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer adam --arm adamw_probe --chunk 16 --seed 1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_adam_fixed_s1 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer adam --arm fixed --fixed_lambda 1 --seed 1 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_adam_adamw_free_s2 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer adam --arm adamw_free --seed 2 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_adam_adamw_probe_s2 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer adam --arm adamw_probe --chunk 16 --seed 2 --out probes/results/cifar_marglik_adamw.jsonl
run t9c_adam_fixed_s2 uv run python probes/cifar_marglik_adamw.py --model plain --optimizer adam --arm fixed --fixed_lambda 1 --seed 2 --out probes/results/cifar_marglik_adamw.jsonl
run t9l_adam_adamw_free_s1 uv run python probes/lm_marglik_adamw.py --optimizer adam --arm adamw_free --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_adam_adamw_probe_s1 uv run python probes/lm_marglik_adamw.py --optimizer adam --arm adamw_probe --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_adam_fixed_s1 uv run python probes/lm_marglik_adamw.py --optimizer adam --arm fixed --fixed_lambda 1 --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_shampoo_adamw_free_s1 uv run python probes/lm_marglik_adamw.py --optimizer shampoo --arm adamw_free --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_shampoo_adamw_probe_s1 uv run python probes/lm_marglik_adamw.py --optimizer shampoo --arm adamw_probe --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_shampoo_fixed_s1 uv run python probes/lm_marglik_adamw.py --optimizer shampoo --arm fixed --fixed_lambda 3 --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_muon_adamw_free_s1 uv run python probes/lm_marglik_adamw.py --optimizer muon --arm adamw_free --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_muon_adamw_probe_s1 uv run python probes/lm_marglik_adamw.py --optimizer muon --arm adamw_probe --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_muon_fixed_s1 uv run python probes/lm_marglik_adamw.py --optimizer muon --arm fixed --fixed_lambda 1 --seed 1 --out probes/results/lm_marglik_adamw.jsonl
run t9l_adam_adamw_free_s2 uv run python probes/lm_marglik_adamw.py --optimizer adam --arm adamw_free --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_adam_adamw_probe_s2 uv run python probes/lm_marglik_adamw.py --optimizer adam --arm adamw_probe --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_adam_fixed_s2 uv run python probes/lm_marglik_adamw.py --optimizer adam --arm fixed --fixed_lambda 1 --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_shampoo_adamw_free_s2 uv run python probes/lm_marglik_adamw.py --optimizer shampoo --arm adamw_free --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_shampoo_adamw_probe_s2 uv run python probes/lm_marglik_adamw.py --optimizer shampoo --arm adamw_probe --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_shampoo_fixed_s2 uv run python probes/lm_marglik_adamw.py --optimizer shampoo --arm fixed --fixed_lambda 3 --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_muon_adamw_free_s2 uv run python probes/lm_marglik_adamw.py --optimizer muon --arm adamw_free --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_muon_adamw_probe_s2 uv run python probes/lm_marglik_adamw.py --optimizer muon --arm adamw_probe --seed 2 --out probes/results/lm_marglik_adamw.jsonl
run t9l_muon_fixed_s2 uv run python probes/lm_marglik_adamw.py --optimizer muon --arm fixed --fixed_lambda 1 --seed 2 --out probes/results/lm_marglik_adamw.jsonl
echo "QUEUE51 EMPTY $(date -u +%H:%M)"
