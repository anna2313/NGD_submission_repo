#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }

run t9g_muon_smoke uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer muon --curvature adamw_free --steps 30 --burnin 10 --update_every 10 --probe_n 4 --n_train 64 --out probes/results/_smoke_t9g.jsonl
run t9g_shampoo_smoke uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer shampoo --curvature adamw_free --steps 30 --burnin 10 --update_every 10 --probe_n 4 --n_train 64 --out probes/results/_smoke_t9g.jsonl
run t9g_muon_adamw_free uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer muon --curvature adamw_free --out probes/results/gpt2_marglik_closed.jsonl
run t9g_muon_adamw_probe uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer muon --curvature adamw_probe --out probes/results/gpt2_marglik_closed.jsonl
run t9g_muon_fixed_10 uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer muon --curvature adamw_fixed --fixed_lambda 10 --out probes/results/gpt2_marglik_closed.jsonl
run t9g_muon_fixed_100 uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer muon --curvature adamw_fixed --fixed_lambda 100 --out probes/results/gpt2_marglik_closed.jsonl
run t9g_muon_fixed_1000 uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer muon --curvature adamw_fixed --fixed_lambda 1000 --out probes/results/gpt2_marglik_closed.jsonl
run t9g_shampoo_adamw_free uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer shampoo --curvature adamw_free --out probes/results/gpt2_marglik_closed.jsonl
run t9g_shampoo_adamw_probe uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer shampoo --curvature adamw_probe --out probes/results/gpt2_marglik_closed.jsonl
run t9g_shampoo_fixed_10 uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer shampoo --curvature adamw_fixed --fixed_lambda 10 --out probes/results/gpt2_marglik_closed.jsonl
run t9g_shampoo_fixed_100 uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer shampoo --curvature adamw_fixed --fixed_lambda 100 --out probes/results/gpt2_marglik_closed.jsonl
run t9g_shampoo_fixed_1000 uv run --with transformers python probes/gpt2_marglik_closed.py --optimizer shampoo --curvature adamw_fixed --fixed_lambda 1000 --out probes/results/gpt2_marglik_closed.jsonl
echo "QUEUE52 EMPTY $(date -u +%H:%M)"
