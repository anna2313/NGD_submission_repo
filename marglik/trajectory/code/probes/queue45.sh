#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t8g_smoke uv run --with transformers python probes/gpt2_marglik_closed.py --curvature adamw_free --steps 30 --burnin 10 --update_every 10 --probe_n 4 --n_train 64 --out probes/results/_smoke_t8g.jsonl
for arm in adamw_free adamw_probe; do run t8g_$arm uv run --with transformers python probes/gpt2_marglik_closed.py --curvature $arm --out probes/results/gpt2_marglik_closed.jsonl; done
for lam in 0.1 1 10 100; do run t8g_fixed_$lam uv run --with transformers python probes/gpt2_marglik_closed.py --curvature adamw_fixed --fixed_lambda $lam --out probes/results/gpt2_marglik_closed.jsonl; done
echo "QUEUE45 EMPTY $(date -u +%H:%M)"
