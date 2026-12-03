#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run g1_smoke uv run --with transformers python probes/gpt2_marglik_closed.py --curvature diag_free --steps 30 --burnin 10 --update_every 10 --probe_n 4 --n_train 64 --out probes/results/_smoke_g1.jsonl
run g1_smoke_probe uv run --with transformers python probes/gpt2_marglik_closed.py --curvature diag_probe --steps 20 --burnin 10 --update_every 10 --probe_n 4 --n_train 64 --out probes/results/_smoke_g1.jsonl
run g1_none uv run --with transformers python probes/gpt2_marglik_closed.py --curvature none --out probes/results/gpt2_marglik_closed.jsonl
run g1_free uv run --with transformers python probes/gpt2_marglik_closed.py --curvature diag_free --out probes/results/gpt2_marglik_closed.jsonl
run g1_probe uv run --with transformers python probes/gpt2_marglik_closed.py --curvature diag_probe --out probes/results/gpt2_marglik_closed.jsonl
for d in 2 3 4 5; do
  run g1_fixed_d$d uv run --with transformers python probes/gpt2_marglik_closed.py --curvature fixed --fixed_log10_delta $d --out probes/results/gpt2_marglik_closed.jsonl
done
echo "QUEUE42 EMPTY $(date -u +%H:%M)"
