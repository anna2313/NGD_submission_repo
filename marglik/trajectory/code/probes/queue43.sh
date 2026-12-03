#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t7_smoke uv run python probes/lm_marglik_adamw.py --arm adamw_free --steps 40 --burnin 20 --update_every 20 --n_train 256 --out probes/results/_smoke_t7.jsonl
run t7_adamw_free uv run python probes/lm_marglik_adamw.py --arm adamw_free --out probes/results/lm_marglik_adamw.jsonl
run t7_adamw_probe uv run python probes/lm_marglik_adamw.py --arm adamw_probe --out probes/results/lm_marglik_adamw.jsonl
run t7_none uv run python probes/lm_marglik_adamw.py --arm none --out probes/results/lm_marglik_adamw.jsonl
for lam in 0.03 0.1 0.3 1 3 10; do
  run t7_fixed_$lam uv run python probes/lm_marglik_adamw.py --arm fixed --fixed_lambda $lam --out probes/results/lm_marglik_adamw.jsonl
done
echo "QUEUE43 EMPTY $(date -u +%H:%M)"
