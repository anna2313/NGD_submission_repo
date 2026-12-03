#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t8c_smoke uv run python probes/cifar_marglik_adamw.py --arm adamw_free --steps 40 --burnin 20 --update_every 20 --probe_n 64 --out probes/results/_smoke_t8.jsonl
for arm in adamw_free adamw_probe none; do run t8c_plain_$arm uv run python probes/cifar_marglik_adamw.py --model plain --arm $arm --out probes/results/cifar_marglik_adamw.jsonl; done
for lam in 0.001 0.003 0.01 0.03 0.1 0.3 1; do run t8c_plain_fixed_$lam uv run python probes/cifar_marglik_adamw.py --model plain --arm fixed --fixed_lambda $lam --out probes/results/cifar_marglik_adamw.jsonl; done
for o in shampoo muon; do
  run t8l_${o}_smoke uv run python probes/lm_marglik_adamw.py --optimizer $o --arm adamw_free --steps 40 --burnin 20 --update_every 20 --n_train 256 --out probes/results/_smoke_t8.jsonl
  for arm in adamw_free adamw_probe none; do run t8l_${o}_$arm uv run python probes/lm_marglik_adamw.py --optimizer $o --arm $arm --out probes/results/lm_marglik_adamw.jsonl; done
  for lam in 0.03 0.1 0.3 1 3 10; do run t8l_${o}_fixed_$lam uv run python probes/lm_marglik_adamw.py --optimizer $o --arm fixed --fixed_lambda $lam --out probes/results/lm_marglik_adamw.jsonl; done
done
echo "QUEUE44 EMPTY $(date -u +%H:%M)"
