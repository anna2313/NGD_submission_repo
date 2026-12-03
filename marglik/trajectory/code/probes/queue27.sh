#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/cifar_marglik_closed_c3d.jsonl
run c3d_adam_kron_probe_n4096 uv run python probes/cifar_marglik_closed.py --curvature kron_probe --out $OUT
run c3d_adam_kron_probe_n16384 uv run python probes/cifar_marglik_closed.py --n_train 16384 --curvature kron_probe --tag n16384 --out $OUT
for c in none diag_free kron_free kron_probe; do
  run c3d_shampoo_$c uv run python probes/cifar_marglik_closed.py --optimizer shampoo --curvature $c --out $OUT
done
for d in 0.5 1; do
  run c3d_shampoo_fixed_$d uv run python probes/cifar_marglik_closed.py --optimizer shampoo --curvature fixed --fixed_log10_delta $d --tag fixed$d --out $OUT
done
echo "QUEUE27 EMPTY $(date -u +%H:%M)"
