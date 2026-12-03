#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/cifar_marglik_closed_c3d.jsonl
for s in 1 2; do
  run c3d_adam_kron_probe_s$s uv run python probes/cifar_marglik_closed.py --curvature kron_probe --seed $s --tag seed$s --out $OUT
  run c3d_shampoo_kron_free_s$s uv run python probes/cifar_marglik_closed.py --optimizer shampoo --curvature kron_free --seed $s --tag seed$s --out $OUT
  run c3d_shampoo_kron_probe_s$s uv run python probes/cifar_marglik_closed.py --optimizer shampoo --curvature kron_probe --seed $s --tag seed$s --out $OUT
done
echo "QUEUE28 EMPTY $(date -u +%H:%M)"
