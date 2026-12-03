#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run c3c_kron_evidence_n4096 uv run python probes/cifar_marglik_evidence_curve.py --kron --fixed_log10_delta 1 --out probes/results/cifar_marglik_evidence_curve_c3c.jsonl
run c3c_evidence_n16384 uv run python probes/cifar_marglik_evidence_curve.py --n_train 16384 --fixed_log10_delta 1 --out probes/results/cifar_marglik_evidence_curve_c3c.jsonl
OUT=probes/results/cifar_marglik_closed_n16384.jsonl
for c in none diag_probe diag_free; do
  run c3c_closed_n16384_$c uv run python probes/cifar_marglik_closed.py --n_train 16384 --curvature $c --out $OUT
done
for d in 0.5 1 1.5; do
  run c3c_closed_n16384_fixed_$d uv run python probes/cifar_marglik_closed.py --n_train 16384 --curvature fixed --fixed_log10_delta $d --tag fixed$d --out $OUT
done
echo "QUEUE26 EMPTY $(date -u +%H:%M)"
