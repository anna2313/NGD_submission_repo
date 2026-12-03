#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/cifar_marglik_closed_c45.jsonl
for c in kfac_probe kfac_mc kfac_tr_probe; do
  run c5_plain_$c uv run python probes/cifar_marglik_closed.py --model plain --curvature $c --out $OUT
done
for mdl in ln fixup; do
  for c in none diag_probe diag_free kron_probe kfac_probe; do
    run c4_${mdl}_$c uv run python probes/cifar_marglik_closed.py --model $mdl --curvature $c --out $OUT
  done
  for d in 0.5 1 1.5 2; do
    run c4_${mdl}_fixed_$d uv run python probes/cifar_marglik_closed.py --model $mdl --curvature fixed --fixed_log10_delta $d --tag fixed$d --out $OUT
  done
done
echo "QUEUE29 EMPTY $(date -u +%H:%M)"
