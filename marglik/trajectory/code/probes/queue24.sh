#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/cifar_marglik_closed.jsonl
for c in none diag_free diag_probe diag_mc diag_free_data; do
  run c3_cifar_$c uv run python probes/cifar_marglik_closed.py --curvature $c --out $OUT
done
for d in 0 1 2 3; do
  run c3_cifar_fixed_$d uv run python probes/cifar_marglik_closed.py --curvature fixed --fixed_log10_delta $d --tag fixed$d --out $OUT
done
echo "QUEUE24 EMPTY $(date -u +%H:%M)"
