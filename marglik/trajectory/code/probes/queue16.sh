#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/lm_marglik_closed_v4.jsonl
for arm in "adam diag_free" "adam diag_probe" "adam diag_mc" "shampoo kron_free" "shampoo kron_probe" "muon kron_probe" "shampoo diag_free"; do
  set -- $arm
  run "t6g_${1}_${2}" uv run python probes/lm_marglik_closed_v4.py --optimizer $1 --curvature $2 --out $OUT
done
for d in 2 3 4; do
  run t6g_adam_fixed_$d uv run python probes/lm_marglik_closed_v4.py --optimizer adam --curvature fixed --fixed_log10_delta $d --tag fixed$d --out $OUT
done
echo "QUEUE16 EMPTY $(date -u +%H:%M)"
