#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
for arm in "adam none" "adam diag_free" "adam diag_probe" "shampoo none" "shampoo diag_free" "shampoo kron_free" "shampoo kron_probe" "shampoo diag_probe" "muon none" "muon diag_probe" "muon kron_probe"; do
  set -- $arm
  run "t6d_${1}_${2}" uv run python probes/lm_marglik_closed_v2.py --optimizer $1 --curvature $2 --out probes/results/lm_marglik_closed_v2.jsonl
done
echo "QUEUE12 EMPTY $(date -u +%H:%M)"
