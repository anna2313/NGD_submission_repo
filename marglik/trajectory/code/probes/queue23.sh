#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/lm_marglik_closed_v5.jsonl
for arm in "diag_free 2" "diag_probe 2" "diag_mc 1" "diag_mc 2"; do
  set -- $arm
  run "t6g_seed_adam_${1}_s${2}" uv run python probes/lm_marglik_closed_v5.py --optimizer adam --curvature $1 --seed $2 --tag seed$2 --out $OUT
done
for s in 1 2; do
  run t6g_seed_adam_fixed3_s$s uv run python probes/lm_marglik_closed_v5.py --optimizer adam --curvature fixed --fixed_log10_delta 3 --seed $s --tag fixed3_seed$s --out $OUT
done
echo "QUEUE23 EMPTY $(date -u +%H:%M)"
