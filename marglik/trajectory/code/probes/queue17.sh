#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/lm_marglik_closed_v5.jsonl
run t6h_adam_diag_free_data uv run python probes/lm_marglik_closed_v5.py --optimizer adam --curvature diag_free_data --out $OUT
run t6h_adam_diag_free_data_s1 uv run python probes/lm_marglik_closed_v5.py --optimizer adam --curvature diag_free_data --seed 1 --tag seed1 --out $OUT
run t6h_adam_diag_probe_s1 uv run python probes/lm_marglik_closed_v5.py --optimizer adam --curvature diag_probe --seed 1 --tag seed1 --out $OUT
run t6h_adam_diag_free_s1 uv run python probes/lm_marglik_closed_v5.py --optimizer adam --curvature diag_free --seed 1 --tag seed1 --out $OUT
echo "QUEUE17 EMPTY $(date -u +%H:%M)"
