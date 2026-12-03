#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
OUT=probes/results/lm_marglik_closed_v3.jsonl
run t6e_adam_diag_mc uv run python probes/lm_marglik_closed_v3.py --optimizer adam --curvature diag_mc --out $OUT
run t6e_adam_kron_mc uv run python probes/lm_marglik_closed_v3.py --optimizer adam --curvature kron_mc --out $OUT
run t6e_adam_diag_probe_hlr001 uv run python probes/lm_marglik_closed_v3.py --optimizer adam --curvature diag_probe --hyper_lr 0.01 --tag hlr0.01 --out $OUT
run t6e_adam_diag_free_hlr001 uv run python probes/lm_marglik_closed_v3.py --optimizer adam --curvature diag_free --hyper_lr 0.01 --tag hlr0.01 --out $OUT
for d in 0 1 2 3 4; do
  run t6e_adam_fixed_$d uv run python probes/lm_marglik_closed_v3.py --optimizer adam --curvature fixed --fixed_log10_delta $d --tag fixed$d --out $OUT
done
echo "QUEUE14 EMPTY $(date -u +%H:%M)"
