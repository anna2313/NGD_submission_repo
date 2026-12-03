#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run t6f_evidence_curve_d1 uv run python probes/lm_marglik_evidence_curve.py --fixed_log10_delta 1
run t6f_evidence_curve_d0 uv run python probes/lm_marglik_evidence_curve.py --fixed_log10_delta 0
echo "QUEUE15 EMPTY $(date -u +%H:%M)"
