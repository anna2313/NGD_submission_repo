#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run c3b_evidence_curve_d1 uv run python probes/cifar_marglik_evidence_curve.py --fixed_log10_delta 1
run c3b_evidence_curve_d2 uv run python probes/cifar_marglik_evidence_curve.py --fixed_log10_delta 2
echo "QUEUE25 EMPTY $(date -u +%H:%M)"
