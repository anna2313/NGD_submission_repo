#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run g1b_evidence_curve_d3 uv run --with transformers python probes/gpt2_evidence_curve.py --fixed_log10_delta 3 --probe_n 512 --out probes/results/gpt2_evidence_curve.jsonl
echo "QUEUE49 EMPTY $(date -u +%H:%M)"
