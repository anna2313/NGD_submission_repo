#!/bin/bash
# Remaining LM Shampoo probes, one at a time after queue63 (each ~6 GB): X2 β2 0.999, X7 LM seed 1 (m = 512), seed 2.
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
FAILED=()
run() {
  name=$1; shift
  echo "START $name $(date -u +%H:%M)"
  "$@" > "logs/$name.log" 2>&1
  rc=$?
  echo "DONE $name exit=$rc $(date -u +%H:%M)"
  if [ $rc -ne 0 ]; then FAILED+=("$name|$*"); fi
}
run x2_shampoo_b0.999 uv run python probes/lm_shampoo_probe.py --beta2 0.999 --graft_beta2 0.999 --batches 512 32 --direct_K 64 --out probes/results/lm_shampoo_probe_x2.jsonl
run x7_lm_shampoo_s1_m512 uv run python probes/lm_shampoo_probe.py --seed 1 --batches 512 --out probes/results/lm_shampoo_probe_x7.jsonl
run x7_lm_shampoo_s2 uv run python probes/lm_shampoo_probe.py --seed 2 --out probes/results/lm_shampoo_probe_x7.jsonl
for entry in "${FAILED[@]}"; do
  name=${entry%%|*}; cmd=${entry#*|}
  echo "START ${name}_retry $(date -u +%H:%M)"
  eval "$cmd" > "logs/${name}_retry.log" 2>&1
  echo "DONE ${name}_retry exit=$? $(date -u +%H:%M)"
done
echo "QUEUE64 EMPTY $(date -u +%H:%M)"
