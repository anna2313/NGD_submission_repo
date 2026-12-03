#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
FAILED=()
run() {
  name=$1; shift
  echo "START $name $(date -u +%H:%M)"
  "$@" > "logs/$name.log" 2>&1
  rc=$?
  echo "DONE $name exit=$rc $(date -u +%H:%M)"
  if [ $rc -ne 0 ]; then FAILED+=("$name|$*"); fi
}
retry_failed() {
  for entry in "${FAILED[@]}"; do
    name=${entry%%|*}; cmd=${entry#*|}
    echo "START ${name}_retry $(date -u +%H:%M)"
    eval "$cmd" > "logs/${name}_retry.log" 2>&1
    echo "DONE ${name}_retry exit=$? $(date -u +%H:%M)"
  done
}
# LM lane D1: X2 β2 0.99 / 0.999 (grafting Adam 0.999), X7 LM Shampoo seeds (s1: m = 512 only; m = 32 saved earlier).
for b in 0.99 0.999; do
  run x2_shampoo_b$b uv run python probes/lm_shampoo_probe.py --beta2 $b --graft_beta2 0.999 --batches 512 32 --direct_K 64 --out probes/results/lm_shampoo_probe_x2.jsonl
done
run x7_lm_shampoo_s1_m512 uv run python probes/lm_shampoo_probe.py --seed 1 --batches 512 --out probes/results/lm_shampoo_probe_x7.jsonl
run x7_lm_shampoo_s2 uv run python probes/lm_shampoo_probe.py --seed 2 --out probes/results/lm_shampoo_probe_x7.jsonl
retry_failed
echo "QUEUE62 EMPTY $(date -u +%H:%M)"
