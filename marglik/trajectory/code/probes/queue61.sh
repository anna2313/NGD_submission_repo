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
# After queue56 (GPT-2 Shampoo seeds) ends: the 38M m = 128 Shampoo rerun alone, then the two LM lanes in parallel.
for pid in "$@"; do while kill -0 "$pid" 2>/dev/null; do sleep 60; done; done
run x7_big_shampoo_s1_m128 uv run python probes/lm_shampoo_probe.py --n_layers 12 --n_heads 8 --d_model 512 --batches 128 --chunk 2 --probe_n 2048 --direct_K 64 --seed 1 --out probes/results/lm_shampoo_probe_big_x7.jsonl
retry_failed
setsid nohup bash probes/queue62.sh >> logs/queue.log 2>&1 < /dev/null &
setsid nohup bash probes/queue63.sh >> logs/queue.log 2>&1 < /dev/null &
echo "QUEUE61 EMPTY (launched queue62, queue63) $(date -u +%H:%M)"
