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
# LM lane D2: X5 closed loop with the time-scale condition violated, X10 enwik8 replication.
L4="uv run python probes/lm_marglik_closed_v4.py --optimizer adam --lr 1e-3"
O5=probes/results/lm_marglik_closed_x5.jsonl
for s in 0 1; do for c in diag_free diag_probe; do run x5_b0999_${c}_s$s $L4 --beta2 0.999 --curvature $c --seed $s --tag x5_b0.999 --out $O5; done; done
for c in diag_free diag_probe; do run x5_b095_${c}_s0 $L4 --beta2 0.95 --curvature $c --seed 0 --tag x5_b0.95 --out $O5; done
for b in 0.999 0.95; do run x5_b${b}_fixed3 $L4 --beta2 $b --curvature fixed --fixed_log10_delta 3 --tag x5_b$b --out $O5; done
for b in 0.95 0.999; do run x10_enwik8_collapse_b$b uv run python probes/lm_marglik.py --dataset enwik8 --batches 32 128 512 --beta2s $b --schedules constant --out probes/results/lm_marglik_enwik8.jsonl; done
run x10_enwik8_shampoo uv run python probes/lm_shampoo_probe.py --dataset enwik8 --out probes/results/lm_shampoo_probe_enwik8.jsonl
LE="uv run python probes/lm_marglik_closed_v4.py --dataset enwik8 --optimizer adam"
OE=probes/results/lm_marglik_closed_enwik8.jsonl
for c in none diag_free diag_probe; do run x10_enwik8_loop_$c $LE --curvature $c --tag enwik8 --out $OE; done
for d in 2.5 3 3.5; do run x10_enwik8_loop_fixed$d $LE --curvature fixed --fixed_log10_delta $d --tag enwik8 --out $OE; done
retry_failed
echo "QUEUE63 EMPTY $(date -u +%H:%M)"
