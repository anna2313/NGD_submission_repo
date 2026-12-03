#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
# C4 seeds
OUT=probes/results/cifar_marglik_closed_c45.jsonl
for s in 1 2; do for mdl in ln fixup; do for c in diag_probe kron_probe kfac_probe; do
  run c4_${mdl}_${c}_s$s uv run python probes/cifar_marglik_closed.py --model $mdl --curvature $c --seed $s --tag seed$s --out $OUT
done; done; done
# S1: 38M-parameter byte LM, collapse (lm_marglik.py checkpoints) and Shampoo direction
run s1_big_lm_collapse uv run python probes/lm_marglik.py --n_layers 12 --n_heads 8 --d_model 512 --batches 32 64 128 --chunk 4 --probe_n 2048 --out probes/results/lm_marglik_big.jsonl
run s1_big_lm_shampoo uv run python probes/lm_shampoo_probe.py --n_layers 12 --n_heads 8 --d_model 512 --batches 32 128 --chunk 4 --probe_n 2048 --direct_K 64 --out probes/results/lm_shampoo_probe_big.jsonl
# T6g Shampoo/Muon seeds on the LM closed loop
OUT2=probes/results/lm_marglik_closed_v4.jsonl
for s in 1 2; do
  run t6g_seed_shampoo_kron_free_s$s uv run python probes/lm_marglik_closed_v4.py --optimizer shampoo --curvature kron_free --seed $s --tag seed$s --out $OUT2
  run t6g_seed_shampoo_kron_probe_s$s uv run python probes/lm_marglik_closed_v4.py --optimizer shampoo --curvature kron_probe --seed $s --tag seed$s --out $OUT2
  run t6g_seed_muon_kron_probe_s$s uv run python probes/lm_marglik_closed_v4.py --optimizer muon --curvature kron_probe --seed $s --tag seed$s --out $OUT2
done
echo "QUEUE31 EMPTY $(date -u +%H:%M)"
