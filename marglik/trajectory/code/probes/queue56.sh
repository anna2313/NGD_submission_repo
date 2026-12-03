#!/bin/bash
# Lane A (large memory, sequential): X1 GPT-2 closed-loop seeds, X8 GPT-2 Muon seeds, X3 38M beta2 sweep, X7 38M seed, X8 GPT-2 Shampoo seeds.
export PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
G2="uv run --with transformers python probes/gpt2_marglik_closed.py"
O1=probes/results/gpt2_marglik_closed_x1.jsonl
run x1_fixed_3.5_s0 $G2 --curvature fixed --fixed_log10_delta 3.5 --seed 0 --out $O1
for s in 1 2; do
  run x1_none_s$s $G2 --curvature none --seed $s --out $O1
  for d in 3 3.5 4; do run x1_fixed_${d}_s$s $G2 --curvature fixed --fixed_log10_delta $d --seed $s --out $O1; done
  run x1_diag_free_s$s $G2 --curvature diag_free --seed $s --out $O1
  run x1_diag_probe_s$s $G2 --curvature diag_probe --seed $s --out $O1
done
O8=probes/results/gpt2_marglik_closed.jsonl
for s in 1 2; do
  run x8g_muon_fixed_1000_s$s $G2 --optimizer muon --curvature adamw_fixed --fixed_lambda 1000 --seed $s --out $O8
  run x8g_muon_adamw_free_s$s $G2 --optimizer muon --curvature adamw_free --seed $s --out $O8
  run x8g_muon_adamw_probe_s$s $G2 --optimizer muon --curvature adamw_probe --seed $s --out $O8
done
for b in 0.9 0.98 0.99 0.995; do
  run x3_big_b$b uv run python probes/lm_marglik.py --n_layers 12 --n_heads 8 --d_model 512 --batches 32 64 128 --chunk 4 --probe_n 2048 --beta2s $b --schedules constant --out probes/results/lm_marglik_big_x3.jsonl
done
run x7_big_shampoo_s1 uv run python probes/lm_shampoo_probe.py --n_layers 12 --n_heads 8 --d_model 512 --batches 32 128 --chunk 4 --probe_n 2048 --direct_K 64 --seed 1 --out probes/results/lm_shampoo_probe_big_x7.jsonl
for s in 1 2; do
  run x8g_shampoo_fixed_1000_s$s $G2 --optimizer shampoo --curvature adamw_fixed --fixed_lambda 1000 --seed $s --out $O8
  run x8g_shampoo_adamw_free_s$s $G2 --optimizer shampoo --curvature adamw_free --seed $s --out $O8
  run x8g_shampoo_adamw_probe_s$s $G2 --optimizer shampoo --curvature adamw_probe --seed $s --out $O8
done
echo "QUEUE56 EMPTY $(date -u +%H:%M)"
