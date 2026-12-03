#!/bin/bash
# Lane B, second requeue: only the probe-free two-task grid next to the 38M block (9.4 GB at its probes);
# everything else after it. Failed runs are retried once at the end.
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
# X9 two-task fixed2 grid seeds
for s in 1 2; do for d in 0 1 2; do for b in 0 1 2 3 4; do
  run x9_fixed2_d${d}_db${b}_s$s uv run python probes/cifar_multitask_marglik.py --arm fixed2 --fixed_log10_delta $d --fixed_log10_delta_b $b --seed $s --out probes/results/cifar_multitask_marglik.jsonl
done; done; done
# wait for the 38M block of queue56 (8 GB) to finish before the LM runs
until grep -q "DONE x7_big_shampoo_s1" logs/queue.log; do sleep 120; done
echo "QUEUE57C PHASE2 $(date -u +%H:%M)"
# X4 evidence curves on all three convnets
EV="uv run python probes/cifar_marglik_evidence_curve.py --kron --kfac"
O4=probes/results/cifar_marglik_evidence_curve_x4.jsonl
for s in 2; do run x4_plain_s$s $EV --model plain --fixed_log10_delta 1 --seed $s --out $O4; done
run x4_ln_s0 $EV --model ln --fixed_log10_delta 2 --seed 0 --out $O4
run x4_fixup_s0 $EV --model fixup --fixed_log10_delta 1 --seed 0 --out $O4
# X6 convnet Kronecker loop at more data
CC="uv run python probes/cifar_marglik_closed.py"
O6=probes/results/cifar_marglik_closed_x6.jsonl
for s in 1 2; do
  run x6_n16384_kron_probe_s$s $CC --n_train 16384 --curvature kron_probe --seed $s --tag x6 --out $O6
  run x6_n16384_fixed1_s$s $CC --n_train 16384 --curvature fixed --fixed_log10_delta 1 --seed $s --tag x6 --out $O6
done
run x6_n16384_kfac_mc_s0 $CC --n_train 16384 --curvature kfac_mc --tag x6 --out $O6
run x6_n45000_none $CC --n_train 45000 --curvature none --tag x6 --out $O6
for d in 0 0.5 1 1.5 2; do run x6_n45000_fixed${d}_s0 $CC --n_train 45000 --curvature fixed --fixed_log10_delta $d --tag x6 --out $O6; done
for c in diag_probe kron_probe kfac_mc; do run x6_n45000_${c}_s0 $CC --n_train 45000 --curvature $c --tag x6 --out $O6; done
for s in 1 2; do
  run x6_n45000_kron_probe_s$s $CC --n_train 45000 --curvature kron_probe --seed $s --tag x6 --out $O6
  for d in 0.5 1; do run x6_n45000_fixed${d}_s$s $CC --n_train 45000 --curvature fixed --fixed_log10_delta $d --seed $s --tag x6 --out $O6; done
done
# X7 convnet seeds
for s in 1 2; do run x7_cifar_shampoo_s$s uv run python probes/cifar_shampoo_probe.py --seed $s --out probes/results/cifar_shampoo_probe_x7.jsonl; done
# X8 convnet decoupled-decay seeds
CA="uv run python probes/cifar_marglik_adamw.py --model plain"
O8=probes/results/cifar_marglik_adamw.jsonl
for s in 1 2; do
  run x8c_shampoo_fixed_3_s$s $CA --optimizer shampoo --arm fixed --fixed_lambda 3 --seed $s --out $O8
  run x8c_shampoo_adamw_free_s$s $CA --optimizer shampoo --arm adamw_free --seed $s --out $O8
  run x8c_shampoo_adamw_probe_s$s $CA --optimizer shampoo --arm adamw_probe --chunk 16 --seed $s --out $O8
  run x8c_muon_fixed_1_s$s $CA --optimizer muon --arm fixed --fixed_lambda 1 --seed $s --out $O8
  run x8c_muon_adamw_free_s$s $CA --optimizer muon --arm adamw_free --seed $s --out $O8
  run x8c_muon_adamw_probe_s$s $CA --optimizer muon --arm adamw_probe --chunk 16 --seed $s --out $O8
done
# X2 Shampoo factor-window sweep (grafting Adam fixed at beta2 0.999)
for b in 0.99 0.999; do  # 0, 0.5, 0.9 completed in queue57
  run x2_shampoo_b$b uv run python probes/lm_shampoo_probe.py --beta2 $b --graft_beta2 0.999 --batches 512 32 --direct_K 64 --out probes/results/lm_shampoo_probe_x2.jsonl
done
# X7 Shampoo direction seeds (4-layer LM, convnet)
for s in 1 2; do run x7_lm_shampoo_s$s uv run python probes/lm_shampoo_probe.py --seed $s --out probes/results/lm_shampoo_probe_x7.jsonl; done
# X5 closed loop with the time-scale condition violated (lr 1e-3)
L4="uv run python probes/lm_marglik_closed_v4.py --optimizer adam --lr 1e-3"
O5=probes/results/lm_marglik_closed_x5.jsonl
for s in 0 1; do for c in diag_free diag_probe; do run x5_b0999_${c}_s$s $L4 --beta2 0.999 --curvature $c --seed $s --tag x5_b0.999 --out $O5; done; done
for c in diag_free diag_probe; do run x5_b095_${c}_s0 $L4 --beta2 0.95 --curvature $c --seed 0 --tag x5_b0.95 --out $O5; done
for b in 0.999 0.95; do run x5_b${b}_fixed3 $L4 --beta2 $b --curvature fixed --fixed_log10_delta 3 --tag x5_b$b --out $O5; done
# X10 enwik8 replication
for b in 0.95 0.999; do run x10_enwik8_collapse_b$b uv run python probes/lm_marglik.py --dataset enwik8 --batches 32 128 512 --beta2s $b --schedules constant --out probes/results/lm_marglik_enwik8.jsonl; done
run x10_enwik8_shampoo uv run python probes/lm_shampoo_probe.py --dataset enwik8 --out probes/results/lm_shampoo_probe_enwik8.jsonl
LE="uv run python probes/lm_marglik_closed_v4.py --dataset enwik8 --optimizer adam"
OE=probes/results/lm_marglik_closed_enwik8.jsonl
for c in none diag_free diag_probe; do run x10_enwik8_loop_$c $LE --curvature $c --tag enwik8 --out $OE; done
for d in 2.5 3 3.5; do run x10_enwik8_loop_fixed$d $LE --curvature fixed --fixed_log10_delta $d --tag enwik8 --out $OE; done
# retry every failed run once
for entry in "${FAILED[@]}"; do
  name=${entry%%|*}; cmd=${entry#*|}
  echo "START ${name}_retry $(date -u +%H:%M)"
  eval "$cmd" > "logs/${name}_retry.log" 2>&1
  echo "DONE ${name}_retry exit=$? $(date -u +%H:%M)"
done
echo "QUEUE57C EMPTY $(date -u +%H:%M)"
