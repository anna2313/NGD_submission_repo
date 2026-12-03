#!/bin/bash
# Sequential GPU queue on alex-pc. Each job logs to logs/<name>.log; this file logs START/DONE lines.
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run s2_lr_decay uv run python probes/lm_lr_decay.py --out probes/results/lm_lr_decay.jsonl
run s1c_1024 uv run python probes/lm_time_avg_target.py --batches 1024 --out probes/results/lm_time_avg_target.jsonl
run s3_noise_scale uv run ngd-run-sweep --plan language_model_experiments/plans/lm_wt103_noise_scale.json --workers 1 --device cuda
echo "QUEUE EMPTY $(date -u +%H:%M)"
