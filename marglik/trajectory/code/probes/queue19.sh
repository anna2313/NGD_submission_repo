#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
until [ -d data/cifar-10-batches-py ]; do echo "QUEUE19 waiting for CIFAR-10 data $(date -u +%H:%M)"; sleep 120; done
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run c1_cifar_noise_scale uv run ngd-run-sweep --plan language_model_experiments/plans/c1_cifar_noise_scale.json --device cuda
echo "QUEUE19 EMPTY $(date -u +%H:%M)"
