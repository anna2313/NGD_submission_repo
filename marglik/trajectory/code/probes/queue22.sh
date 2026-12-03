#!/bin/bash
export PATH=$HOME/.local/bin:$PATH
cd ~/NGD || exit 1
run() { name=$1; shift; echo "START $name $(date -u +%H:%M)"; "$@" > "logs/$name.log" 2>&1; echo "DONE $name exit=$? $(date -u +%H:%M)"; }
run c1b_cifar_probe2048 uv run ngd-run-sweep --plan language_model_experiments/plans/c1b_cifar_probe2048.json --device cuda
echo "QUEUE22 EMPTY $(date -u +%H:%M)"
