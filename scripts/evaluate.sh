#!/bin/bash
# Evaluate the base model and the saved checkpoints of a run (any method): avg@12 on AIME25, AIME26 and HMMT25 (Table 10).
#   bash scripts/evaluate.sh <model> <run dir> [steps...]
#   bash scripts/evaluate.sh qwen3-8b outputs/tropic_qwen3-8b_seed0 10 15 20 25 40
# TROPIC is evaluated at steps 10, 15, 20, 25, 40 and the baselines at 25, 50, 75, 100.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1; RUN=$2; shift 2
STEPS=${*:-10 15 20 25 40}
GPUS=${EVAL_GPUS:-0,1,2,3}
[ -f "outputs/base_${MODEL}/eval_results.json" ] || \
    python evaluate.py --model "$MODEL" --vllm-gpus "$GPUS" --vllm-executable "${VLLM:-vllm}"
for step in $STEPS; do
    python evaluate.py --model "$MODEL" --checkpoint "$RUN/checkpoint-$step" \
        --vllm-gpus "$GPUS" --vllm-executable "${VLLM:-vllm}"
done
