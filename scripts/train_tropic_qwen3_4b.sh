#!/bin/bash
# TROPIC on Qwen3-4B (ablations, Section 4.3).
# GPU 0 trains; GPUs 1-3 serve the vLLM replicas that generate the rollouts. All other settings are the
# defaults of train.py (paper, Table 10). Seeds 1 and 2: SEED=1 bash scripts/train_tropic_qwen3_4b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${SEED:-0}
CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-0} python train.py \
    --method tropic --model qwen3-4b --seed "$SEED" \
    --vllm-gpus ${ROLLOUT_GPUS:-1,2,3} --vllm-executable "${VLLM:-vllm}" \
    --output-dir outputs/tropic_qwen3-4b_seed$SEED
