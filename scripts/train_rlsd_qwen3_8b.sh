#!/bin/bash
# RLSD baseline on Qwen3-8B (Table 2).
# GPU 0 trains; GPUs 1-3 serve the vLLM replicas that generate the rollouts. All other settings are the
# defaults of train.py (paper, Table 10). Seeds 1 and 2: SEED=1 bash scripts/train_rlsd_qwen3_8b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${SEED:-0}
CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-0} python train.py \
    --method rlsd --model qwen3-8b --seed "$SEED" \
    --vllm-gpus ${ROLLOUT_GPUS:-1,2,3} --vllm-executable "${VLLM:-vllm}" \
    --output-dir outputs/rlsd_qwen3-8b_seed$SEED
