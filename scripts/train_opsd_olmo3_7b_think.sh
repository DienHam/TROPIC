#!/bin/bash
# OPSD baseline on Olmo-3-7B-Think (Table 2).
# GPU 0 trains; GPUs 1-3 serve the vLLM replicas that generate the rollouts. All other settings are the
# defaults of train.py (paper, Table 10). Seeds 1 and 2: SEED=1 bash scripts/train_opsd_olmo3_7b_think.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${SEED:-0}
CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-0} python train.py \
    --method opsd --model olmo3-7b-think --seed "$SEED" \
    --vllm-gpus ${ROLLOUT_GPUS:-1,2,3} --vllm-executable "${VLLM:-vllm}" \
    --output-dir outputs/opsd_olmo3-7b-think_seed$SEED
