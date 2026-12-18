# TROPIC: Trust Regions on the Target for On-Policy Self-Distillation from Privileged Context

## Overview

On-policy self-distillation lets a model teach itself: a frozen copy that reads the reference solution supervises
every token of the model's own rollouts, without a verifier or a larger teacher. **TROPIC** changes the target this
teacher provides, at every position of a rollout:

1. **Debiased teacher** (Eq. 4). The frozen model is queried twice, with and without the problem, and the
   reference-only prediction is discounted in logit space: `pi^G = softmax(z^T - alpha * z^R)`.
2. **Trust region on the target** (Eqs. 5-6). The debiased teacher is projected onto a KL ball of radius `epsilon`
   around the policy that sampled the rollout. The projection has a closed form, a geometric interpolation
   `pi^eps ∝ (pi^G)^s (pi^old)^(1-s)`, whose step `s` is found by bisection; every token keeps its signal.
3. **Skewed reverse KL** (Eqs. 7-8). The student is trained toward this fixed target with
   `KL(p || beta p + (1 - beta) q)`, which bounds the loss of each position by `log(1/beta)`.

The target is computed over the 64 most likely tokens of the current policy plus one bucket for the remaining mass.

The repository also contains the three on-policy baselines of the paper, trained with the same data, rollouts and
budget: OPSD (frozen privileged teacher, clipped forward KL), RLSD (verifier reward, reweighted per token by the
teacher) and SDPO (moving self-teacher that reads a correct rollout of the same group).

## Repository structure

```
├── train.py                 # training entry point: TROPIC, OPSD, RLSD or SDPO
├── evaluate.py              # evaluation entry point (vLLM): avg@12 / pass@12
├── tropic/
│   ├── primitives.py        # debiasing, KL-ball projection, bisection, skewed reverse KL, top-K support
│   ├── loss.py              # the TROPIC objective
│   ├── opsd.py              # OPSD loss (baseline)
│   ├── rlsd.py              # RLSD loss, teacher context and teacher refresh (baseline)
│   ├── sdpo.py              # SDPO loss and self-teacher context (baseline)
│   ├── model.py             # student / frozen teacher / pi^old passes of one LoRA model
│   ├── data.py              # training data and the student, teacher and reference-only contexts
│   ├── verifier_data.py     # the same data with final answers (RLSD, SDPO)
│   ├── chat_prompt.py       # prompt rendering for RLSD and SDPO
│   ├── evaluation.py        # benchmarks and grading (Math-Verify)
│   ├── rollout.py           # rollout sampling with transformers
│   ├── group_rollout.py     # a group of rollouts per prompt (RLSD, SDPO)
│   └── vllm_client.py       # rollout and evaluation sampling with vLLM replicas
├── scripts/
│   ├── train_tropic_qwen3_8b.sh
│   ├── train_tropic_olmo3_7b_think.sh
│   ├── train_tropic_qwen3_4b.sh
│   ├── train_opsd_qwen3_8b.sh
│   ├── train_opsd_olmo3_7b_think.sh
│   ├── train_rlsd_qwen3_8b.sh
│   ├── train_rlsd_olmo3_7b_think.sh
│   ├── train_sdpo_qwen3_8b.sh
│   ├── train_sdpo_olmo3_7b_think.sh
│   └── evaluate.sh
├── logs/                    # per-step training logs of TROPIC and OPSD runs (see logs/README.md)
└── tests/                   # unit tests of the core package
```

## Installation

Training and vLLM run in two environments, because vLLM pins its own PyTorch and Transformers.

```bash
# training
conda create -n tropic python=3.11 -y && conda activate tropic
pip install -r requirements.txt

# vLLM server for rollouts and evaluation
conda create -n tropic-vllm python=3.11 -y
conda run -n tropic-vllm pip install -r requirements-vllm.txt
export VLLM=$(conda run -n tropic-vllm which vllm)   # used by the scripts below
```

vLLM 0.18.0 serves all three models, Qwen3 and Olmo-3; older releases such as 0.8.3 cannot load Olmo-3.

## Data

Training uses the mathematics subset of OpenThoughts released with OPSD
([`siyanzhao/Openthoughts_math_30k_opsd`](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd)),
keeping the 29,434 problems whose reference solution is marked correct. Evaluation uses AIME 2025, AIME 2026 and
HMMT February 2025 (30 problems each). All are downloaded from the Hugging Face Hub; to use local copies, set
`TROPIC_TRAIN_DATA_PATH` (training set) and `TROPIC_EVAL_DATA_DIR` (one sub-folder per benchmark:
`aime25`, `aime26`, `hmmt25`).

## Training

Each script trains on GPU 0 and generates rollouts with vLLM replicas on GPUs 1-3:

```bash
bash scripts/train_tropic_qwen3_8b.sh            # TROPIC, Qwen3-8B, seed 0
SEED=1 bash scripts/train_tropic_qwen3_8b.sh     # other seeds
bash scripts/train_tropic_olmo3_7b_think.sh      # TROPIC, Olmo-3-7B-Think
bash scripts/train_tropic_qwen3_4b.sh            # TROPIC, Qwen3-4B (ablation model)
bash scripts/train_opsd_qwen3_8b.sh              # OPSD baseline
bash scripts/train_opsd_olmo3_7b_think.sh
bash scripts/train_rlsd_qwen3_8b.sh               # RLSD baseline
bash scripts/train_rlsd_olmo3_7b_think.sh
bash scripts/train_sdpo_qwen3_8b.sh               # SDPO baseline
bash scripts/train_sdpo_olmo3_7b_think.sh
```

`TRAIN_GPU` and `ROLLOUT_GPUS` change the GPUs. Or call `train.py` directly; every default is the configuration
of the paper:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --method tropic --model qwen3-8b --vllm-gpus 1,2,3
python train.py --help
```

A run writes `outputs/<method>_<model>_seed<seed>/`: the LoRA checkpoints `checkpoint-<step>/` (TROPIC: steps
10, 15, 20, 25, 40, 50, 75, 100; baselines: 25, 50, 75, 100), `config.json`, and `train_log.json` with one record
per step (loss, rollout length and truncation, generated tokens and teacher passes; for TROPIC also the mean
projection step `mean_s`, the privileged gap `G_k` and the KL between the student after and before the update;
for RLSD and SDPO the fraction of correct rollouts).

## Evaluation

```bash
# base model and the evaluated checkpoints of TROPIC (all four GPUs serve vLLM replicas)
bash scripts/evaluate.sh qwen3-8b outputs/tropic_qwen3-8b_seed0 10 15 20 25 40
bash scripts/evaluate.sh qwen3-8b outputs/opsd_qwen3-8b_seed0 25 50 75 100    # also RLSD and SDPO runs

# a single checkpoint
python evaluate.py --model qwen3-8b --checkpoint outputs/tropic_qwen3-8b_seed0/checkpoint-20 --vllm-gpus 0,1,2,3
```

Scores are written to `eval_results.json` next to the checkpoint, and all responses to `eval_generations.json`.
Following OPSD, a run is evaluated at several checkpoints and the best score per benchmark is reported.

## Configuration

| | Value |
|---|---|
| Optimizer / learning rate | AdamW (0.9, 0.999), 5e-6 constant, no warmup, weight decay 0.01 |
| Effective batch size / training steps | 32 rollouts per update / 100 |
| Max gradient norm | 0.1 |
| LoRA rank / alpha / dropout | 64 / 128 / 0, on q, k, v, o, gate, up, down |
| Precision | bf16 |
| Rollouts | 1 per problem, at most 1,024 tokens, temperature 1.0, top-p 1.0, top-k -1 |
| Student / teacher mode | thinking off / on; teacher = frozen initial model |
| TROPIC | epsilon = 0.1, beta = 0.1, alpha = 0.25, top-K = 64, tail-mass floor 1e-5, 60 bisection steps, 1 update per batch |
| OPSD | forward KL over the full vocabulary, temperature 1.1, per-entry clip 0.06; frozen initial teacher |
| RLSD | 8 rollouts x 4 problems per step, group-relative advantage, weight clip 0.2, lambda 0.5 decayed to 0 over 50 steps, teacher = copy of the policy refreshed every 20 steps, reads the final answer |
| SDPO | 8 rollouts x 4 problems per step, failed rollouts distilled toward the policy prompted with a correct rollout of the group, generalized JSD (alpha 0.5) over the top-100 tokens plus a tail bucket |
| Evaluation | thinking mode, 38,912 new tokens, temperature 1.0, top-p 0.95, top-k -1, min-p 0, 12 samples per problem |
| Evaluated checkpoints | TROPIC: 10, 15, 20, 25, 40; baselines and ablations: 25, 50, 75, 100 |

## Tests

```bash
python -m pytest tests
```

## Acknowledgements

The prompts, the training data and the OPSD baseline follow [OPSD](https://github.com/siyan-zhao/OPSD)
(Zhao et al., 2026); the RLSD baseline follows Self-Distilled RLVR (Yang et al., 2026) and the SDPO baseline
[SDPO](https://github.com/lasgroup/SDPO) (Hubotter et al., 2026).
