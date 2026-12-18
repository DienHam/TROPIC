# Task: train and evaluate seeds 1 and 2 of the RLSD, SDPO and SFT baselines

## Goal

Seed 0 of every baseline already exists. Produce **seeds 1 and 2** of three baselines on two models:

| | Qwen3-8B | Olmo-3-7B-Think |
|---|---|---|
| RLSD | seed 1, seed 2 | seed 1, seed 2 |
| SDPO | seed 1, seed 2 | seed 1, seed 2 |
| SFT  | seed 1, seed 2 | seed 1, seed 2 |

That is 12 training runs, each evaluated at steps 25, 50, 75 and 100 (48 evaluations).

## Hard rules

1. **Use the paper's configuration exactly (Table 10). Do not change any hyperparameter**, including
   batch size, learning rate, rollout sampling, steps, LoRA, evaluation settings. If something does not fit in
   memory or fails, stop and report; do not work around it by changing a setting.
2. **Do not commit or push anything** to any git repository: no results, no logs, no code changes.
3. Keep every evaluation result (eval_results.json, eval_generations.json, eval logs, summary tables) outside
   any repository, under `outputs/` of the working copy (git-ignored) and the summary folder below.
4. Only the seeds 1 and 2 listed above. Do not rerun seed 0 and do not run other methods.
5. The machine is shared: before starting a job, check with `nvidia-smi` that its GPUs are free; never kill
   processes you did not start.

## Environment (hercules, 8 x A100 40GB)

- Code: `git clone -b paper-release https://github.com/DienHam/TROPIC.git ~/tropic-qt60/TROPIC_release`
  and work in that folder.
- Training env: `conda activate tropic` (torch 2.14, transformers 5.16.1, peft 0.20.0, datasets 5.0.1).
- vLLM env (rollouts and evaluation, both models):
  `VLLM=/research/cbim/vast/qt60/miniconda3/envs/olmo-vllm/bin/vllm` (vLLM 0.18.0).
  Do **not** use the `tropic-vllm` env (vLLM 0.8.3 cannot load Olmo-3).
- Data and models come from the Hugging Face Hub (cached).
- GPUs 0-3 may be in use by another project of the user; check first.

## Configuration (paper, Table 10)

These are the values reported in the paper. The commands below already use them; do not change any.

| Parameter | Value |
|---|---|
| ***Training (all methods)*** | |
| Training problems | 29,434 (`siyanzhao/Openthoughts_math_30k_opsd`, `correct == True`) |
| Optimizer | AdamW (0.9, 0.999) |
| Learning rate | 5 x 10^-6, constant |
| Warmup / weight decay | 0 / 0.01 |
| Max gradient norm | 0.1 |
| Effective batch size | 32 |
| LoRA rank / alpha / dropout | 64 / 128 / 0 |
| LoRA target modules | q, k, v, o, gate, up, down |
| Precision | bf16 |
| ***On-policy distillation (RLSD, SDPO)*** | |
| Training steps | 100 |
| Max completion length | 1,024 |
| Temp. / top-p / top-k | 1.0 / 1.0 / -1 |
| Student / teacher mode | Thinking off / on |
| ***SFT (as reported by OPSD)*** | |
| SFT steps / max length | 100 / 16,000 |
| ***Evaluation*** | |
| Benchmarks | AIME 2025, AIME 2026, HMMT February 2025 (30 problems each) |
| Max new tokens | 38,912 |
| Thinking mode | Enabled |
| Temp. / top-p / top-k | 1.0 / 0.95 / -1 |
| Min-p / presence penalty | 0 / 0 |
| Samples per problem | 12 |
| Checkpoints (baselines) | 25, 50, 75, 100 |

Method-specific settings of RLSD and SDPO are not listed in Table 10; they are those of the methods' own papers
and reference code, already the defaults of `train.py`:
- RLSD and SDPO: 8 rollouts per problem x 4 problems = 32 rollouts per step (the effective batch size above).
- RLSD: token-weight clip 0.2, lambda 0.5 decayed linearly to 0 over the first 50 steps, teacher = copy of the
  policy refreshed every 20 steps, teacher context = problem + final answer.
- SDPO: generalized JSD with alpha 0.5 over the top-100 tokens plus a tail bucket (floor 1e-5), teacher = current
  policy prompted with a correct rollout of the same group; only failed rollouts are distilled.

## 1. RLSD and SDPO (repo code, unchanged)

One run uses 4 GPUs: one trains, three serve vLLM rollouts. Example on GPUs 4-7:

```bash
cd ~/tropic-qt60/TROPIC_release && conda activate tropic
for SEED in 1 2; do
  TRAIN_GPU=4 ROLLOUT_GPUS=5,6,7 SEED=$SEED VLLM=$VLLM bash scripts/train_rlsd_qwen3_8b.sh
done
```

Scripts: `scripts/train_{rlsd,sdpo}_{qwen3_8b,olmo3_7b_think}.sh`. Each run writes
`outputs/<method>_<model>_seed<k>/` with `checkpoint-{25,50,75,100}/`, `train_log.json` and `config.json`.
Use different `--vllm-port` ranges (edit nothing else) if two runs share the machine: call `train.py` directly
with the same arguments as the script plus `--vllm-port 8300` (second group), e.g.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --method sdpo --model olmo3-7b-think --seed 1 \
    --vllm-gpus 1,2,3 --vllm-executable "$VLLM" --vllm-port 8300 --output-dir outputs/sdpo_olmo3-7b-think_seed1
```

Run every job in the background so it survives logout (`nohup ... > outputs/<run>.train.out 2>&1 &`).

## 2. SFT (OPSD's official script, adapted only where Table 10 requires)

The repo has no SFT code. Use the official OPSD script:

```bash
git clone https://github.com/siyan-zhao/OPSD.git ~/tropic-qt60/OPSD_sft && cd ~/tropic-qt60/OPSD_sft
```

Make exactly these two changes to `sft_train.py`, nothing else:
1. Keep only correct reference solutions (Table 10: 29,434 problems). Right after
   `dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd")`, add
   `dataset["train"] = dataset["train"].filter(lambda r: bool(r["correct"]))`.
2. The script calls `wandb.init(entity="zsyucla", ...)`: run with `WANDB_MODE=disabled` (no code change needed).

Launch (4 GPUs, DDP, 4 x 1 x 8 = effective batch 32), for each model and seed:

```bash
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch --num_processes 4 --mixed_precision bf16 \
  sft_train.py \
  --model_name_or_path Qwen/Qwen3-8B \
  --seed 1 --output_dir ~/tropic-qt60/TROPIC_release/outputs/sft_qwen3-8b_seed1 \
  --max_steps 100 --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
  --learning_rate 5e-6 --lr_scheduler_type constant --warmup_ratio 0 --weight_decay 0.01 --max_grad_norm 0.1 \
  --bf16 --gradient_checkpointing \
  --use_peft --lora_r 64 --lora_alpha 128 --lora_dropout 0 \
  --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --max_length 16000 --save_strategy steps --save_steps 25 --logging_steps 1 --report_to none
```

- For Olmo use `--model_name_or_path allenai/Olmo-3-7B-Think` and output dir `sft_olmo3-7b-think_seed<k>`.
- Check flag names first with `python sft_train.py --help` (TRL versions differ, e.g. `max_length` vs
  `max_seq_length`); use the name that exists, same values.
- If it runs out of memory with DDP, use OPSD's `accelerate.yaml` (DeepSpeed ZeRO-2 with CPU offload) via
  `--config_file`, after setting `gradient_clip: 0.1` in a copy of that file; keep effective batch 32. Report
  if it still does not fit.
- Checkpoints land in `outputs/sft_<model>_seed<k>/checkpoint-{25,50,75,100}/` (LoRA adapters).

## 3. Evaluation (repo code, unchanged)

All four GPUs of a group serve vLLM replicas:

```bash
cd ~/tropic-qt60/TROPIC_release && conda activate tropic
for STEP in 25 50 75 100; do
  python evaluate.py --model qwen3-8b --checkpoint outputs/rlsd_qwen3-8b_seed1/checkpoint-$STEP \
      --vllm-gpus 4,5,6,7 --vllm-executable "$VLLM" --vllm-port 8200
done
```

(Call `evaluate.py` per checkpoint as above, not `scripts/evaluate.sh`, which would also evaluate the base
model. Use `--vllm-port 8600` on the second GPU group.) Use the same loop for every run directory (`sft_*`, `rlsd_*`, `sdpo_*`; model `qwen3-8b` or
`olmo3-7b-think`). Each checkpoint gets `eval_results.json` (avg@12, pass@12 per benchmark) and
`eval_generations.json`. A checkpoint takes about 7 h (Qwen3-8B) to 10 h (Olmo) on 4 A100s.

## 4. Order and GPU plan

Two groups of 4 GPUs (0-3 and 4-7, when free). Train first, then evaluate:
1. Qwen3-8B: RLSD seeds 1, 2; SDPO seeds 1, 2; SFT seeds 1, 2.
2. Olmo-3-7B-Think: the same six runs.
3. Evaluate checkpoints 25, 50, 75, 100 of each run, Qwen3-8B first.

Evaluation dominates the cost (48 x 7-10 h on a 4-GPU group); keep both groups busy at all times.

## 5. Deliverables

- Run directories under `~/tropic-qt60/TROPIC_release/outputs/` (never committed).
- A summary folder `~/tropic-qt60/baseline_seeds_results/` (outside any repository) with:
  - `scores.csv`: one row per (method, model, seed, step) with avg@12 and pass@12 of AIME25, AIME26, HMMT25
    and their average, read from the `eval_results.json` files;
  - `status.md`: for every run, start and end time, GPUs used, and any error with its log excerpt.
- Do not compute or report anything else, and do not push anything.
