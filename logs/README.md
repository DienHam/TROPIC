# Training logs

Per-step training logs of TROPIC and OPSD runs (one record per optimizer step). They contain training
quantities only; evaluation results are not included.

| File | Model | Method | Seed | Steps |
|---|---|---|---|---|
| `qwen3-8b/tropic_seed0_train_log.json` | Qwen3-8B | TROPIC | 0 | 100 |
| `qwen3-8b/tropic_seed1_train_log.json` | Qwen3-8B | TROPIC | 1 | 40 |
| `qwen3-8b/tropic_seed2_train_log.json` | Qwen3-8B | TROPIC | 2 | 40 |
| `qwen3-8b/opsd_seed0_train_log.json` | Qwen3-8B | OPSD | 0 | 100 |
| `qwen3-8b/opsd_seed1_train_log.json` | Qwen3-8B | OPSD | 1 | 100 |
| `qwen3-8b/opsd_seed2_train_log.json` | Qwen3-8B | OPSD | 2 | 100 |
| `qwen3-4b/tropic_seed0_train_log.csv` | Qwen3-4B | TROPIC | 0 | 100 |
| `olmo3-7b-think/tropic_seed1_train_log.json` | Olmo-3-7B-Think | TROPIC | 1 | 100 |

## Fields

| Field | Meaning |
|---|---|
| `step` | optimizer step, counted from 0 |
| `loss` | mean training loss over the rollouts of the step |
| `kl_student_old_drift` | KL(pi_new ‖ pi_old) after the update, over the full vocabulary, on the last rollout of the step |
| `mean_s` | mean projection step s_t of Eq. (6) over the positions of the step (TROPIC) |
| `G_k` | privileged gap: mean total variation between the rollout policy and the debiased teacher (TROPIC) |
| `grad_norm` | gradient norm before clipping |
| `rollout_tokens`, `mean_rollout_len` | generated tokens in the step, and per rollout |
| `rollout_truncated_frac` | fraction of rollouts that reached the 1,024-token limit |
| `rollouts_total`, `rollout_tokens_total` | cumulative rollouts and generated tokens |
| `teacher_forwards`, `teacher_forwards_total` | teacher passes in the step (TROPIC: two per rollout, OPSD: one), and cumulative |
| `student_updates_total` | cumulative optimizer steps |
| `elapsed_sec`, `avg_sec_per_step`, `eta_min` | wall-clock time of the step, running mean, estimated time left |
| `tag` | run name |

`tropic/` and `train.py` write the same fields (`train_log.json` in each run directory).
