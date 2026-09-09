"""Full-fidelity TROPIC-P vs OPSD run, as a plain terminal script (no Jupyter).

Mirrors notebooks/TROPIC_vs_OPSD.ipynb's DRY_RUN=False branch exactly (same
CONFIG, same train_run/evaluate_model logic - see scripts/build_notebook.py
for the notebook-generating source of truth; keep both in sync), but as a
single script meant to be run under `tmux`/`screen`/`nohup` on a remote GPU
server over SSH, since a run at this scale (100 training steps + 30 problems
x 12 samples x 3 benchmarks x up to 38912 tokens, PER model) takes hours and
must survive an SSH disconnect.

Usage - SEQUENTIAL, 4-GPU tensor-parallel eval (matches OPSD's own
eval/run_eval.sh --tensor_parallel_size 4 exactly). Only one of these can run
at a time since each claims all 4 GPUs for its eval phase (training itself
only uses the first one, cuda:0 - the other 3 sit idle until eval starts):
    tmux new -s run1
    conda activate tropic
    CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=. python scripts/run_full_experiment.py \\
        --loss_kind tropic_p --seed 0 --output-dir results_tropic_seed0 \\
        --eval-tensor-parallel-size 4 2>&1 | tee run_tp0.log
    # wait for this to finish, THEN launch the next one (reuses the same 4 GPUs):
    CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=. python scripts/run_full_experiment.py \\
        --loss_kind tropic_p --seed 1 --output-dir results_tropic_seed1 \\
        --eval-tensor-parallel-size 4 2>&1 | tee run_tp1.log
    # ...then opsd seed 0, then opsd seed 1, same pattern.

For the OLDER (still supported) fully-parallel single-GPU-per-job pattern
(4 concurrent tmux sessions, no tensor parallelism, slower eval but nothing
sits idle), omit --eval-tensor-parallel-size (defaults to 1) and use a
different CUDA_VISIBLE_DEVICES per session as before:
    CUDA_VISIBLE_DEVICES=4 python scripts/run_full_experiment.py --loss_kind tropic_p --seed 0 --output-dir results_tropic_seed0
    CUDA_VISIBLE_DEVICES=5 python scripts/run_full_experiment.py --loss_kind tropic_p --seed 1 --output-dir results_tropic_seed1
    CUDA_VISIBLE_DEVICES=6 python scripts/run_full_experiment.py --loss_kind opsd     --seed 0 --output-dir results_opsd_seed0
    CUDA_VISIBLE_DEVICES=7 python scripts/run_full_experiment.py --loss_kind opsd     --seed 1 --output-dir results_opsd_seed1

Checkpoints are saved to `<output-dir>/<tag>_checkpoint_step<N>/` at steps
20/25/40/50/60/75/80/100 - the union of OPSD's public train script's
`--save_steps 25` default (25/50/75/100) and OPSD's reported EVAL protocol
("we evaluate checkpoints every 20 steps up to 100 steps and report the best
score" - 20/40/60/80/100). Nothing is retrained to get this; load any of them
directly:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, "results_tropic_seed0/tropic_p_checkpoint_step50")

Usage - BEST-OF-N CHECKPOINT eval, one benchmark at a time across 4 GPUs
(matches OPSD's reported protocol above). Train ONCE with --skip-eval (saves
all 8 checkpoints), then for EACH checkpoint step x EACH benchmark, shard
across 4 GPUs with --skip-train + --checkpoint-path pointed at that step's
dir + --eval-benchmarks restricted to that one benchmark (the benchmark name
gets folded into the output filename automatically so different
steps/benchmarks never clobber each other - see infer_step_suffix/
bench_suffix_for below):
    # one-time training (per method/seed), no eval:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_full_experiment.py \\
        --loss_kind tropic_p --seed 0 --output-dir results_tropic_seed0 --skip-eval
    # then, for each of the 5 steps in {20,40,60,80,100} x each of the 3
    # benchmarks, run 4 shards (one per GPU) against that checkpoint:
    for step in 20 40 60 80 100:
      for bench in aime24 aime25 hmmt25:
        for i in 0 1 2 3:
          CUDA_VISIBLE_DEVICES=$i PYTHONPATH=. python scripts/run_full_experiment.py \\
              --loss_kind tropic_p --output-dir results_tropic_seed0 --skip-train \\
              --checkpoint-path results_tropic_seed0/tropic_p_checkpoint_step$step \\
              --eval-benchmarks $bench --shard-index $i --num-shards 4
        # once all 4 shards for this (step, bench) finish:
        python scripts/combine_shards.py --output-dir results_tropic_seed0 --tag tropic_p \\
            --num-shards 4 --checkpoint-step $step --benchmarks $bench
    # once ALL (step, benchmark) combos are combined, pick the best score per
    # benchmark across the 5 checkpoints (OPSD's own "report the best score"):
    python scripts/select_best_checkpoint.py --output-dir results_tropic_seed0 --tag tropic_p

`--eval-engine {vllm,hf}` (default: hf) picks the eval backend. `vllm`
generates every (problem, k-sample) completion via data-parallel `vllm
serve` replicas (tropic.vllm_rollout_client - the SAME separate-process/HTTP
architecture --use-vllm-rollout uses for training rollouts; requires
--vllm-gpu-ids), matching OPSD's own eval/evaluate_math.py approach
(LoRA-served, batched, continuous-batching) and typically several times
faster than plain `generate()` for this workload (many long sequences). An
EARLIER version ran vLLM IN-PROCESS (`from vllm import LLM`) - abandoned
because vLLM 0.8.3 needs a torch build that conflicts with this env's own
training-stack torch, so it now reuses the proven separate-process client
instead (see evaluate_model_vllm's own docstring). `--eval-engine hf`
(default) uses plain `transformers.generate()` (older, slower, more
battle-tested, no extra process/GPU to manage).

Raw generations are saved alongside the aggregate scores
(`<tag>_generations.json`) so a future re-grading (e.g. after fixing a
grading bug) never requires re-running generation.

RECOMMENDATION: before committing to the full-scale run, validate the vLLM
path on a tiny config first (--eval-benchmarks aime24 with num_problems/k
temporarily lowered, or just watch the first problem or two of a real run
closely) - this codebase has repeatedly found real bugs only through actual
execution, and vLLM's LoRA-serving path here has not been exercised on a
real GPU yet.
"""
import argparse
import json
import re
import time
import gc
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--loss_kind", choices=["tropic_p", "tropic_g", "opsd", "both"], default="both",
                     help="Which method(s) to train+evaluate. Use 'tropic_p'/'opsd' to run "
                          "the two methods as separate parallel processes on separate GPUs. "
                          "'tropic_g' is TROPIC-P plus Eq. 11's debiasing term (alpha>0, see "
                          "CONFIG['tropic_g']) - a separate tag from 'tropic_p' (alpha=0) so "
                          "existing TROPIC-P results/checkpoints are never touched by this; "
                          "not included in 'both' (must be requested explicitly).")
parser.add_argument("--output-dir", default="results",
                     help="Where to write results/checkpoints - use a distinct directory per "
                          "process when running loss_kinds/seeds in parallel to avoid clobbering.")
parser.add_argument("--seed", type=int, default=0,
                     help="Seed for both the training-example draw AND torch's global RNG "
                          "(model init / rollout sampling) - vary this across parallel runs "
                          "of the SAME loss_kind for a multi-seed estimate.")
parser.add_argument("--eval-benchmarks", nargs="+", default=["aime24", "aime25", "hmmt25"],
                     choices=["aime24", "aime25", "hmmt25"],
                     help="Which benchmark(s) to evaluate on. Defaults to all 3. Pass just "
                          "'hmmt25' to skip re-evaluating AIME24/25 when those scores are "
                          "already trusted from a previous run - NOTE: mixing benchmark scores "
                          "across two separately-trained models (e.g. AIME from an old run, "
                          "HMMT from this one) is not a fully apples-to-apples comparison, "
                          "since each training run is its own stochastic draw.")
parser.add_argument("--eval-engine", choices=["vllm", "hf"], default="hf",
                     help="Backend for eval generation. 'hf' (default) uses plain "
                          "transformers.generate() - simple, battle-tested, no extra "
                          "dependencies. 'vllm' generates via data-parallel vLLM server replicas "
                          "(tropic.vllm_rollout_client, same architecture as --use-vllm-rollout) - "
                          "requires --vllm-gpu-ids (free GPUs, disjoint from this process's own "
                          "CUDA_VISIBLE_DEVICES); several times faster for this workload (many "
                          "long sequences).")
parser.add_argument("--eval-tensor-parallel-size", type=int, default=1,
                     help="vLLM tensor_parallel_size for EVAL ONLY (only used with "
                          "--eval-engine vllm) - matches OPSD's own eval/run_eval.sh "
                          "(--tensor_parallel_size 4).")
parser.add_argument("--skip-train", action="store_true",
                     help="Skip training entirely and load an already-trained checkpoint for "
                          "eval instead - requires --checkpoint-path. Used to run SEVERAL eval "
                          "shards (see --shard-index/--num-shards) in parallel on separate GPUs "
                          "against the SAME already-trained model, without repeating training.")
parser.add_argument("--checkpoint-path", default=None,
                     help="LoRA checkpoint directory to load when --skip-train is set (e.g. "
                          "'results_tropic_seed0/tropic_p_checkpoint_step100').")
parser.add_argument("--skip-eval", action="store_true",
                     help="Train and save checkpoints as usual, but skip eval entirely - use "
                          "this for the ONE process that does the actual training, when eval "
                          "will instead be run separately (and sharded) by other processes "
                          "pointed at this run's saved step-100 checkpoint via --skip-train.")
parser.add_argument("--shard-index", type=int, default=0,
                     help="This process's shard index (0-based) when splitting eval's problem "
                          "list across multiple GPUs/processes for the SAME checkpoint - each "
                          "shard evaluates problems[shard_index::num_shards]. Combine shards' "
                          "results with scripts/combine_shards.py.")
parser.add_argument("--num-shards", type=int, default=1,
                     help="Total number of eval shards (see --shard-index). 1 = no sharding "
                          "(this process evaluates every problem, the old behavior).")
parser.add_argument("--resume-from-checkpoint", default=None,
                     help="Recover a training run that died mid-way (e.g. disk-quota crash while "
                          "saving a checkpoint) instead of restarting from step 0. Points at the "
                          "LAST checkpoint dir that DID save successfully, e.g. "
                          "'results_tropic_seed0/tropic_p_checkpoint_step50' - training resumes at "
                          "step 50, appends to the existing '<tag>_train_logs.json' instead of "
                          "overwriting it, and continues drawing training examples from where step "
                          "50 left off (no example re-use). CAVEAT: the AdamW optimizer's momentum/"
                          "variance state was never saved (only the LoRA weights were), so this is "
                          "a warm restart with fresh optimizer state, not a bit-identical "
                          "continuation - see chat history for why this is expected to be a minor, "
                          "self-correcting effect at this lr/scale. Mutually exclusive with "
                          "--skip-train (that path never trains at all).")
parser.add_argument("--use-vllm-rollout", action="store_true",
                     help="Generate training rollouts via data-parallel vLLM server replicas "
                          "(tropic.vllm_rollout_client) instead of sequential HF model.generate() "
                          "calls - the actual bottleneck making training ~25-26 min/step. Requires "
                          "--vllm-gpu-ids. See tropic/vllm_rollout_client.py's module docstring for "
                          "the exact API this was verified against (vLLM v0.8.3) and its known "
                          "imprecision (re-tokenizing decoded completion text, not raw token ids).")
parser.add_argument("--vllm-gpu-ids", default=None,
                     help="Comma-separated GPU ids to run vLLM replicas on (e.g. '5,6,7') - "
                          "MUST be free GPUs, disjoint from this process's own CUDA_VISIBLE_DEVICES "
                          "and from any other job on the cluster (check nvidia-smi first, no "
                          "auto-detection here). Number of replicas = number of ids given; more "
                          "GPUs = proportionally faster rollout generation. Required with "
                          "--use-vllm-rollout.")
parser.add_argument("--vllm-base-port", type=int, default=8100,
                     help="First port for the vLLM replica servers (replica i uses base_port+i).")
parser.add_argument("--vllm-executable", default="vllm",
                     help="Path to the `vllm` CLI to launch replicas with - pass an ABSOLUTE PATH "
                          "when vLLM is installed in a DIFFERENT conda env than this training "
                          "process (this project's real setup: vLLM 0.8.3 needs torch's default "
                          "PyPI CUDA-12.4 wheel, which conflicted with the training envs' own "
                          "torch build - see tropic/vllm_rollout_client.py's docstring - so vLLM "
                          "lives in a separate 'tropic-vllm' env, e.g. "
                          "'/research/.../miniconda3/envs/tropic-vllm/bin/vllm').")
args = parser.parse_args()
if args.skip_train and not args.checkpoint_path:
    parser.error("--skip-train requires --checkpoint-path")
if args.skip_train and args.resume_from_checkpoint:
    parser.error("--skip-train and --resume-from-checkpoint are mutually exclusive "
                 "(--skip-train never trains at all)")
if args.resume_from_checkpoint and not re.search(r"_checkpoint_step(\d+)/?$", args.resume_from_checkpoint.rstrip("/\\")):
    parser.error("--resume-from-checkpoint must point at a '..._checkpoint_step<N>' directory")
if args.use_vllm_rollout and not args.vllm_gpu_ids:
    parser.error("--use-vllm-rollout requires --vllm-gpu-ids")

t_start = time.time()
RESULTS_DIR = Path(__file__).resolve().parent.parent / args.output_dir
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

CHECKPOINT_STEPS = {20, 25, 40, 50, 60, 75, 80, 100}  # union of BOTH cadences:
# the original {25,50,75,100} (OPSD's public train script's --save_steps 25
# default) is kept as-is (don't lose checkpoints already being saved by
# in-flight runs), PLUS {20,40,60,80} added to match OPSD's reported eval
# protocol ("we evaluate checkpoints every 20 steps up to 100 steps and
# report the best score" - per user's citation of OPSD's own paper/README).


def tick(label):
    print(f"[{time.time() - t_start:8.1f}s] {label}", flush=True)


tick("import torch/transformers/datasets/peft")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

torch.manual_seed(args.seed)
tick(f"imports done, torch.manual_seed({args.seed})")

# Matches configs/full_qwen3_opsd.yaml and scripts/build_notebook.py's
# DRY_RUN=False branch exactly - verified against OPSD's real source
# (github.com/siyan-zhao/OPSD: opsd_train.py, opsd_trainer.py,
# data_collator.py, eval/evaluate_math.py, scripts/run_opsd_1b.sh) on
# 2026-09-02, not just their paper tables. Keep in sync with that file.
LORA_CONFIG = dict(
    r=64, lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

CONFIG = dict(
    model_name="Qwen/Qwen3-1.7B",
    only_correct=True, teacher_thinking=True, student_thinking=False,
    fixed_teacher=True,  # OPSD's own real recipe: teacher = frozen initial policy (LoRA disabled)
    max_length=20000,    # TOKEN cap on the whole rendered prompt (OPSD's own --max_length)
    lora=LORA_CONFIG,
    train=dict(training_steps=100, effective_batch_size=32, lr=5e-6, max_grad_norm=0.1,
               max_new_tokens=1024, temperature=1.1, top_p=0.95, top_k=20, seed=args.seed,
               # ON: kept safe after seeing REAL eval memory usage hit 28-30GB
               # (higher than an earlier estimate of ~22GB) - training examples
               # can have teacher contexts up to max_length=20000 tokens, and
               # without checkpointing all activations for that length must be
               # kept in memory for backward. Not worth the OOM risk (would
               # mean redoing hours of training) to save ~20-30% step time,
               # given eval is the dominant cost anyway (~3-4 days vs training's
               # ~1.5 days at this scale).
               gradient_checkpointing=True),
    tropic_p=dict(epsilon=0.1, beta=0.1, top_k=64, default_mass=1e-5),
    # TROPIC-G: identical to tropic_p except alpha>0 (Eq. 11 debiasing turned
    # on) - a SEPARATE dict/tag so tropic_p's own results/checkpoints are
    # never affected by this. alpha=0.25 is a deliberate experiment choice
    # (not verified against any external reference - TROPIC-G's alpha isn't
    # OPSD's/SDPO's/RLSD's parameter of the same name, see chat history).
    tropic_g=dict(epsilon=0.1, beta=0.1, top_k=64, default_mass=1e-5, alpha=0.25),
    # OPSD's REAL defaults: beta=0 (forward KL), full vocabulary (top_k=None),
    # temperature=1.1 (reused inside the loss - see tropic/baselines.py).
    opsd_baseline=dict(beta=0.0, jsd_token_clip=0.05, temperature=1.1, top_k=None, default_mass=None),
    eval=dict(benchmarks=args.eval_benchmarks, num_problems=30, k=12,
              max_new_tokens=38912, temperature=1.0, top_p=0.95, top_k=-1,
              min_p=0.0, enable_thinking=True,
              # Only used by the 'hf' eval engine: sub-batch the 12
              # samples/problem rather than one batch-of-12 call - KV-cache
              # for 12 sequences at up to 38912 tokens each is large and hard
              # to estimate precisely without Qwen3's exact GQA config.
              gen_batch_size=4,
              # Only used by the 'vllm' eval engine: gpu_memory_utilization
              # is vLLM's OWN fraction of GPU memory to pre-allocate for its
              # KV-cache pool (separate from, and after, the HF training
              # model has already been freed) - 0.85 leaves headroom for
              # activations/overhead. max_model_len must cover prompt +
              # max_new_tokens; eval prompts are short (no privileged
              # solution, unlike training), so 41000 is generous.
              vllm_gpu_memory_utilization=0.85, vllm_max_model_len=41000,
              vllm_tensor_parallel_size=args.eval_tensor_parallel_size),
)
print(json.dumps(CONFIG, indent=2), flush=True)

tick("loading tokenizer")
tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
tick("tokenizer loaded")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
tick(f"device={device} dtype={dtype}")
if not torch.cuda.is_available():
    print("WARNING: no GPU detected - this config will be extremely slow on CPU. "
          "Did you forget CUDA_VISIBLE_DEVICES or activate the right conda env?", flush=True)


def load_fresh_model():
    try:
        base = AutoModelForCausalLM.from_pretrained(
            CONFIG["model_name"], dtype=dtype, attn_implementation="flash_attention_2"
        ).to(device)
    except (ImportError, ValueError) as e:
        tick(f"flash_attention_2 unavailable ({e}); falling back to default attention implementation")
        base = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=dtype).to(device)
    if CONFIG["train"].get("gradient_checkpointing", False):
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        base.config.use_cache = False
    lora_cfg = LoraConfig(task_type="CAUSAL_LM", **CONFIG["lora"])
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()
    return model


ALL_BENCHMARKS = {"aime24", "aime25", "hmmt25"}


def infer_step_suffix(checkpoint_path):
    """Under --skip-train, derives '_step<N>' from a checkpoint dir name like
    '.../tropic_p_checkpoint_step40' - keeps eval output filenames unique per
    checkpoint so evaluating all of CHECKPOINT_STEPS (best-of-N selection,
    see scripts/select_best_checkpoint.py) doesn't have each checkpoint's
    results overwrite the previous one's."""
    if not checkpoint_path:
        return ""
    m = re.search(r"_checkpoint_step(\d+)/?$", str(checkpoint_path).rstrip("/\\"))
    return f"_step{m.group(1)}" if m else ""


def bench_suffix_for(benchmarks):
    """'' when evaluating all 3 benchmarks (keeps the original, un-suffixed
    filenames for that - the common/default case); otherwise a sorted,
    joined suffix so running one benchmark at a time (4 GPUs per benchmark,
    per the user's requested workflow) doesn't clobber the other benchmarks'
    output files for the same checkpoint/tag."""
    if set(benchmarks) == ALL_BENCHMARKS:
        return ""
    return "_" + "-".join(sorted(benchmarks))


def load_model_from_checkpoint(checkpoint_path):
    """For --skip-train: loads the base model + an ALREADY-TRAINED LoRA
    checkpoint (saved by a previous run's train_run) instead of a fresh
    randomly-initialized adapter. Used to run eval (optionally sharded across
    several GPUs/processes - see --shard-index/--num-shards) against a model
    that was trained exactly once, without repeating training per shard."""
    from peft import PeftModel

    try:
        base = AutoModelForCausalLM.from_pretrained(
            CONFIG["model_name"], dtype=dtype, attn_implementation="flash_attention_2"
        ).to(device)
    except (ImportError, ValueError) as e:
        tick(f"flash_attention_2 unavailable ({e}); falling back to default attention implementation")
        base = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, checkpoint_path)
    tick(f"loaded checkpoint from {checkpoint_path}")
    return model


def load_model_for_resume(checkpoint_path):
    """For --resume-from-checkpoint: like load_model_from_checkpoint, but for
    CONTINUING TRAINING rather than eval-only - two differences matter:
      1. `is_trainable=True` - PeftModel.from_pretrained defaults to loading
         the adapter as non-trainable (requires_grad=False on every LoRA
         param), which is fine for eval but would silently hand the
         optimizer zero trainable parameters here.
      2. Gradient checkpointing is enabled on the BASE model BEFORE wrapping
         with the saved adapter, mirroring load_fresh_model's own ordering
         (PEFT's gradient-checkpointing/enable_input_require_grads hooks are
         set up once, at wrap time) - load_model_from_checkpoint skips this
         entirely since eval never needs it.
    """
    from peft import PeftModel

    try:
        base = AutoModelForCausalLM.from_pretrained(
            CONFIG["model_name"], dtype=dtype, attn_implementation="flash_attention_2"
        ).to(device)
    except (ImportError, ValueError) as e:
        tick(f"flash_attention_2 unavailable ({e}); falling back to default attention implementation")
        base = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=dtype).to(device)
    if CONFIG["train"].get("gradient_checkpointing", False):
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        base.config.use_cache = False
    model = PeftModel.from_pretrained(base, checkpoint_path, is_trainable=True)
    model.print_trainable_parameters()
    tick(f"resuming training from checkpoint {checkpoint_path}")
    return model


def clear_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


from tropic.data import build_teacher_context_only_prefix, load_opsd_math_examples

train_examples = None
if not args.skip_train:
    # Skipped entirely in --skip-train (eval-shard) processes - they never
    # train, so loading/filtering the ~30K-row training dataset would just
    # waste time on every one of the parallel shard processes for nothing.
    num_train_examples = CONFIG["train"]["training_steps"] * CONFIG["train"]["effective_batch_size"]
    tick(f"loading + filtering OPSD dataset, num_examples={num_train_examples}")
    train_examples = load_opsd_math_examples(
        tokenizer,
        num_examples=num_train_examples,
        only_correct=CONFIG["only_correct"],
        teacher_thinking=CONFIG["teacher_thinking"],
        student_thinking=CONFIG["student_thinking"],
        seed=CONFIG["train"]["seed"],
        max_length=CONFIG["max_length"],
    )
    tick(f"dataset ready, {len(train_examples)} examples")

from tropic.model import ContextualPolicy
from tropic.rollout import generate_rollout
from tropic.loss import privileged_gap, tropic_p_loss
from tropic.baselines import opsd_baseline_loss
from tropic.primitives import debias_logits, kl_categorical, normalize_log
from tropic.eval import load_benchmark, score_generations
from tropic.vllm_rollout_client import (
    generate_rollout_batch_parallel,
    launch_vllm_replicas,
    refresh_lora_adapter,
    shutdown_vllm_replicas,
)


def train_run(loss_kind, model, examples, cfg, tag, start_step=0, example_idx_start=0, existing_logs=None,
              use_vllm_rollout=False, vllm_gpu_ids=None, vllm_base_port=8100, vllm_executable="vllm"):
    policy = ContextualPolicy(model, tokenizer, fixed_teacher=cfg.get("fixed_teacher", False))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    tick(f"[{tag}] optimizer over {n_trainable} trainable params")
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["train"]["lr"])
    training_steps = cfg["train"]["training_steps"]
    effective_batch_size = cfg["train"]["effective_batch_size"]
    example_idx = example_idx_start
    logs = list(existing_logs) if existing_logs else []
    run_start = time.time()
    if start_step > 0:
        tick(f"[{tag}] RESUMING at step {start_step}/{training_steps} "
             f"(optimizer state is fresh - see --resume-from-checkpoint's help text)")

    vllm_procs, vllm_ports, vllm_scratch_dir = None, None, None
    if use_vllm_rollout:
        vllm_scratch_dir = RESULTS_DIR / f"{tag}_vllm_scratch_adapter"
        tick(f"[{tag}] launching {len(vllm_gpu_ids)} vLLM rollout replica(s) on GPU {vllm_gpu_ids} "
             f"(ports {vllm_base_port}..{vllm_base_port + len(vllm_gpu_ids) - 1})")
        vllm_procs, vllm_ports = launch_vllm_replicas(
            cfg["model_name"], vllm_gpu_ids, vllm_base_port, cfg["lora"]["r"],
            log_dir=str(RESULTS_DIR), vllm_executable=vllm_executable,
        )
        model.save_pretrained(str(vllm_scratch_dir))  # current (possibly resumed) weights, before step 0
        refresh_lora_adapter(vllm_ports, str(vllm_scratch_dir))
        tick(f"[{tag}] vLLM replicas ready, initial adapter loaded")

    try:
        for step in range(start_step, training_steps):
            t0 = time.time()
            optimizer.zero_grad()
            micro_losses, micro_s, micro_g = [], [], []
            last_ex = last_generated_ids = last_log_old = None

            step_examples = [examples[(example_idx + i) % len(examples)] for i in range(effective_batch_size)]
            example_idx += effective_batch_size
            if use_vllm_rollout:
                vllm_rollouts = generate_rollout_batch_parallel(
                    vllm_ports, [ex.student_prompt_ids for ex in step_examples], tokenizer,
                    max_new_tokens=cfg["train"]["max_new_tokens"], temperature=cfg["train"]["temperature"],
                    top_p=cfg["train"]["top_p"], top_k=cfg["train"].get("top_k"),
                )

            for micro in range(effective_batch_size):
                ex = step_examples[micro]
                if use_vllm_rollout:
                    # vLLM's generated_ids are rebuilt via CPU tokenization
                    # (see vllm_rollout_client.py's KNOWN IMPRECISION note) -
                    # unlike generate_rollout's HF path, which already returns
                    # tensors on the model's device, these start on CPU and
                    # must be moved before any GPU-side use (e.g.
                    # build_shared_topk_mask inside tropic_p_loss).
                    generated_ids, gen_len = vllm_rollouts[micro]
                    generated_ids = generated_ids.to(model.device)
                else:
                    generated_ids, gen_len = generate_rollout(
                        model, tokenizer, ex.student_prompt_ids,
                        max_new_tokens=cfg["train"]["max_new_tokens"],
                        temperature=cfg["train"]["temperature"], top_p=cfg["train"]["top_p"],
                        top_k=cfg["train"].get("top_k"),
                    )
                log_old = policy.forward_checkpoint(ex.student_prompt_ids, generated_ids)
                log_student = policy.forward_student(ex.student_prompt_ids, generated_ids)

                if loss_kind == "tropic_g":
                    # TROPIC-G (alpha>0): needs RAW LOGITS on both teacher terms
                    # (Eq. 11 combines them before normalizing - see tropic_p_loss's
                    # docstring) - an EXTRA forward pass per rollout vs TROPIC-P/OPSD,
                    # by design (alpha=0 is exactly the "skip this" case).
                    log_teacher = policy.forward_teacher_logits(ex.teacher_prefix_ids, generated_ids)
                    context_only_prefix_ids = build_teacher_context_only_prefix(
                        tokenizer, ex.reference_solution,
                        enable_thinking=CONFIG["teacher_thinking"], max_length=CONFIG["max_length"],
                    )
                    log_teacher_context_only = policy.forward_teacher_context_only(context_only_prefix_ids, generated_ids)
                    loss, s = tropic_p_loss(
                        log_student, log_teacher, log_old, generated_ids,
                        teacher_context_only_logits=log_teacher_context_only, **cfg["tropic_g"],
                    )
                    micro_s.append(s.mean().item())
                    # Eq. 19: G_k = E[TV(pi^old_t, pi-bar^T_t)] - "pi-bar^T" is
                    # specifically the DEBIASED teacher (this module's own
                    # convention, see tropic/model.py's docstring), so for
                    # TROPIC-G this must be recomputed from the same raw
                    # logits tropic_p_loss just debiased internally - full
                    # vocabulary, unsparsified, matching privileged_gap's own
                    # (no top-k) contract.
                    pi_bar_teacher_log = normalize_log(
                        debias_logits(log_teacher, log_teacher_context_only, cfg["tropic_g"]["alpha"])
                    )
                    micro_g.append(privileged_gap(log_old, pi_bar_teacher_log).item())
                elif loss_kind == "tropic_p":
                    log_teacher = policy.forward_teacher(ex.teacher_prefix_ids, generated_ids)
                    loss, s = tropic_p_loss(log_student, log_teacher, log_old, generated_ids, **cfg["tropic_p"])
                    micro_s.append(s.mean().item())
                    # alpha=0 -> pi-bar^T_t == pi^T_t == log_teacher already (no debias needed).
                    micro_g.append(privileged_gap(log_old, log_teacher).item())
                else:
                    log_teacher = policy.forward_teacher(ex.teacher_prefix_ids, generated_ids)
                    loss = opsd_baseline_loss(log_student, log_teacher, generated_ids, **cfg["opsd_baseline"])

                (loss / effective_batch_size).backward()
                micro_losses.append(loss.item())
                last_ex, last_generated_ids, last_log_old = ex, generated_ids, log_old

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg["train"]["max_grad_norm"])
            optimizer.step()

            if use_vllm_rollout:
                model.save_pretrained(str(vllm_scratch_dir))
                refresh_lora_adapter(vllm_ports, str(vllm_scratch_dir))

            with torch.no_grad():
                log_student_final = policy.forward_student(last_ex.student_prompt_ids, last_generated_ids)
                drift = kl_categorical(log_student_final, last_log_old).mean().item()

            mean_loss = sum(micro_losses) / len(micro_losses)
            record = {"tag": tag, "step": step, "loss": mean_loss, "elapsed_sec": time.time() - t0,
                      "kl_student_old_drift": drift}
            if micro_s:
                record["mean_s"] = sum(micro_s) / len(micro_s)
            if micro_g:
                record["G_k"] = sum(micro_g) / len(micro_g)
            logs.append(record)

            steps_done_this_run = step - start_step + 1
            avg_sec = (time.time() - run_start) / steps_done_this_run
            eta_min = avg_sec * (training_steps - step - 1) / 60.0
            record["avg_sec_per_step"] = round(avg_sec, 2)
            record["eta_min"] = round(eta_min, 1)
            tick(f"[{tag}] {json.dumps(record)}")
            if mean_loss != mean_loss:
                raise RuntimeError(f"[{tag}] loss became NaN at step={step}")

            if (step + 1) in CHECKPOINT_STEPS:
                ckpt_dir = RESULTS_DIR / f"{tag}_checkpoint_step{step + 1}"
                model.save_pretrained(str(ckpt_dir))
                tick(f"[{tag}] checkpoint saved: {ckpt_dir}")

            del last_generated_ids, last_log_old
            if step % 10 == 0:
                clear_cuda_cache()
    finally:
        if use_vllm_rollout:
            shutdown_vllm_replicas(vllm_procs)
            tick(f"[{tag}] vLLM rollout replicas shut down")

    optimizer.zero_grad(set_to_none=True)
    del optimizer, policy
    clear_cuda_cache()
    (RESULTS_DIR / f"{tag}_train_logs.json").write_text(json.dumps(logs, indent=2))
    tick(f"[{tag}] training done, logs saved to {RESULTS_DIR}/{tag}_train_logs.json")
    return logs


@torch.no_grad()
def generate_k_samples(model, problem_text, k, cfg_eval):
    """Generates k samples in SUB-BATCHES (gen_batch_size at a time) - see
    build_notebook.py's docstring for why (KV-cache size at very large
    max_new_tokens is a real memory cost, independent of LoRA vs full
    fine-tuning)."""
    model.eval()
    messages = [{"role": "user", "content": problem_text + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", enable_thinking=cfg_eval["enable_thinking"])
    input_ids = ids["input_ids"] if hasattr(ids, "__getitem__") and not torch.is_tensor(ids) else ids
    input_ids = input_ids.to(model.device)
    top_k_cfg = cfg_eval.get("top_k", 50)
    top_k_hf = 0 if top_k_cfg is None or top_k_cfg < 0 else top_k_cfg
    gen_batch_size = cfg_eval.get("gen_batch_size", k)

    completions = []
    remaining = k
    while remaining > 0:
        this_batch = min(gen_batch_size, remaining)
        batch = input_ids.repeat(this_batch, 1)
        attention_mask = torch.ones_like(batch)
        out = model.generate(
            input_ids=batch, attention_mask=attention_mask,
            max_new_tokens=cfg_eval["max_new_tokens"], do_sample=True,
            temperature=cfg_eval["temperature"], top_p=cfg_eval["top_p"],
            top_k=top_k_hf, min_p=cfg_eval.get("min_p", 0.0),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        completions.extend(tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True))
        del batch, attention_mask, out
        clear_cuda_cache()
        remaining -= this_batch
    return completions


def evaluate_model(model, cfg, tag, shard_index=0, num_shards=1):
    """transformers.generate()-based eval. Raw generations (the full text the
    model produced, not just avg@k/pass@k) are saved to `<tag>_generations*.json`
    so a future re-grading never requires re-running generation.

    When num_shards > 1, this process only evaluates problems[shard_index::num_shards]
    (a slice of the full problem list) - used to split ONE checkpoint's eval
    across several GPUs/processes running in parallel. In that case NO
    aggregate avg@k/pass@k is computed here (this process only sees a partial
    problem list, which would give a WRONG per-benchmark average) - results
    are written with a `_shard{i}of{n}` suffix instead of the plain tag name,
    and must be combined with scripts/combine_shards.py before scoring."""
    suffix = f"_shard{shard_index}of{num_shards}" if num_shards > 1 else ""
    results = {}
    all_generations = {}
    for bench_name in cfg["eval"]["benchmarks"]:
        problems = load_benchmark(bench_name, num_problems=cfg["eval"]["num_problems"])
        if num_shards > 1:
            problems = problems[shard_index::num_shards]
        generations, golds = [], []
        for i, p in enumerate(problems):
            tick(f"[{tag}{suffix}] {bench_name} problem {i+1}/{len(problems)} (id={p.problem_id})")
            gens = generate_k_samples(model, p.problem, cfg["eval"]["k"], cfg["eval"])
            generations.append(gens)
            golds.append(p.answer)
        all_generations[bench_name] = {
            "problem_ids": [p.problem_id for p in problems],
            "golds": golds,
            "generations": generations,
        }
        if num_shards == 1:
            res = score_generations(bench_name, generations, golds)
            results[bench_name] = res
            tick(f"[{tag}] {bench_name} avg@{res.k}={res.avg_at_k:.3f} pass@{res.k}={res.pass_at_k:.3f}")
        else:
            tick(f"[{tag}{suffix}] {bench_name} done ({len(problems)} problems in this shard)")

    (RESULTS_DIR / f"{tag}{suffix}_generations.json").write_text(json.dumps(all_generations, indent=2))
    if num_shards == 1:
        serializable = {k: {"avg_at_k": v.avg_at_k, "pass_at_k": v.pass_at_k, "k": v.k} for k, v in results.items()}
        (RESULTS_DIR / f"{tag}_eval_results.json").write_text(json.dumps(serializable, indent=2))
    tick(f"[{tag}{suffix}] eval done - raw generations saved under {RESULTS_DIR}/")
    return results


def evaluate_model_vllm(checkpoint_dir, cfg, tag, vllm_gpu_ids, vllm_base_port=8100, vllm_executable="vllm"):
    """Evaluates the ALREADY-SAVED checkpoint via data-parallel vLLM server
    replicas (tropic.vllm_rollout_client - the SAME separate-process/HTTP
    architecture --use-vllm-rollout uses for training rollouts), generating
    every (problem, k-sample) completion in batched, continuous-batched
    calls - matches OPSD's own eval/evaluate_math.py (LoRA-served
    completions, k samples/problem). Safe to run with the model fully FIXED
    (no weight updates needed, unlike mid-training rollout generation).

    An EARLIER version of this function called `from vllm import LLM` and
    ran vLLM IN-PROCESS - abandoned (see --eval-engine's help text / chat
    history) because vLLM 0.8.3 needs a torch build that conflicts with this
    env's own training-stack torch, the exact problem
    tropic/vllm_rollout_client.py's separate-process design was built to
    route around for training rollouts. Reusing that same client here avoids
    the conflict entirely (vLLM runs as its own subprocess in the
    `tropic-vllm` env, this process only speaks HTTP to it) - must still be
    called AFTER the HF training model for this tag has been `del`eted and
    `clear_cuda_cache()`d, since the replicas need their own GPU(s)
    (`vllm_gpu_ids`, disjoint from this process's own GPU)."""
    from tropic.vllm_rollout_client import (
        generate_eval_batch_parallel, launch_vllm_replicas, refresh_lora_adapter, shutdown_vllm_replicas,
    )

    tick(f"[{tag}] launching {len(vllm_gpu_ids)} vLLM eval replica(s) on GPU {vllm_gpu_ids} "
         f"(ports {vllm_base_port}..{vllm_base_port + len(vllm_gpu_ids) - 1})")
    procs, ports = launch_vllm_replicas(
        cfg["model_name"], vllm_gpu_ids, vllm_base_port, cfg["lora"]["r"],
        log_dir=str(RESULTS_DIR), vllm_executable=vllm_executable,
    )
    try:
        refresh_lora_adapter(ports, str(checkpoint_dir))
        tick(f"[{tag}] vLLM eval replicas ready, checkpoint adapter loaded from {checkpoint_dir}")

        results = {}
        all_generations = {}
        top_k_cfg = cfg["eval"].get("top_k", -1)
        for bench_name in cfg["eval"]["benchmarks"]:
            problems = load_benchmark(bench_name, num_problems=cfg["eval"]["num_problems"])
            prompts = []
            for p in problems:
                messages = [{"role": "user", "content": p.problem + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=cfg["eval"]["enable_thinking"],
                )
                prompts.append(text)

            tick(f"[{tag}] {bench_name}: generating {len(prompts)} problems x {cfg['eval']['k']} samples via vLLM")
            generations = generate_eval_batch_parallel(
                ports, prompts,
                max_tokens=cfg["eval"]["max_new_tokens"], temperature=cfg["eval"]["temperature"],
                top_p=cfg["eval"]["top_p"], n=cfg["eval"]["k"],
                top_k=top_k_cfg if top_k_cfg and top_k_cfg > 0 else None,
                min_p=cfg["eval"].get("min_p", 0.0) or None,
            )
            golds = [p.answer for p in problems]

            res = score_generations(bench_name, generations, golds)
            results[bench_name] = res
            all_generations[bench_name] = {
                "problem_ids": [p.problem_id for p in problems],
                "golds": golds,
                "generations": generations,
            }
            tick(f"[{tag}] {bench_name} avg@{res.k}={res.avg_at_k:.3f} pass@{res.k}={res.pass_at_k:.3f}")

            # Written after EVERY benchmark (not just once at the end) so a
            # crash on a LATER benchmark (real incident - see chat history:
            # a math_verify comparison hang mid-benchmark took down the whole
            # process) doesn't lose already-computed generations/scores for
            # benchmarks that already finished.
            (RESULTS_DIR / f"{tag}_generations.json").write_text(json.dumps(all_generations, indent=2))
            serializable = {k: {"avg_at_k": v.avg_at_k, "pass_at_k": v.pass_at_k, "k": v.k} for k, v in results.items()}
            (RESULTS_DIR / f"{tag}_eval_results.json").write_text(json.dumps(serializable, indent=2))

        tick(f"[{tag}] eval done (vLLM) - scores + raw generations saved under {RESULTS_DIR}/")
        return results
    finally:
        shutdown_vllm_replicas(procs)
        tick(f"[{tag}] vLLM eval replicas shut down")


def run_eval(model, tag, checkpoint_dir_for_vllm):
    if args.eval_engine == "hf":
        result = evaluate_model(model, CONFIG, tag, shard_index=args.shard_index, num_shards=args.num_shards)
        del model
        clear_cuda_cache()
        tick(f"model_{tag} freed")
    else:
        del model
        clear_cuda_cache()
        tick(f"model_{tag} freed - GPU clear for vLLM")
        vllm_gpu_ids = [int(x) for x in args.vllm_gpu_ids.split(",")] if args.vllm_gpu_ids else None
        if not vllm_gpu_ids:
            parser.error("--eval-engine vllm requires --vllm-gpu-ids")
        result = evaluate_model_vllm(checkpoint_dir_for_vllm, CONFIG, tag, vllm_gpu_ids,
                                      args.vllm_base_port, args.vllm_executable)
    return result


def train_then_eval(loss_kind, tag, method_label):
    # eval_tag folds in the checkpoint step (only meaningful/derivable under
    # --skip-train, where a specific checkpoint dir is named) and the
    # benchmark subset (only when it's a strict subset of all 3) into the
    # output filenames - see infer_step_suffix/bench_suffix_for. Training
    # itself always uses the plain `tag` (checkpoints are named by step
    # already, e.g. tropic_p_checkpoint_step40).
    eval_tag = tag + infer_step_suffix(args.checkpoint_path if args.skip_train else None) + bench_suffix_for(args.eval_benchmarks)
    if args.skip_train:
        # Eval-only mode: load an already-trained checkpoint (produced by a
        # separate --skip-eval training run) instead of training again - used
        # to run several eval SHARDS in parallel on separate GPUs against the
        # SAME trained model, and/or to evaluate EACH of CHECKPOINT_STEPS
        # separately (OPSD's own reported protocol: evaluate every 20 steps
        # up to 100 and report the best score - see
        # scripts/select_best_checkpoint.py). See
        # --shard-index/--num-shards/--checkpoint-path/--eval-benchmarks.
        tick(f"=== {tag}: --skip-train, loading checkpoint {args.checkpoint_path} ===")
        model = load_model_from_checkpoint(args.checkpoint_path)
    else:
        if args.resume_from_checkpoint:
            model = load_model_for_resume(args.resume_from_checkpoint)
            start_step = int(re.search(r"_checkpoint_step(\d+)/?$", args.resume_from_checkpoint.rstrip("/\\")).group(1))
            example_idx_start = start_step * CONFIG["train"]["effective_batch_size"]
            log_path = RESULTS_DIR / f"{tag}_train_logs.json"
            existing_logs = json.loads(log_path.read_text()) if log_path.exists() else []
            tick(f"[{tag}] resume: start_step={start_step}, example_idx_start={example_idx_start}, "
                 f"{len(existing_logs)} existing log records loaded from {log_path}")
        else:
            model = load_fresh_model()
            start_step, example_idx_start, existing_logs = 0, 0, None
        model.train()
        vllm_gpu_ids = [int(x) for x in args.vllm_gpu_ids.split(",")] if args.vllm_gpu_ids else None
        train_run(loss_kind, model, train_examples, CONFIG, tag,
                  start_step=start_step, example_idx_start=example_idx_start, existing_logs=existing_logs,
                  use_vllm_rollout=args.use_vllm_rollout, vllm_gpu_ids=vllm_gpu_ids, vllm_base_port=args.vllm_base_port,
                  vllm_executable=args.vllm_executable)
        if args.skip_eval:
            tick(f"=== {tag}: --skip-eval, training done, NOT evaluating in this process ===")
            del model
            clear_cuda_cache()
            return
    checkpoint_dir_for_vllm = (
        Path(args.checkpoint_path) if args.skip_train
        else RESULTS_DIR / f"{tag}_checkpoint_step{CONFIG['train']['training_steps']}"
    )
    eval_results[method_label] = run_eval(model, eval_tag, checkpoint_dir_for_vllm)


eval_results = {}

if args.loss_kind in ("tropic_p", "both"):
    tick("=== TROPIC-P: load (with LoRA), train, eval, free ===")
    train_then_eval("tropic_p", "tropic_p", "TROPIC-P")

if args.loss_kind == "tropic_g":
    tick("=== TROPIC-G (alpha=0.25): load (with LoRA), train, eval, free ===")
    train_then_eval("tropic_g", "tropic_g", "TROPIC-G")

if args.loss_kind in ("opsd", "both"):
    tick("=== OPSD baseline: load (with LoRA), train, eval, free ===")
    train_then_eval("opsd", "opsd", "OPSD")

if args.skip_eval:
    tick(f"ALL DONE (training only, --skip-eval) - checkpoints saved under {RESULTS_DIR}/. "
         f"Now launch eval shards with --skip-train --checkpoint-path {RESULTS_DIR}/<tag>_checkpoint_step100 "
         f"on separate GPUs, then run scripts/combine_shards.py.")
    sys.exit(0)

if args.num_shards > 1:
    tick(f"ALL DONE (eval shard {args.shard_index}/{args.num_shards}) - "
         f"run scripts/combine_shards.py once all shards finish to score the full problem set.")
    sys.exit(0)

if args.loss_kind != "both":
    tick(f"ALL DONE ({args.loss_kind} only) - results saved under {RESULTS_DIR}/. "
         f"Run scripts/combine_results.py once both methods' output dirs exist to build the final table.")
    sys.exit(0)

tick("=== Final comparison table ===")
BENCH_LABELS = {"aime24": "AIME24", "aime25": "AIME25", "hmmt25": "HMMT25"}
rows = []
for method, results in eval_results.items():
    row = {"Method": method}
    bench_vals = []
    for bench in CONFIG["eval"]["benchmarks"]:
        val = results[bench].avg_at_k * 100.0
        row[BENCH_LABELS.get(bench, bench)] = val
        bench_vals.append(val)
    row["Average"] = sum(bench_vals) / len(bench_vals)
    rows.append(row)

try:
    import pandas as pd
    comparison_df = pd.DataFrame(rows).set_index("Method")
    print(comparison_df.to_string(float_format=lambda x: f"{x:.2f}"))
    comparison_df.to_csv(RESULTS_DIR / "tropic_vs_opsd_results.csv")
except ImportError:
    print(json.dumps(rows, indent=2))

(RESULTS_DIR / "tropic_vs_opsd_results.json").write_text(json.dumps(rows, indent=2))
tick(f"ALL DONE - results saved under {RESULTS_DIR}/")
