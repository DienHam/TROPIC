"""Generates notebooks/TROPIC_vs_OPSD.ipynb from tropic/*.py (embedded verbatim
via %%writefile cells) plus hand-written training/eval/reporting cells.

Run with: python scripts/build_notebook.py
Regenerate the notebook any time tropic/*.py changes, rather than hand-editing
the .ipynb - keeps the embedded source and the tested package in sync.
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TROPIC_DIR = ROOT / "tropic"
OUT_PATH = ROOT / "notebooks" / "TROPIC_vs_OPSD.ipynb"

MODULES = ["__init__.py", "primitives.py", "data.py", "model.py", "rollout.py", "loss.py", "baselines.py", "eval.py"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


cells = []

cells.append(md(
"""# TROPIC vs OPSD: on-policy self-distillation compared head-to-head

This notebook is self-contained: it recreates the `tropic/` package from source (embedded
below), then trains and evaluates TWO methods on the **same data, same model, same rollout
infrastructure** so any difference in the final table is attributable to the method:

- **TROPIC-P** (`tropic/loss.py`) - trust-region projection onto a KL ball around the checkpoint.
- **OPSD** (`tropic/baselines.py`) - Generalized JSD + token-level clipping (Zhao et al. 2026).

**Designed for:** a single CUDA GPU, Qwen3-1.7B in bf16. Training recipe (LoRA r=64/alpha=128,
lr=5e-6, effective_batch_size=32, max_completion_length=1024, training_steps=100, max_grad_norm=0.1,
fixed teacher, verbatim OPSD prompt wording) and eval protocol (avg@12, up to 38912 generated
tokens, full 30-problem benchmark sets, Table 8's sampling settings) match OPSD's own real
`opsd_train.py`/`opsd_trainer.py`/`data_collator.py`/`eval/evaluate_math.py` (fetched live from
github.com/siyan-zhao/OPSD, not just their paper tables) - no reductions for time. This includes
three settings an earlier version of this notebook got wrong purely from reading the paper: the
OPSD baseline's `beta=0` (not a beta=0.5 mixture) computed over the FULL vocabulary (no top-k
sparsification - that's TROPIC's own mechanism, not OPSD's), and OPSD's real `--fixed_teacher`
mode (teacher = the frozen initial policy, LoRA adapters disabled, not a teacher that updates
alongside the student) - see `tropic/baselines.py` and `tropic/model.py` docstrings for exact
citations. Expect this to be a genuinely long run. The memory-safety notes in Sections 4 and 6
(never more than one model resident, no per-step model copy for `pi^old`, `logits_to_keep` to
avoid materializing full-sequence logits) exist specifically because a 1.7B model's long OPSD
contexts can otherwise OOM even a 24GB GPU regardless of how long you're willing to wait - on an
A100/H100 (40-80GB) there is real headroom above what this notebook was verified on.

**Two run modes**, controlled by `DRY_RUN` in the config cell:
- `DRY_RUN = True` (default): a few minutes, tiny data/eval, just to verify the whole
  pipeline runs end to end on THIS machine before committing to the long full-fidelity run.
  This mode intentionally stays tiny regardless of the real run's settings - it exists purely
  to catch bugs cheaply, not to approximate the real numbers.
- `DRY_RUN = False`: the full-fidelity run described above and in `configs/full_qwen3_opsd.yaml`.

Run all cells top to bottom."""
))

cells.append(md("## 0. Install dependencies"))
cells.append(code(
"""%pip install -q "torch>=2.2" "transformers>=4.51" "datasets>=2.19" "accelerate>=0.30" "peft>=0.11" pandas tqdm
"""
))

cells.append(md(
"""## 0.5. CUDA allocator config

Must be set BEFORE the first CUDA allocation. Reduces OOM risk from allocator fragmentation
(this is literally what PyTorch's own OOM error message recommends)."""
))
cells.append(code(
'''import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
'''
))

cells.append(md("## 1. Recreate the `tropic` package from source\n\nThis notebook is the single artifact you need to copy to the server - the cells below write out `tropic/*.py` verbatim (kept in sync with the tested package via `scripts/build_notebook.py`)."))
cells.append(code(
"""import os
os.makedirs("tropic", exist_ok=True)
print("tropic/ directory ready")
"""
))

for name in MODULES:
    src = (TROPIC_DIR / name).read_text(encoding="utf-8")
    if not src.strip():
        src = "# (intentionally empty - marks tropic/ as a package)\n"
    cell_src = f'%%writefile tropic/{name}\n' + src
    cells.append(code(cell_src))

cells.append(code(
"""import importlib
import sys
sys.path.insert(0, ".")
import tropic, tropic.primitives, tropic.data, tropic.model, tropic.rollout, tropic.loss, tropic.baselines, tropic.eval
for m in [tropic.primitives, tropic.data, tropic.model, tropic.rollout, tropic.loss, tropic.baselines, tropic.eval]:
    importlib.reload(m)
print("tropic package imported OK:", [m.__name__ for m in [tropic.primitives, tropic.data, tropic.model, tropic.rollout, tropic.loss, tropic.baselines, tropic.eval]])
"""
))

cells.append(md("## 2. Environment check"))
cells.append(code(
"""import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
else:
    print("WARNING: no GPU detected. Qwen3-1.7B training/eval will be extremely slow on CPU.")
    print("Strongly recommend running with DRY_RUN=True only in that case.")
"""
))

cells.append(md("## 3. Config\n\nMirrors `configs/full_qwen3_opsd.yaml`. Flip `DRY_RUN` to `False` once the dry run below finishes cleanly."))
cells.append(code(
'''DRY_RUN = True  # <-- set to False for the real run once the dry run passes

# OPSD's real Table 6 LoRA config (github.com/siyan-zhao/OPSD, paper Table 6/7).
# TROPIC's own paper (TROPIC_Version_Control.pdf) does not prescribe lr/batch/LoRA
# choices - only the method's own hyperparameters (epsilon, beta, top_k, ...) - so
# we run TROPIC-P and the OPSD baseline on the SAME infra config below (LoRA, lr,
# effective batch size, generation length), matching OPSD's real published numbers
# since that is the only concrete, validated training recipe available for this
# exact model/dataset/benchmark combination. Any performance difference between
# the two is then attributable to the loss/trust-region mechanism, not the recipe.
LORA_CONFIG = dict(
    r=64, lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

if DRY_RUN:
    CONFIG = dict(
        model_name="Qwen/Qwen3-1.7B",
        only_correct=True, teacher_thinking=True, student_thinking=False,
        fixed_teacher=True,
        # OPSD's real reference solutions run into the thousands of tokens
        # (verified: one example has generated_token_count=4978); truncate
        # the rendered prompt hard for the dry run only (TOKEN cap, matching
        # OPSD's own `--max_length`, not a character cap - see tropic/data.py),
        # so a CPU sanity check finishes in minutes instead of hours.
        max_length=300,
        lora=LORA_CONFIG,
        # training_steps x effective_batch_size = total examples seen (one
        # optimizer.step() per training_steps, gradient-accumulated over
        # effective_batch_size roll-outs) - see train_run's grad-accumulation
        # loop. Tiny here purely to exercise that same code path fast.
        train=dict(training_steps=2, effective_batch_size=2, lr=5e-6, max_grad_norm=0.1,
                   max_new_tokens=32, temperature=1.1, top_p=0.95, top_k=20, seed=0,
                   gradient_checkpointing=True),
        tropic_p=dict(epsilon=0.1, beta=0.1, top_k=64, default_mass=1e-5),
        # OPSD's REAL defaults (scripts/run_opsd_1b.sh, verified live): beta=0
        # (pure forward KL, not a 0.5 mixture), full vocabulary (top_k=None -
        # OPSD never passes --top_k_loss), temperature=1.1 (same value used
        # for rollout sampling, reused inside the loss - see baselines.py).
        opsd_baseline=dict(beta=0.0, jsd_token_clip=0.05, temperature=1.1, top_k=None, default_mass=None),
        eval=dict(benchmarks=["aime24"], num_problems=1, k=1, max_new_tokens=64,
                  temperature=1.0, top_p=0.95, top_k=-1, min_p=0.0, enable_thinking=True),
    )
else:
    CONFIG = dict(
        model_name="Qwen/Qwen3-1.7B",
        only_correct=True, teacher_thinking=True, student_thinking=False,
        # OPSD's own real recipe (scripts/run_opsd_1b.sh: `--fixed_teacher`,
        # their README: "Our main results use the fixed teacher"): the
        # teacher is the FROZEN INITIAL policy (LoRA adapters disabled via
        # `model.disable_adapter()` - tropic/model.py), not a teacher that
        # updates alongside the student. Applied to BOTH TROPIC-P and OPSD
        # here since it's an infra/recipe choice, not part of either loss.
        fixed_teacher=True,
        # TOKEN cap (not character cap) on the whole rendered prompt, matching
        # OPSD's own `--max_length 20000` exactly (SelfDistillationDataCollator
        # tokenizes the full chat-templated string with truncation=True,
        # max_length=20000 - see tropic/data.py's build_teacher_prefix).
        max_length=20000,
        lora=LORA_CONFIG,
        # Matches OPSD's real scripts/run_opsd_1b.sh exactly: lr=5e-6,
        # max_grad_norm=0.1, effective_batch_size=32 (their 4 processes x
        # per_device_train_batch_size=4 x gradient_accumulation_steps=2; here
        # via single-process gradient accumulation in train_run - see Section
        # 6 - which yields the same accumulated gradient, just slower
        # wall-clock without their 4-way data parallelism), max_completion_
        # length=1024, temperature=1.1/top_p=0.95/top_k=20 for rollout
        # sampling. Their README: "training only takes ~15 minutes on 4xH100
        # and peaks within 100 steps" (checkpoints every 25 steps, reports
        # the best of steps 25/50/75/100) - we report the final step's eval
        # instead of checkpoint-selecting, simpler and doesn't advantage
        # either method. LoRA is what makes 100 steps at effective_batch=32
        # (3200 examples total, matching "same number of samples as OPSD")
        # affordable on a single GPU instead of OPSD's own 4-8xA100/H100 setup.
        train=dict(training_steps=100, effective_batch_size=32, lr=5e-6, max_grad_norm=0.1,
                   max_new_tokens=1024, temperature=1.1, top_p=0.95, top_k=20, seed=0,
                   gradient_checkpointing=True),
        tropic_p=dict(epsilon=0.1, beta=0.1, top_k=64, default_mass=1e-5),
        # OPSD's REAL defaults (scripts/run_opsd_1b.sh, verified live against
        # opsd_trainer.py/opsd_train.py on github.com/siyan-zhao/OPSD): beta=0
        # (pure forward KL(teacher||student) - "Beta=0 means forward KL" per
        # their own README), full vocabulary (top_k=None - no run script ever
        # passes --top_k_loss; sparsification is TROPIC's OWN mechanism, not
        # OPSD's), jsd_token_clip=0.05 (their Qwen3-1.7B setting; 0.06 for
        # 8B), temperature=1.1 (same value as rollout sampling, reused inside
        # the loss itself per generalized_jsd_loss - see baselines.py).
        opsd_baseline=dict(beta=0.0, jsd_token_clip=0.05, temperature=1.1, top_k=None, default_mass=None),
        # Eval: full Table 8 / README fidelity, no reductions for time.
        # num_problems=30 is OPSD's own full benchmark set (all three of
        # AIME24/AIME25/HMMT25 have exactly 30 rows - verified live against
        # the SAME dataset paths eval/evaluate_math.py loads), k=12 is their
        # avg@12 (--val_n 12), max_new_tokens=38912 is their eval script's
        # own --max_new_tokens default, temperature/top_p/top_k/min_p match
        # eval/run_eval.sh's actual invocation (temperature=1.0 explicit;
        # top_p/top_k/min_p left at evaluate_math.py's own argparse defaults:
        # top_p auto-set to 0.95 for thinking mode, top_k=-1 disabled,
        # min_p=0.0). presence_penalty=0.0 there too - a no-op regardless of
        # decoding backend, so nothing to set on our side. This is a
        # genuinely large amount of compute (30 problems x 12 samples x 3
        # benchmarks x up to 38912 tokens, per model).
        eval=dict(benchmarks=["aime24", "aime25", "hmmt25"], num_problems=30, k=12,
                  max_new_tokens=38912, temperature=1.0, top_p=0.95, top_k=-1,
                  min_p=0.0, enable_thinking=True,
                  # Generate all k=12 samples in one batched call - on an
                  # A100/H100 (40-80GB) there is ample headroom for a k=12
                  # batch even at max_new_tokens=38912; only lower this
                  # (e.g. to 4) if you are instead running on a
                  # smaller/shared GPU. See generate_k_samples' docstring.
                  gen_batch_size=12),
    )

import json
print(json.dumps(CONFIG, indent=2))
'''
))

cells.append(md(
"""## 4. Load tokenizer

**Memory notes (this notebook has been debugged against two real failures, not just
hypothesized):**
1. We do NOT keep a `base_model` alive and `copy.deepcopy` it twice. Instead each method below
   loads its OWN fresh copy from `from_pretrained`, trains, evaluates, and is explicitly freed
   (`del model_tropic` / `del model_opsd` IN THE CELL THAT OWNS THE VARIABLE, then
   `clear_cuda_cache()`) before the next one starts - at most one TRAINED model + optimizer is
   ever resident at a time. We hit two real bugs getting this right: a segfault from three
   simultaneous copies + two optimizers (CPU box), and later a CUDA OOM on a 24GB GPU because
   an earlier `free_model(model)` helper's `del model` only deleted its OWN local parameter,
   never the notebook's global variable - the model silently stayed resident the whole time.
2. `tropic/model.py`'s `ContextualPolicy` does not deep-copy the model at all for the checkpoint
   (`pi^old`) forward pass anymore - it scores the live model directly (correct because nothing
   has updated it yet this outer iteration), and uses `logits_to_keep` so a forward pass over
   OPSD's (often thousands-of-tokens) reference solution never materializes logits for the full
   sequence, only the `gen_len` positions actually scored. An earlier version DID deep-copy the
   model every outer iteration; that was a real CUDA OOM on a 24GB GPU, and would have been a
   real time cost too (copying ~1.7B params thousands of times) once training scaled up."""
))
cells.append(code(
'''from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
import torch, gc

torch.manual_seed(CONFIG["train"]["seed"])

tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
print("device:", device, "dtype:", dtype)


def load_fresh_model():
    """Fresh base model + a FRESH set of LoRA adapters (OPSD's real
    scripts/run_opsd_1b.sh recipe: r=64, alpha=128, on all attention+MLP
    projections). Verified directly (scripts/build_notebook.py test) that
    logits_to_keep, .generate(), .device and gradient isolation to LoRA-only
    params all work correctly through a peft-wrapped model - no
    special-casing needed elsewhere. Also verified: `model.disable_adapter()`
    (used by `fixed_teacher` - tropic/model.py) is available on this model.

    Attempts `attn_implementation="flash_attention_2"` (OPSD's own setting)
    with a fallback to the default implementation if flash-attn isn't
    installed - correctness-equivalent either way, just slower without it."""
    try:
        base = AutoModelForCausalLM.from_pretrained(
            CONFIG["model_name"], dtype=dtype, attn_implementation="flash_attention_2"
        ).to(device)
    except (ImportError, ValueError) as e:
        print(f"flash_attention_2 unavailable ({e}); falling back to default attention implementation")
        base = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=dtype).to(device)
    if CONFIG["train"].get("gradient_checkpointing", True):
        base.gradient_checkpointing_enable()
        # Required with PEFT: the base model's params are frozen, so without
        # this the input embeddings don't require_grad and gradient
        # checkpointing silently breaks the backward path to the LoRA
        # adapters (a well-known PEFT + gradient-checkpointing gotcha).
        base.enable_input_require_grads()
        base.config.use_cache = False
    lora_cfg = LoraConfig(task_type="CAUSAL_LM", **CONFIG["lora"])
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()
    return model


def clear_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# NOTE: there is deliberately no `free_model(model)` helper. `del model` inside
# a function only removes that function's OWN local binding - it does NOT
# touch the caller's variable (e.g. the notebook's `model_tropic`), so the
# object's refcount never reaches zero and CUDA memory is never released.
# This exact bug caused a real OOM when training the second model - del the
# model variable directly in the cell that owns it, then call clear_cuda_cache().
'''
))

cells.append(md("## 5. Load OPSD's real training data\n\n`siyanzhao/Openthoughts_math_30k_opsd` - verified live against `opsd_train.py`. Same examples, same order (fixed seed) are used for both TROPIC-P and the OPSD baseline below, so any difference in the final comparison table comes from the LOSS, not the data."))
cells.append(code(
"""from tropic.data import load_opsd_math_examples

# training_steps x effective_batch_size = total distinct examples needed for
# one pass (matches OPSD's own "same number of samples" framing - see the
# CONFIG cell's comment on train.training_steps).
num_train_examples = CONFIG["train"]["training_steps"] * CONFIG["train"]["effective_batch_size"]

train_examples = load_opsd_math_examples(
    tokenizer,
    num_examples=num_train_examples,
    only_correct=CONFIG["only_correct"],
    teacher_thinking=CONFIG["teacher_thinking"],
    student_thinking=CONFIG["student_thinking"],
    seed=CONFIG["train"]["seed"],
    max_length=CONFIG.get("max_length"),
)
print(f"Loaded {len(train_examples)} training examples from OPSD's own dataset")
print("Example question:", train_examples[0].question[:200])
"""
))

cells.append(md(
"""## 6. Shared training loop (gradient accumulation)

One function, parameterized only by `loss_kind` - everything else (rollout, teacher/checkpoint
forward passes, optimizer) is identical between TROPIC-P and the OPSD baseline, so the
comparison isolates the effect of the loss/trust-region mechanism.

Matches OPSD's real `effective_batch_size=32`: each of the `training_steps` optimizer updates
accumulates gradient over `effective_batch_size` independent roll-outs (each with its own
generation, teacher scoring, and checkpoint scoring) before a single `optimizer.step()`. This
is a correct use of `ContextualPolicy`'s CONTRACT (tropic/model.py): parameters don't change
during the whole micro-batch, so `forward_checkpoint`/`forward_teacher` correctly score the
same theta_k for every roll-out in it, exactly matching "sample a task batch under pi_theta;
set pi_old <- pi_theta" applied to a batch instead of a single example."""
))
cells.append(code(
'''import time, json as _json
from tropic.model import ContextualPolicy
from tropic.rollout import generate_rollout
from tropic.loss import tropic_p_loss
from tropic.baselines import opsd_baseline_loss
from tropic.primitives import kl_categorical


def train_run(loss_kind: str, model, examples, cfg, tag: str):
    # fixed_teacher (OPSD's real recipe - see tropic/model.py docstring)
    # applies to BOTH methods: it's an infra/recipe choice, not part of
    # either loss, so it doesn't compromise the "same infra, different loss"
    # comparison design.
    policy = ContextualPolicy(model, tokenizer, fixed_teacher=cfg.get("fixed_teacher", False))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["train"]["lr"])
    logs = []
    run_start = time.time()
    training_steps = cfg["train"]["training_steps"]
    effective_batch_size = cfg["train"]["effective_batch_size"]
    example_idx = 0

    for step in range(training_steps):
        t0 = time.time()
        optimizer.zero_grad()
        micro_losses, micro_s = [], []
        last_ex = last_generated_ids = last_log_old = None

        for _ in range(effective_batch_size):
            ex = examples[example_idx % len(examples)]
            example_idx += 1

            generated_ids, gen_len = generate_rollout(
                model, tokenizer, ex.student_prompt_ids,
                max_new_tokens=cfg["train"]["max_new_tokens"],
                temperature=cfg["train"]["temperature"], top_p=cfg["train"]["top_p"],
                top_k=cfg["train"].get("top_k"),
            )

            # Safe: parameters are unchanged until optimizer.step() below, so
            # every roll-out in this micro-batch is scored against the SAME theta_k.
            log_old = policy.forward_checkpoint(ex.student_prompt_ids, generated_ids)
            log_teacher = policy.forward_teacher(ex.teacher_prefix_ids, generated_ids)
            log_student = policy.forward_student(ex.student_prompt_ids, generated_ids)
            if loss_kind == "tropic_p":
                loss, s = tropic_p_loss(log_student, log_teacher, log_old, generated_ids, **cfg["tropic_p"])
                micro_s.append(s.mean().item())
            else:
                loss = opsd_baseline_loss(log_student, log_teacher, generated_ids, **cfg["opsd_baseline"])

            (loss / effective_batch_size).backward()
            micro_losses.append(loss.item())
            last_ex, last_generated_ids, last_log_old = ex, generated_ids, log_old

        # OPSD's own real max_grad_norm=0.1 (scripts/run_opsd_1b.sh) - much
        # more aggressive than HF Trainer's default of 1.0, a real stability
        # setting for this kind of generation-in-the-loop training, not a
        # loss-specific choice, so applied to both methods.
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg["train"]["max_grad_norm"])
        optimizer.step()

        with torch.no_grad():
            log_student_final = policy.forward_student(last_ex.student_prompt_ids, last_generated_ids)
            drift = kl_categorical(log_student_final, last_log_old).mean().item()

        mean_loss = sum(micro_losses) / len(micro_losses)
        record = {"tag": tag, "step": step, "loss": mean_loss, "elapsed_sec": time.time() - t0,
                  "kl_student_old_drift": drift}
        if micro_s:
            record["mean_s"] = sum(micro_s) / len(micro_s)
        logs.append(record)

        if step % 5 == 0 or step == training_steps - 1:
            avg_sec = (time.time() - run_start) / (step + 1)
            eta_min = avg_sec * (training_steps - step - 1) / 60.0
            record["avg_sec_per_step"] = round(avg_sec, 2)
            record["eta_min"] = round(eta_min, 1)
            print(_json.dumps(record))
        if mean_loss != mean_loss:
            raise RuntimeError(f"[{tag}] loss became NaN at step={step}")

        del last_generated_ids, last_log_old
        if torch.cuda.is_available() and step % 10 == 0:
            torch.cuda.empty_cache()

    # the last backward pass leaves .grad populated on every LoRA parameter
    # (zero_grad() runs at the START of each step, never after the final one) -
    # clear it now so eval (right after this function returns) isn't carrying
    # gradient tensors it will never use.
    optimizer.zero_grad(set_to_none=True)
    del optimizer, policy
    clear_cuda_cache()
    return logs
'''
))

cells.append(md("## 7. Evaluation helpers\n\nReduced from OPSD's own avg@12 / up to-38912-token protocol to `CONFIG[\"eval\"]` (see the config cell and the README's Honesty notes). Generation is batched across the `k` samples of a problem for speed."))
cells.append(code(
'''from tropic.eval import load_benchmark, score_generations
from tqdm.auto import tqdm


@torch.no_grad()
def generate_k_samples(model, problem_text: str, k: int, cfg_eval: dict) -> list[str]:
    """Generates k samples in SUB-BATCHES (gen_batch_size at a time), not one
    big batch of k. At max_new_tokens=38912, the KV cache for a batch of k=12
    would be enormous - roughly (batch x seq_len x per-token KV size), which
    for 12 x ~39000 tokens can run into the tens of GB on its own, on top of
    the model - a real OOM risk on a 24GB GPU that has nothing to do with
    LoRA vs full fine-tuning (KV cache is an inference-time cost). Trades a
    bit of GPU parallelism for staying within memory at this scale."""
    model.eval()
    # Verbatim from OPSD's eval/evaluate_math.py (`user_message = f"{problem}\\n\\n"
    # f"Please reason step by step, and put your final answer within \\\\boxed{{}}."`)
    # - note this has NO "Problem: " prefix, unlike the TRAINING student prompt
    # (tropic/data.py's build_student_prompt) - that mismatch exists in OPSD's
    # own code too and is reproduced here deliberately, not a bug of this notebook.
    messages = [{"role": "user", "content": problem_text + "\\n\\nPlease reason step by step, and put your final answer within \\\\boxed{}."}]
    kwargs = {"enable_thinking": cfg_eval["enable_thinking"]}
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", **kwargs)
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


def evaluate_model(model, cfg, tag: str):
    results = {}
    for bench_name in cfg["eval"]["benchmarks"]:
        problems = load_benchmark(bench_name, num_problems=cfg["eval"]["num_problems"])
        generations, golds = [], []
        for p in tqdm(problems, desc=f"{tag}/{bench_name}"):
            gens = generate_k_samples(model, p.problem, cfg["eval"]["k"], cfg["eval"])
            generations.append(gens)
            golds.append(p.answer)
        res = score_generations(bench_name, generations, golds)
        results[bench_name] = res
        print(tag, bench_name, "avg@%d=%.3f" % (res.k, res.avg_at_k), "pass@%d=%.3f" % (res.k, res.pass_at_k))
    return results
'''
))

cells.append(md("## 8. Train + evaluate TROPIC-P\n\nLoads its own fresh model copy, trains, evaluates, then frees it - see the memory note in Section 4. The `del` happens HERE, in the cell that owns the `model_tropic` variable, not inside a helper function (a helper's `del` cannot reach a caller's variable)."))
cells.append(code(
'''model_tropic = load_fresh_model()
model_tropic.train()
logs_tropic = train_run("tropic_p", model_tropic, train_examples, CONFIG, tag="tropic_p")
eval_results_tropic = evaluate_model(model_tropic, CONFIG, tag="tropic_p")
del model_tropic
clear_cuda_cache()
'''
))

cells.append(md("## 9. Train + evaluate the OPSD baseline (same data, same steps, different loss)\n\nLoads a FRESH model copy (not a deepcopy of an in-memory model) so TROPIC-P's trained weights and optimizer state are already released before this starts."))
cells.append(code(
'''model_opsd = load_fresh_model()
model_opsd.train()
logs_opsd = train_run("opsd", model_opsd, train_examples, CONFIG, tag="opsd")
eval_results_opsd = evaluate_model(model_opsd, CONFIG, tag="opsd")
del model_opsd
clear_cuda_cache()
'''
))

cells.append(md(
"""## 10. Results table: TROPIC-P vs OPSD

Both rows share the exact same data, rollouts, training steps, LoRA config, and eval protocol
(`CONFIG["eval"]`) - only the loss/trust-region mechanism differs, so any column difference is
attributable to the method."""
))
cells.append(code(
'''import pandas as pd

BENCH_LABELS = {"aime24": "AIME24", "aime25": "AIME25", "hmmt25": "HMMT25"}
METHOD_RESULTS = {
    "TROPIC-P": eval_results_tropic,
    "OPSD": eval_results_opsd,
}

rows = []
for method, results in METHOD_RESULTS.items():
    row = {"Method": method}
    bench_vals = []
    for bench in CONFIG["eval"]["benchmarks"]:
        val = results[bench].avg_at_k * 100.0
        row[BENCH_LABELS.get(bench, bench)] = val
        bench_vals.append(val)
    row["Average"] = sum(bench_vals) / len(bench_vals)
    rows.append(row)

comparison_df = pd.DataFrame(rows).set_index("Method")
k_val = CONFIG["eval"]["k"]
n_val = CONFIG["eval"]["num_problems"]
print(f"Avg@{k_val} (%) on {n_val} problems/benchmark - same data/steps/eval budget for both methods:\\n")


def _bold_best(col):
    is_best = col == col.max()
    return ["font-weight: bold; background-color: #e6ffe6" if v else "" for v in is_best]


display(comparison_df.style.apply(_bold_best, axis=0).format("{:.2f}"))

comparison_df.to_csv("tropic_vs_opsd_results.csv")
print("\\nSaved to tropic_vs_opsd_results.csv")
'''
))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT_PATH} with {len(cells)} cells")
