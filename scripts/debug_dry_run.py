"""Runs the exact same DRY_RUN=True logic as notebooks/TROPIC_vs_OPSD.ipynb
(LoRA + gradient-accumulation training loop), as a plain script with a
print+flush before/after every major step, so progress is visible in real
time instead of guessing from tasklist memory numbers.
"""
import time
import gc

t_start = time.time()


def tick(label):
    print(f"[{time.time() - t_start:7.1f}s] {label}", flush=True)


tick("import torch/transformers/datasets/peft")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

tick("imports done")

LORA_CONFIG = dict(
    r=8, lora_alpha=16,  # small rank for a fast CPU smoke test; real run uses r=64/alpha=128
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

CONFIG = dict(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",  # CPU-friendly stand-in for Qwen3-1.7B
    only_correct=True, teacher_thinking=True, student_thinking=False,
    fixed_teacher=True,  # OPSD's own real recipe - see tropic/model.py docstring
    max_length=300,  # TOKEN cap on the whole rendered prompt (OPSD's own --max_length=20000 for real runs)
    lora=LORA_CONFIG,
    train=dict(training_steps=2, effective_batch_size=2, lr=5e-6, max_grad_norm=0.1,
               max_new_tokens=16, temperature=1.1, top_p=0.95, top_k=20, seed=0,
               gradient_checkpointing=True),
    tropic_p=dict(epsilon=0.1, beta=0.1, top_k=64, default_mass=1e-5),
    # OPSD's REAL defaults (scripts/run_opsd_1b.sh, verified live): beta=0
    # (pure forward KL), full vocabulary (top_k=None), temperature=1.1.
    opsd_baseline=dict(beta=0.0, jsd_token_clip=0.05, temperature=1.1, top_k=None, default_mass=None),
    eval=dict(benchmarks=["aime24"], num_problems=1, k=1, max_new_tokens=32,
              temperature=1.0, top_p=0.95, top_k=-1, min_p=0.0, enable_thinking=True),
)

tick("loading tokenizer")
tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
tick("tokenizer loaded")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
tick(f"device={device} dtype={dtype}")


def load_fresh_model():
    try:
        base = AutoModelForCausalLM.from_pretrained(
            CONFIG["model_name"], dtype=dtype, attn_implementation="flash_attention_2"
        ).to(device)
    except (ImportError, ValueError) as e:
        tick(f"flash_attention_2 unavailable ({e}); falling back to default attention implementation")
        base = AutoModelForCausalLM.from_pretrained(CONFIG["model_name"], dtype=dtype).to(device)
    if CONFIG["train"].get("gradient_checkpointing", True):
        base.gradient_checkpointing_enable()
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


from tropic.data import load_opsd_math_examples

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
from tropic.loss import tropic_p_loss
from tropic.baselines import opsd_baseline_loss
from tropic.primitives import kl_categorical
from tropic.eval import load_benchmark, score_generations


def train_run(loss_kind, model, examples, cfg, tag):
    policy = ContextualPolicy(model, tokenizer, fixed_teacher=cfg.get("fixed_teacher", False))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    tick(f"[{tag}] optimizer over {n_trainable} trainable params")
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg["train"]["lr"])
    training_steps = cfg["train"]["training_steps"]
    effective_batch_size = cfg["train"]["effective_batch_size"]
    example_idx = 0

    for step in range(training_steps):
        optimizer.zero_grad()
        micro_losses, micro_s = [], []
        last_ex = last_generated_ids = last_log_old = None

        for micro in range(effective_batch_size):
            ex = examples[example_idx % len(examples)]
            example_idx += 1
            tick(f"[{tag}] step={step} micro={micro} generating rollout")
            generated_ids, gen_len = generate_rollout(
                model, tokenizer, ex.student_prompt_ids,
                max_new_tokens=cfg["train"]["max_new_tokens"],
                temperature=cfg["train"]["temperature"], top_p=cfg["train"]["top_p"],
                top_k=cfg["train"].get("top_k"),
            )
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
            tick(f"[{tag}] step={step} micro={micro} loss={loss.item():.4f}")

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg["train"]["max_grad_norm"])
        optimizer.step()

        with torch.no_grad():
            log_student_final = policy.forward_student(last_ex.student_prompt_ids, last_generated_ids)
            drift = kl_categorical(log_student_final, last_log_old).mean().item()

        mean_loss = sum(micro_losses) / len(micro_losses)
        tick(f"[{tag}] step={step} DONE mean_loss={mean_loss:.4f} drift={drift:.6f}"
             + (f" mean_s={sum(micro_s)/len(micro_s):.4f}" if micro_s else ""))
        if mean_loss != mean_loss:
            raise RuntimeError(f"[{tag}] loss became NaN at step={step}")

    optimizer.zero_grad(set_to_none=True)
    del optimizer, policy
    clear_cuda_cache()
    tick(f"[{tag}] training done")


@torch.no_grad()
def generate_k_samples(model, problem_text, k, cfg_eval):
    """Generates k samples in sub-batches of gen_batch_size (default k, i.e. one
    batch) - mirrors notebooks/TROPIC_vs_OPSD.ipynb exactly, see its docstring
    for why (KV-cache size at very large max_new_tokens)."""
    model.eval()
    # Verbatim from OPSD's eval/evaluate_math.py - no "Problem: " prefix here,
    # unlike the training student prompt (see tropic/data.py's docstring).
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


def evaluate_model(model, cfg, tag):
    results = {}
    for bench_name in cfg["eval"]["benchmarks"]:
        problems = load_benchmark(bench_name, num_problems=cfg["eval"]["num_problems"])
        generations, golds = [], []
        for p in problems:
            tick(f"[{tag}] eval generating for problem {p.problem_id}")
            gens = generate_k_samples(model, p.problem, cfg["eval"]["k"], cfg["eval"])
            generations.append(gens)
            golds.append(p.answer)
        res = score_generations(bench_name, generations, golds)
        results[bench_name] = res
        tick(f"[{tag}] {bench_name} avg@{res.k}={res.avg_at_k:.3f} pass@{res.k}={res.pass_at_k:.3f}")
    return results


tick("=== TROPIC-P: load (with LoRA), train, eval, free ===")
model_tropic = load_fresh_model()
tick("model_tropic loaded")
model_tropic.train()
train_run("tropic_p", model_tropic, train_examples, CONFIG, "tropic_p")
eval_results_tropic = evaluate_model(model_tropic, CONFIG, "tropic_p")
del model_tropic
clear_cuda_cache()
tick("model_tropic freed")

tick("=== OPSD baseline: load (with LoRA), train, eval, free ===")
model_opsd = load_fresh_model()
tick("model_opsd loaded")
model_opsd.train()
train_run("opsd", model_opsd, train_examples, CONFIG, "opsd")
eval_results_opsd = evaluate_model(model_opsd, CONFIG, "opsd")
del model_opsd
clear_cuda_cache()
tick("model_opsd freed")

tick("ALL DONE")
print("eval_results_tropic:", {k: (v.avg_at_k, v.pass_at_k) for k, v in eval_results_tropic.items()})
print("eval_results_opsd:", {k: (v.avg_at_k, v.pass_at_k) for k, v in eval_results_opsd.items()})
