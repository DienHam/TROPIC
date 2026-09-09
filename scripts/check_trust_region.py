"""Ad-hoc verification (not part of the plan's phases): does the KL-ball
projection actually bound how far the student can drift from the checkpoint
as we let the inner loop converge harder, compared to an unconstrained
(epsilon=100) ablation? Fixes ONE rollout and sweeps inner_epochs so the
distillation term L1 in Proposition 5 gets pushed toward 0, which should
make TV(student, old) approach sqrt(epsilon/2) for a real trust region and
keep growing for the unconstrained ablation.
"""
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tropic.data import load_gsm8k_examples
from tropic.loss import tropic_p_loss
from tropic.model import ContextualPolicy
from tropic.primitives import apply_sparse_mask, build_shared_topk_mask, kl_categorical, total_variation
from tropic.rollout import generate_rollout

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
INNER_EPOCH_GRID = [1, 2, 4, 8, 16]


def run(epsilon: float, seed: int = 7, max_new_tokens: int = 16, lr: float = 1e-5, top_k: int = 64, default_mass: float = 1e-5):
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    model.train()

    examples = load_gsm8k_examples(tokenizer, num_examples=1, seed=seed)
    ex = examples[0]

    policy = ContextualPolicy(model, tokenizer)
    generated_ids, _ = generate_rollout(model, tokenizer, ex.student_prompt_ids, max_new_tokens=max_new_tokens)

    log_old = policy.forward_checkpoint(ex.student_prompt_ids, generated_ids)
    log_teacher = policy.forward_teacher(ex.teacher_prefix_ids, generated_ids)
    kl_teacher_old = kl_categorical(log_teacher, log_old).mean().item()

    # SAME sparse mask/space that tropic_p_loss uses internally, so the TV we
    # measure here lives in the same probability space as the L1 in the loss
    # - otherwise Prop. 5 (stated on one shared support) is not being tested
    # fairly against a full-vocabulary TV.
    mask = build_shared_topk_mask(log_old, generated_ids, top_k)
    log_old_sp = apply_sparse_mask(log_old, mask, default_mass)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    results = []
    prev_grid = 0
    for target_epochs in INNER_EPOCH_GRID:
        for _ in range(target_epochs - prev_grid):
            log_student = policy.forward_student(ex.student_prompt_ids, generated_ids)
            loss, s = tropic_p_loss(
                log_student, log_teacher, log_old, generated_ids,
                epsilon=epsilon, beta=0.1, top_k=top_k, default_mass=default_mass,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        prev_grid = target_epochs

        # Re-evaluate L1 and TV on the SAME (post-update) student snapshot -
        # Proposition 5 is an instantaneous inequality about one pi^S, not a
        # claim about what a gradient step does; comparing a pre-step loss to
        # a post-step drift (as an earlier version of this script did) is an
        # apples-to-oranges off-by-one and can spuriously look like a violation.
        with torch.no_grad():
            log_student_eval = policy.forward_student(ex.student_prompt_ids, generated_ids)
            log_student_eval_sp = apply_sparse_mask(log_student_eval, mask, default_mass)
            log_pi_eps_sp, s_eval = None, None
            from tropic.primitives import project_to_kl_ball, skewed_reverse_kl

            log_teacher_sp = apply_sparse_mask(log_teacher, mask, default_mass)
            log_pi_eps_sp, s_eval = project_to_kl_ball(log_teacher_sp, log_old_sp, epsilon)
            l1_consistent = skewed_reverse_kl(log_student_eval_sp, log_pi_eps_sp, 0.1).mean().item()
            drift_tv = total_variation(log_student_eval_sp, log_old_sp).mean().item()
            drift_kl = kl_categorical(log_student_eval_sp, log_old_sp).mean().item()
        results.append(
            {
                "inner_epochs": target_epochs,
                "loss(L1)_pre_last_step": loss.item(),
                "loss(L1)_post_step_consistent": l1_consistent,
                "mean_s": s_eval.mean().item(),
                "tv_student_old_sparse": drift_tv,
                "kl_student_old_sparse": drift_kl,
            }
        )
    return kl_teacher_old, results


if __name__ == "__main__":
    import math

    beta = 0.1
    for epsilon in (0.05, 100.0):
        kl_teacher_old, results = run(epsilon)
        print(f"\n=== epsilon={epsilon}  (KL(teacher||old) at rollout time = {kl_teacher_old:.4f}) ===")
        asymptote = math.sqrt(epsilon / 2.0)
        print(f"Proposition 5 asymptotic bound as L1->0: sqrt(epsilon/2) = {asymptote:.4f}")
        for r in results:
            rhs = (1.0 / (1.0 - beta)) * math.sqrt(max(r["loss(L1)_post_step_consistent"], 0.0) / 2.0) + asymptote
            r["prop5_rhs_bound"] = rhs
            r["prop5_holds"] = r["tv_student_old_sparse"] <= rhs + 1e-6
            print(json.dumps(r), flush=True)
