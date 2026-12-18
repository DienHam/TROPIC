"""The SDPO baseline (Hubotter et al., 2026), following its reference implementation.

The teacher is the current policy itself (a moving teacher) prompted with the problem and a correct rollout
from the same group as feedback; only the failed rollouts of a group are distilled, with a generalized JSD
over the top-K tokens of the student plus a tail bucket.
"""
from __future__ import annotations

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from tropic.opsd import generalized_jsd_pointwise
from tropic.chat_prompt import BOXED_INSTRUCTION, render_chat_prompt
from tropic.primitives import apply_sparse_mask, build_shared_topk_mask


def build_sdpo_self_teacher_prefix(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    successful_previous_rollout: str | None,
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    """Self-teacher context: the problem and a correct rollout of the same group."""
    solution_block = (
        f"Correct solution:\n{successful_previous_rollout}\n\n" if successful_previous_rollout else ""
    )
    content = (
        f"Problem: {question}\n\n"
        f"{solution_block}"
        f"Correctly solve the original question. {BOXED_INSTRUCTION}"
    )
    return render_chat_prompt(tokenizer, content, enable_thinking, max_length, empty_think_suffix)


def sdpo_loss(
    log_student: Tensor,
    log_teacher: Tensor,
    generated_ids: Tensor,
    top_k: int,
    default_mass: float,
    alpha: float = 0.5,
) -> Tensor:
    """SDPO loss of one rollout: generalized JSD (weight `alpha`) between student and self-teacher over the
    top-K tokens of the student plus a tail bucket, averaged over positions."""
    assert not log_teacher.requires_grad, "the self-teacher pass must carry no gradient"
    log_teacher = log_teacher.detach()

    mask = build_shared_topk_mask(log_student.detach(), generated_ids, top_k)
    log_student_sp = apply_sparse_mask(log_student, mask, default_mass)
    log_teacher_sp = apply_sparse_mask(log_teacher, mask, default_mass)

    per_token = generalized_jsd_pointwise(log_student_sp, log_teacher_sp, beta=alpha).sum(dim=-1)
    return per_token.mean()
