"""The TROPIC objective, Eq. (8): skewed reverse KL toward the projected debiased teacher, over the top-K
tokens of pi^old plus a tail bucket."""
from __future__ import annotations

import torch
from torch import Tensor

from tropic.primitives import (
    apply_sparse_mask,
    build_shared_topk_mask,
    debias_logits,
    normalize_log,
    project_to_kl_ball,
    skewed_reverse_kl,
)


def tropic_loss(
    log_student: Tensor,
    log_teacher: Tensor,
    log_old: Tensor,
    generated_ids: Tensor,
    epsilon: float,
    beta: float,
    top_k: int,
    default_mass: float,
    alpha: float = 0.0,
    teacher_context_only_logits: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Loss of one rollout and the step size s_t of every position.

    log_student: [T, V] student log-probabilities (with gradient).
    log_teacher: [T, V] teacher with problem and reference; raw logits when alpha > 0, else log-probabilities.
    log_old:     [T, V] cached log-probabilities of the policy that sampled the rollout.
    teacher_context_only_logits: [T, V] teacher logits with the problem emptied (needed when alpha > 0).

    Steps: debias the teacher (Eq. (4)); restrict student, teacher and pi^old to the top-K tokens of pi^old
    plus a tail bucket; project the teacher onto the KL ball of radius epsilon (Eqs. (5)-(6)); return the
    mean over positions of the skewed reverse KL to this fixed target (Eqs. (7)-(8)).
    """
    assert log_teacher.requires_grad is False, "the teacher pass must carry no gradient"
    assert log_old.requires_grad is False, "pi^old must be cached without gradient"
    log_teacher = log_teacher.detach()
    log_old = log_old.detach()

    if alpha > 0.0:
        assert teacher_context_only_logits is not None, (
            "alpha > 0 needs teacher_context_only_logits, the reference-only teacher logits of Eq. (4)"
        )
        assert teacher_context_only_logits.requires_grad is False, (
            "teacher_context_only_logits must carry no gradient"
        )
        teacher_context_only_logits = teacher_context_only_logits.detach()
        log_teacher = normalize_log(debias_logits(log_teacher, teacher_context_only_logits, alpha))

    mask = build_shared_topk_mask(log_old, generated_ids, top_k)

    log_student_sp = apply_sparse_mask(log_student, mask, default_mass)
    log_teacher_sp = apply_sparse_mask(log_teacher, mask, default_mass)
    log_old_sp = apply_sparse_mask(log_old, mask, default_mass)

    log_pi_eps, s = project_to_kl_ball(log_teacher_sp, log_old_sp, epsilon)
    log_pi_eps = log_pi_eps.detach()
    assert log_pi_eps.requires_grad is False

    per_token = skewed_reverse_kl(log_student_sp, log_pi_eps, beta)
    loss = per_token.mean()
    return loss, s


@torch.no_grad()
def privileged_gap(log_old: Tensor, log_teacher: Tensor) -> Tensor:
    """G_k: mean total variation between pi^old and the (debiased) teacher; logged, not used by the loss."""
    from tropic.primitives import total_variation

    return total_variation(log_old, log_teacher).mean()
