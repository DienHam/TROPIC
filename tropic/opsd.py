"""The OPSD baseline loss (Zhao et al., 2026), as in its official training scripts: generalized JSD between
student and frozen privileged teacher over the full vocabulary, with temperature 1.1 inside the loss, each
vocabulary entry clipped at `jsd_token_clip` before the sum (beta = 0 is the forward KL)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def generalized_jsd_pointwise(log_student: Tensor, log_teacher: Tensor, beta: float) -> Tensor:
    """Per-entry generalized JSD [..., V]; beta = 0 is KL(teacher || student), beta = 1 is KL(student || teacher)."""
    if beta == 0.0:
        return log_teacher.exp() * (log_teacher - log_student)
    if beta == 1.0:
        return log_student.exp() * (log_student - log_teacher)

    beta_t = torch.as_tensor(beta, dtype=log_student.dtype, device=log_student.device)
    log_mixture = torch.logsumexp(
        torch.stack([log_student + torch.log1p(-beta_t), log_teacher + torch.log(beta_t)], dim=0), dim=0
    )
    kl_teacher_pt = log_teacher.exp() * (log_teacher - log_mixture)
    kl_student_pt = log_student.exp() * (log_student - log_mixture)
    return beta * kl_teacher_pt + (1.0 - beta) * kl_student_pt


def opsd_loss(
    log_student: Tensor,
    log_teacher: Tensor,
    generated_ids: Tensor,
    beta: float = 0.0,
    jsd_token_clip: float | None = 0.05,
    temperature: float = 1.1,
    top_k: int | None = None,
    default_mass: float | None = None,
) -> Tensor:
    """OPSD loss of one rollout: mean over positions of the clipped per-token divergence (Eq. (1)).

    `log_teacher` must carry no gradient. `top_k=None` (default) uses the full vocabulary, as OPSD does.
    """
    assert log_teacher.requires_grad is False
    log_teacher = log_teacher.detach()

    log_student_t = F.log_softmax(log_student / temperature, dim=-1)
    log_teacher_t = F.log_softmax(log_teacher / temperature, dim=-1)

    if top_k is not None:
        from tropic.primitives import apply_sparse_mask, build_shared_topk_mask

        mask = build_shared_topk_mask(log_teacher_t, generated_ids, top_k)
        log_student_t = apply_sparse_mask(log_student_t, mask, default_mass)
        log_teacher_t = apply_sparse_mask(log_teacher_t, mask, default_mass)

    jsd_pointwise = generalized_jsd_pointwise(log_student_t, log_teacher_t, beta)
    if jsd_token_clip is not None:
        jsd_pointwise = jsd_pointwise.clamp(max=jsd_token_clip)
    jsd_per_token = jsd_pointwise.sum(dim=-1)
    return jsd_per_token.mean()
