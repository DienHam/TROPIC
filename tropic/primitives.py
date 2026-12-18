"""Per-position building blocks of TROPIC (Section 3.2 and Appendix B of the paper).

All distributions are log-probabilities over the last dimension; leading dimensions index positions.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor


def kl_categorical(log_p: Tensor, log_q: Tensor, dim: int = -1) -> Tensor:
    """KL(p || q) = sum_v p(v) (log p(v) - log q(v))."""
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=dim)


def normalize_log(logits: Tensor, dim: int = -1) -> Tensor:
    """log-softmax."""
    return logits - torch.logsumexp(logits, dim=dim, keepdim=True)


def debias_logits(
    logits_with_context: Tensor,
    logits_context_only: Tensor | None,
    alpha: float = 0.0,
) -> Tensor:
    """Logits of the debiased teacher, Eq. (4): z^T - alpha * z^R (normalize with `normalize_log`).

    `logits_with_context` are the teacher logits with problem and reference (z^T), `logits_context_only`
    those with the problem emptied (z^R). alpha = 0 returns the raw teacher.
    """
    if alpha == 0.0 or logits_context_only is None:
        return logits_with_context
    return logits_with_context - alpha * logits_context_only


def build_log_pi_eps(s: Tensor, log_teacher: Tensor, log_old: Tensor) -> Tensor:
    """Geometric interpolation of Eq. (6): log pi_s = s log pi^G + (1 - s) log pi^old - log Z_s."""
    if s.dim() == log_teacher.dim() - 1:
        s = s.unsqueeze(-1)
    unnorm = s * log_teacher + (1.0 - s) * log_old
    return normalize_log(unnorm)


def phi(s: Tensor, log_teacher: Tensor, log_old: Tensor) -> Tensor:
    """g(s) = KL(pi_s || pi^old), non-decreasing in s (Eq. (9))."""
    log_pi_eps = build_log_pi_eps(s, log_teacher, log_old)
    return kl_categorical(log_pi_eps, log_old)


def bisect_step_size(
    log_teacher: Tensor,
    log_old: Tensor,
    epsilon: float,
    tol: float = 1e-6,
    max_iter: int = 60,
) -> Tensor:
    """Step s_t per position: 1 if KL(pi^G || pi^old) <= epsilon, else the root of g(s) = epsilon in (0, 1),
    found with `max_iter` bisection steps (Appendix B)."""
    del tol
    kl_at_1 = kl_categorical(log_teacher, log_old)
    idle = kl_at_1 <= epsilon

    s = torch.ones_like(kl_at_1)
    active = ~idle
    if active.any():
        log_teacher_a = log_teacher[active]
        log_old_a = log_old[active]
        lo = torch.zeros_like(kl_at_1[active])
        hi = torch.ones_like(kl_at_1[active])
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            val = phi(mid, log_teacher_a, log_old_a)
            too_high = val > epsilon
            hi = torch.where(too_high, mid, hi)
            lo = torch.where(too_high, lo, mid)
        s_active = 0.5 * (lo + hi)
        s[active] = s_active
    return s


def project_to_kl_ball(
    log_teacher: Tensor,
    log_old: Tensor,
    epsilon: float,
    tol: float = 1e-6,
    max_iter: int = 60,
) -> tuple[Tensor, Tensor]:
    """Information projection of the teacher onto the KL ball of radius epsilon around pi^old, Eqs. (5)-(6).

    Returns (log pi^eps, s). The inputs must carry no gradient: the projected target is fixed during the update.
    """
    s = bisect_step_size(log_teacher, log_old, epsilon, tol, max_iter)
    log_pi_eps = build_log_pi_eps(s, log_teacher, log_old)
    return log_pi_eps, s


def debias_and_project(
    logits_with_context: Tensor,
    logits_context_only: Tensor | None,
    log_old: Tensor,
    alpha: float,
    epsilon: float,
    tol: float = 1e-6,
    max_iter: int = 60,
) -> tuple[Tensor, Tensor]:
    """Debias (Eq. (4)) then project (Eqs. (5)-(6)) over the full vocabulary."""
    logits_debiased = debias_logits(logits_with_context, logits_context_only, alpha)
    log_teacher_bar = normalize_log(logits_debiased)
    return project_to_kl_ball(log_teacher_bar, log_old, epsilon, tol, max_iter)


def compose_log_linear(
    logits_with_context: Tensor,
    logits_context_only: Tensor | None,
    log_old: Tensor,
    alpha: float,
    s: Tensor,
) -> Tensor:
    """The same target in one log-linear step: s z^T - s alpha z^R + (1 - s) log pi^old, normalized."""
    if s.dim() == log_old.dim() - 1:
        s = s.unsqueeze(-1)
    ctx_only_term = 0.0 if (alpha == 0.0 or logits_context_only is None) else s * alpha * logits_context_only
    z_eps = s * logits_with_context - ctx_only_term + (1.0 - s) * log_old
    return normalize_log(z_eps)


def skewed_reverse_kl(log_student: Tensor, log_target: Tensor, beta: float) -> Tensor:
    """Skewed reverse KL of Eq. (7): KL(p || beta p + (1 - beta) q), with p the student and q the target.

    Every log-ratio is at most log(1/beta), so the per-position loss lies in [0, log(1/beta)] (Eq. (10)).
    """
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    log_beta = math.log(beta)
    log_1mb = math.log1p(-beta) if beta < 1.0 else float("-inf")
    stacked = torch.stack([log_beta + log_student, log_1mb + log_target], dim=0)
    log_m = torch.logsumexp(stacked, dim=0)
    p = log_student.exp()
    return (p * (log_student - log_m)).sum(dim=-1)


def skewed_ratio_bound_check(log_student: Tensor, log_target: Tensor, beta: float) -> Tensor:
    """Ratios p / (beta p + (1 - beta) q); each is at most 1/beta."""
    log_beta = math.log(beta)
    log_1mb = math.log1p(-beta) if beta < 1.0 else float("-inf")
    stacked = torch.stack([log_beta + log_student, log_1mb + log_target], dim=0)
    log_m = torch.logsumexp(stacked, dim=0)
    return (log_student - log_m).exp()


def build_shared_topk_mask(log_ref: Tensor, sampled_token_ids: Tensor, top_k: int) -> Tensor:
    """Indices [..., top_k] of the top-K tokens of `log_ref` (pi^old) at each position, always including the
    sampled token (it replaces the lowest-ranked entry if needed). The same indices are used for every
    distribution of that position."""
    probs = log_ref.exp()
    top_k = min(top_k, probs.shape[-1])
    _, topk_idx = torch.topk(probs, k=top_k, dim=-1)
    in_mask = (topk_idx == sampled_token_ids.unsqueeze(-1)).any(dim=-1)
    missing = ~in_mask
    if missing.any():
        topk_idx = topk_idx.clone()
        topk_idx[missing, -1] = sampled_token_ids[missing]
    return topk_idx


def apply_sparse_mask(log_p: Tensor, mask_indices: Tensor, default_mass: float) -> Tensor:
    """Restrict a distribution to the K selected tokens plus one tail bucket holding the remaining mass.

    The kept tokens keep their exact probabilities; the bucket holds max(1 - kept mass, default_mass), and the
    K + 1 entries are renormalized (which changes anything only when the floor is active). Returns
    log-probabilities of shape [..., K + 1], differentiable with respect to `log_p`.
    """
    gathered_log_p = torch.gather(log_p, dim=-1, index=mask_indices)
    gathered_p = gathered_log_p.exp()
    kept_mass = gathered_p.sum(dim=-1, keepdim=True)
    tail_mass = torch.clamp(1.0 - kept_mass, min=0.0)
    tail_prob = torch.maximum(tail_mass, torch.full_like(tail_mass, default_mass))
    sparse_probs = torch.cat([gathered_p, tail_prob], dim=-1)
    sparse_probs = sparse_probs / sparse_probs.sum(dim=-1, keepdim=True)
    return torch.log(sparse_probs.clamp_min(1e-12))


def total_variation(log_p: Tensor, log_q: Tensor, dim: int = -1) -> Tensor:
    """TV(p, q) = 0.5 sum_v |p(v) - q(v)|."""
    return 0.5 * (log_p.exp() - log_q.exp()).abs().sum(dim=dim)
