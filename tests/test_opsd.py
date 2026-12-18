from __future__ import annotations

import math

import torch

from tropic.opsd import generalized_jsd_pointwise, opsd_loss
from tropic.primitives import normalize_log


def test_jsd_is_symmetric_family_nonnegative_and_zero_when_equal():
    torch.manual_seed(0)
    log_p = normalize_log(torch.randn(24, dtype=torch.float64))
    jsd_self = generalized_jsd_pointwise(log_p, log_p, beta=0.5).sum(dim=-1)
    assert torch.allclose(jsd_self, torch.zeros_like(jsd_self), atol=1e-9)

    log_q = normalize_log(torch.randn(24, dtype=torch.float64))
    jsd = generalized_jsd_pointwise(log_p, log_q, beta=0.5).sum(dim=-1)
    assert jsd.item() >= -1e-9


def test_jsd_beta_limits_recover_forward_and_reverse_kl():
    torch.manual_seed(1)
    log_student = normalize_log(torch.randn(24, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(24, dtype=torch.float64))

    from tropic.primitives import kl_categorical

    jsd_beta0 = generalized_jsd_pointwise(log_student, log_teacher, beta=0.0).sum(dim=-1)
    forward_kl = kl_categorical(log_teacher, log_student)
    assert math.isclose(jsd_beta0.item(), forward_kl.item(), rel_tol=1e-6)

    jsd_beta1 = generalized_jsd_pointwise(log_student, log_teacher, beta=1.0).sum(dim=-1)
    reverse_kl = kl_categorical(log_student, log_teacher)
    assert math.isclose(jsd_beta1.item(), reverse_kl.item(), rel_tol=1e-6)

    jsd_near0 = generalized_jsd_pointwise(log_student, log_teacher, beta=1e-6).sum(dim=-1)
    assert jsd_near0.item() < 1e-4
    jsd_near1 = generalized_jsd_pointwise(log_student, log_teacher, beta=1 - 1e-6).sum(dim=-1)
    assert jsd_near1.item() < 1e-4


def test_token_clip_is_applied_pointwise_before_the_vocab_sum():
    torch.manual_seed(2)
    T, V = 5, 24
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    teacher_logits = torch.randn(T, V, dtype=torch.float64)
    teacher_logits[0, 0] = 50.0
    log_teacher = normalize_log(teacher_logits)

    generated_ids = torch.randint(0, V, (T,))
    clip = 0.05
    loss_clipped = opsd_loss(
        log_student.clone().requires_grad_(True), log_teacher, generated_ids,
        beta=0.5, jsd_token_clip=clip, temperature=1.0,
    )
    loss_unclipped = opsd_loss(
        log_student.clone().requires_grad_(True), log_teacher, generated_ids,
        beta=0.5, jsd_token_clip=None, temperature=1.0,
    )
    assert loss_clipped.item() <= loss_unclipped.item() + 1e-9
    assert loss_clipped.item() <= V * clip + 1e-6


def test_default_beta_zero_matches_forward_kl_full_vocab():
    torch.manual_seed(4)
    T, V = 6, 20
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss = opsd_loss(log_student, log_teacher, generated_ids, jsd_token_clip=None, temperature=1.0)
    expected = generalized_jsd_pointwise(log_student, log_teacher, beta=0.0).sum(dim=-1).mean()
    assert math.isclose(loss.item(), expected.item(), rel_tol=1e-6)


def test_temperature_scaling_changes_the_loss():
    torch.manual_seed(5)
    T, V = 4, 16
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss_t1 = opsd_loss(log_student, log_teacher, generated_ids, jsd_token_clip=None, temperature=1.0)
    loss_t11 = opsd_loss(log_student, log_teacher, generated_ids, jsd_token_clip=None, temperature=1.1)
    assert not math.isclose(loss_t1.item(), loss_t11.item(), rel_tol=1e-6)


def test_gradient_flows_only_through_student():
    torch.manual_seed(3)
    T, V = 4, 16
    student_raw = torch.randn(T, V, requires_grad=True)
    teacher_raw = torch.randn(T, V, requires_grad=True)

    log_student = normalize_log(student_raw)
    log_teacher = normalize_log(teacher_raw).detach()
    generated_ids = torch.randint(0, V, (T,))

    loss = opsd_loss(log_student, log_teacher, generated_ids, jsd_token_clip=0.05, temperature=1.0)
    loss.backward()
    assert student_raw.grad is not None
    assert teacher_raw.grad is None
