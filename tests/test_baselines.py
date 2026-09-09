"""OPSD baseline loss (generalized JSD + point-wise token clip) - pure tensor
checks against the verbatim port of opsd_trainer.py's generalized_jsd_loss."""
from __future__ import annotations

import math

import torch

from tropic.baselines import generalized_jsd_pointwise, opsd_baseline_loss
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
    """OPSD's own argparse help text: 'Beta=0 means forward KL and 1 means
    reverse KL' - forward KL(teacher||student) at beta=0 (student must cover
    the teacher's mass), reverse KL(student||teacher) at beta=1."""
    torch.manual_seed(1)
    log_student = normalize_log(torch.randn(24, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(24, dtype=torch.float64))

    from tropic.primitives import kl_categorical

    jsd_beta0 = generalized_jsd_pointwise(log_student, log_teacher, beta=0.0).sum(dim=-1)
    forward_kl = kl_categorical(log_teacher, log_student)  # KL(teacher || student)
    assert math.isclose(jsd_beta0.item(), forward_kl.item(), rel_tol=1e-6)

    jsd_beta1 = generalized_jsd_pointwise(log_student, log_teacher, beta=1.0).sum(dim=-1)
    reverse_kl = kl_categorical(log_student, log_teacher)  # KL(student || teacher)
    assert math.isclose(jsd_beta1.item(), reverse_kl.item(), rel_tol=1e-6)

    # NOTE (verified against opsd_trainer.py directly): beta=0/1 are NOT the
    # continuous limit of the general mixture formula as beta->0/1 - the
    # general JSD_beta = beta*KL(T||M) + (1-beta)*KL(S||M) genuinely tends to
    # 0 as beta->0 (M->pi^S makes KL(S||M)->0, and the surviving beta*KL(T||M)
    # term is itself damped to 0 by the vanishing beta factor). OPSD's own
    # code deliberately special-cases beta==0/1 as a DIFFERENT, standard KL
    # loss instead of that vanishing limit - a real discontinuity by design,
    # not a bug, confirmed by the values below.
    jsd_near0 = generalized_jsd_pointwise(log_student, log_teacher, beta=1e-6).sum(dim=-1)
    assert jsd_near0.item() < 1e-4  # vanishes, does NOT approach forward_kl
    jsd_near1 = generalized_jsd_pointwise(log_student, log_teacher, beta=1 - 1e-6).sum(dim=-1)
    assert jsd_near1.item() < 1e-4  # vanishes, does NOT approach reverse_kl


def test_token_clip_is_applied_pointwise_before_the_vocab_sum():
    """OPSD's own README: 'clipping is applied point-wise, not to the
    vocabulary-summed loss'. So a clipped per-token value is bounded by
    V * jsd_token_clip (V pointwise terms, each capped), NOT by
    jsd_token_clip itself - the bug this test used to (wrongly) assert."""
    torch.manual_seed(2)
    T, V = 5, 24
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    # make position 0 an extreme outlier: teacher near-degenerate on a token
    # the student has near-zero mass on (classic on-policy-distillation blowup case)
    teacher_logits = torch.randn(T, V, dtype=torch.float64)
    teacher_logits[0, 0] = 50.0
    log_teacher = normalize_log(teacher_logits)

    generated_ids = torch.randint(0, V, (T,))
    clip = 0.05
    loss_clipped = opsd_baseline_loss(
        log_student.clone().requires_grad_(True), log_teacher, generated_ids,
        beta=0.5, jsd_token_clip=clip, temperature=1.0,
    )
    loss_unclipped = opsd_baseline_loss(
        log_student.clone().requires_grad_(True), log_teacher, generated_ids,
        beta=0.5, jsd_token_clip=None, temperature=1.0,
    )
    assert loss_clipped.item() <= loss_unclipped.item() + 1e-9
    assert loss_clipped.item() <= V * clip + 1e-6  # each of the V pointwise terms is capped at `clip`


def test_default_beta_zero_matches_forward_kl_full_vocab():
    """opsd_baseline_loss's real defaults (beta=0, top_k=None): every
    published OPSD launch script uses beta=0 and never restricts the loss
    to a vocab subset."""
    torch.manual_seed(4)
    T, V = 6, 20
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss = opsd_baseline_loss(log_student, log_teacher, generated_ids, jsd_token_clip=None, temperature=1.0)
    expected = generalized_jsd_pointwise(log_student, log_teacher, beta=0.0).sum(dim=-1).mean()
    assert math.isclose(loss.item(), expected.item(), rel_tol=1e-6)


def test_temperature_scaling_changes_the_loss():
    """generalized_jsd_loss divides logits by `temperature` before computing
    the divergence (opsd_trainer.py) - verify our log-prob-space
    reformulation (log_softmax(log_probs / T)) actually has an effect."""
    torch.manual_seed(5)
    T, V = 4, 16
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss_t1 = opsd_baseline_loss(log_student, log_teacher, generated_ids, jsd_token_clip=None, temperature=1.0)
    loss_t11 = opsd_baseline_loss(log_student, log_teacher, generated_ids, jsd_token_clip=None, temperature=1.1)
    assert not math.isclose(loss_t1.item(), loss_t11.item(), rel_tol=1e-6)


def test_gradient_flows_only_through_student():
    torch.manual_seed(3)
    T, V = 4, 16
    student_raw = torch.randn(T, V, requires_grad=True)
    teacher_raw = torch.randn(T, V, requires_grad=True)

    log_student = normalize_log(student_raw)
    log_teacher = normalize_log(teacher_raw).detach()
    generated_ids = torch.randint(0, V, (T,))

    loss = opsd_baseline_loss(log_student, log_teacher, generated_ids, jsd_token_clip=0.05, temperature=1.0)
    loss.backward()
    assert student_raw.grad is not None
    assert teacher_raw.grad is None
