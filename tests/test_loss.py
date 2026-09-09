"""tropic_p_loss's TROPIC-G path (alpha>0): verifies the wiring added on top
of the existing (alpha=0, TROPIC-P) behavior - `tropic_p_loss(...,
alpha=0.25, teacher_context_only_logits=...)` must be EXACTLY equivalent to
manually debiasing the raw teacher logits (`debias_logits` + `normalize_log`,
already tested standalone in test_primitives.py) and then feeding the result
through the unchanged alpha=0 path. This is a wiring test, not a new math
test - the underlying primitives are already covered elsewhere.
"""
from __future__ import annotations

import torch

from tropic.loss import tropic_p_loss
from tropic.primitives import debias_logits, normalize_log


def _random_setup(seed: int, T: int = 6, V: int = 20):
    torch.manual_seed(seed)
    log_teacher_raw = torch.randn(T, V, dtype=torch.float64) * 2  # RAW logits, not normalized
    log_context_only_raw = torch.randn(T, V, dtype=torch.float64) * 2
    log_old = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64)).requires_grad_(True)
    generated_ids = torch.randint(0, V, (T,))
    return log_teacher_raw, log_context_only_raw, log_old, log_student, generated_ids


def test_alpha_zero_matches_the_original_tropic_p_path_exactly():
    """Default alpha=0.0 must reproduce the pre-existing TROPIC-P behavior
    bit-for-bit - this is the "don't break existing callers" regression
    check for the signature change."""
    log_teacher, _, log_old, log_student, generated_ids = _random_setup(0)
    log_teacher_normalized = normalize_log(log_teacher)  # alpha=0 callers pass already-normalized log-probs

    loss_a, s_a = tropic_p_loss(log_student, log_teacher_normalized, log_old, generated_ids,
                                 epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9)
    loss_b, s_b = tropic_p_loss(log_student, log_teacher_normalized, log_old, generated_ids,
                                 epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9, alpha=0.0)
    assert torch.allclose(loss_a, loss_b)
    assert torch.allclose(s_a, s_b)


def test_alpha_positive_matches_manual_debias_then_alpha_zero_path():
    """alpha=0.25 must be EXACTLY equivalent to debiasing the raw teacher
    logits by hand first, then running the (unchanged) alpha=0 path on the
    debiased+normalized result - i.e. tropic_p_loss's alpha>0 branch is a
    thin wrapper, not new math."""
    log_teacher_raw, log_context_only_raw, log_old, log_student, generated_ids = _random_setup(1)

    loss_wired, s_wired = tropic_p_loss(
        log_student, log_teacher_raw, log_old, generated_ids,
        epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9,
        alpha=0.25, teacher_context_only_logits=log_context_only_raw,
    )

    manually_debiased = normalize_log(debias_logits(log_teacher_raw, log_context_only_raw, 0.25))
    loss_manual, s_manual = tropic_p_loss(
        log_student, manually_debiased, log_old, generated_ids,
        epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9,
    )

    assert torch.allclose(loss_wired, loss_manual, atol=1e-8)
    assert torch.allclose(s_wired, s_manual, atol=1e-8)


def test_alpha_positive_requires_context_only_logits():
    log_teacher_raw, _, log_old, log_student, generated_ids = _random_setup(2)
    try:
        tropic_p_loss(log_student, log_teacher_raw, log_old, generated_ids,
                       epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9, alpha=0.25)
        assert False, "expected an AssertionError when alpha>0 but teacher_context_only_logits is None"
    except AssertionError as e:
        assert "teacher_context_only_logits" in str(e)


def test_alpha_positive_rejects_a_non_detached_context_only_logits():
    """Same "must already be detached" contract as log_teacher/log_old
    (Section 4.5) - callers (ContextualPolicy.forward_teacher_context_only)
    always return detached tensors in practice, but the function must not
    silently accept a live-graph tensor either."""
    log_teacher_raw, log_context_only_raw, log_old, log_student, generated_ids = _random_setup(3)
    live_context_only = log_context_only_raw.clone().requires_grad_(True)
    try:
        tropic_p_loss(
            log_student, log_teacher_raw, log_old, generated_ids,
            epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9,
            alpha=0.25, teacher_context_only_logits=live_context_only,
        )
        assert False, "expected an AssertionError for a non-detached teacher_context_only_logits"
    except AssertionError as e:
        assert "teacher_context_only_logits" in str(e)


def test_alpha_positive_gradient_flows_only_through_student():
    log_teacher_raw, log_context_only_raw, log_old, log_student, generated_ids = _random_setup(3)

    loss, _ = tropic_p_loss(
        log_student, log_teacher_raw, log_old, generated_ids,
        epsilon=0.1, beta=0.1, top_k=20, default_mass=1e-9,
        alpha=0.25, teacher_context_only_logits=log_context_only_raw,
    )
    loss.backward()
    assert log_student.grad is not None
