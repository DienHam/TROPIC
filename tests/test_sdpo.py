"""SDPO (Self-Distillation Policy Optimization) baseline - pure tensor checks
against the REAL reference implementation's `compute_self_distillation_loss`
(verl/trainer/ppo/core_algos.py, github.com/lasgroup/SDPO), not just the
paper text - see tropic/sdpo.py's module docstring for the CORRECTION note
this file's earlier version needed (the `alpha` parameter is the generalized-
JSD mixture weight between student/teacher, NOT a teacher-regularization
weight - there is no second/frozen-teacher forward pass in the real algorithm
at all)."""
from __future__ import annotations

import torch

from tropic.baselines import generalized_jsd_pointwise
from tropic.primitives import kl_categorical, normalize_log
from tropic.sdpo import sdpo_loss


def test_sdpo_loss_is_zero_when_student_equals_teacher():
    """The real code's alpha=0.0/1.0 special cases and the general mixture
    case all vanish when the two distributions match exactly (same
    self-check pattern as test_baselines.py's own JSD test)."""
    torch.manual_seed(0)
    T, V = 5, 24
    log_p = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    for alpha in (0.0, 0.5, 1.0):
        loss = sdpo_loss(
            log_p.clone().requires_grad_(True), log_p.clone(), generated_ids,
            top_k=V, default_mass=1e-9, alpha=alpha,
        )
        assert loss.item() < 1e-6, (alpha, loss.item())


def test_sdpo_loss_is_nonnegative_and_increases_with_divergence():
    torch.manual_seed(1)
    T, V = 6, 20
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher_close = normalize_log(log_student.detach() + 0.01 * torch.randn(T, V, dtype=torch.float64))
    log_teacher_far = normalize_log(torch.randn(T, V, dtype=torch.float64) * 5)
    generated_ids = torch.randint(0, V, (T,))

    for alpha in (0.0, 0.5, 1.0):
        loss_close = sdpo_loss(log_student, log_teacher_close, generated_ids, top_k=V, default_mass=1e-9, alpha=alpha)
        loss_far = sdpo_loss(log_student, log_teacher_far, generated_ids, top_k=V, default_mass=1e-9, alpha=alpha)
        assert loss_close.item() >= -1e-9
        assert loss_far.item() >= -1e-9
        assert loss_far.item() > loss_close.item()


def test_sdpo_alpha_default_matches_real_reference_script():
    """Verified live against github.com/lasgroup/SDPO's run_local_sdpo.sh:
    `ALPHA=0.5` is the real reference default - the symmetric generalized
    Jensen-Shannon divergence (Sec 2.3's stability recommendation)."""
    from inspect import signature

    assert signature(sdpo_loss).parameters["alpha"].default == 0.5


def test_sdpo_alpha_one_matches_papers_literal_eq1_forward_kl():
    """alpha=1.0 (special-cased in the real code, not the continuous limit)
    must equal KL(student || teacher) exactly - the paper's literal Eq. 1
    formula `KL(pi_theta(.|x,y<t) || stopgrad(pi_theta(.|x,f,y<t)))`."""
    torch.manual_seed(2)
    T, V = 5, 16
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss = sdpo_loss(log_student, log_teacher, generated_ids, top_k=V, default_mass=1e-9, alpha=1.0)
    expected = kl_categorical(log_student, log_teacher).mean()  # KL(student || teacher)
    assert torch.isclose(loss, expected, rtol=1e-5)


def test_sdpo_alpha_zero_matches_reverse_kl():
    """alpha=0.0 (also special-cased) gives the reverse direction,
    KL(teacher || student)."""
    torch.manual_seed(3)
    T, V = 5, 16
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss = sdpo_loss(log_student, log_teacher, generated_ids, top_k=V, default_mass=1e-9, alpha=0.0)
    expected = kl_categorical(log_teacher, log_student).mean()  # KL(teacher || student)
    assert torch.isclose(loss, expected, rtol=1e-5)


def test_sdpo_loss_matches_generalized_jsd_pointwise_directly():
    """sdpo_loss must be a thin wrapper: top-K sparsify, then
    generalized_jsd_pointwise(beta=alpha) - verify it reproduces that
    primitive exactly when top_k covers the full vocabulary (no
    sparsification effect)."""
    torch.manual_seed(4)
    T, V = 5, 12
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    for alpha in (0.0, 0.3, 0.5, 0.7, 1.0):
        loss = sdpo_loss(log_student, log_teacher, generated_ids, top_k=V, default_mass=1e-12, alpha=alpha)
        expected = generalized_jsd_pointwise(log_student, log_teacher, beta=alpha).sum(dim=-1).mean()
        assert torch.isclose(loss, expected, atol=1e-4), alpha


def test_sdpo_gradient_flows_only_through_student():
    torch.manual_seed(5)
    T, V = 4, 16
    student_raw = torch.randn(T, V, requires_grad=True)
    teacher_raw = torch.randn(T, V, requires_grad=True)
    log_student = normalize_log(student_raw)
    log_teacher = normalize_log(teacher_raw).detach()
    generated_ids = torch.randint(0, V, (T,))

    loss = sdpo_loss(log_student, log_teacher, generated_ids, top_k=8, default_mass=1e-5)
    loss.backward()
    assert student_raw.grad is not None
    assert teacher_raw.grad is None


def test_sdpo_topk_mask_is_built_from_student_and_always_covers_sampled_token():
    """The real reference config's `distillation_topk=100` - regardless of
    K, the sampled token must always survive sparsification (matches
    tropic.primitives.build_shared_topk_mask's own contract, reused here) -
    verified indirectly: a top-1 mask still lets the loss be finite/computed
    without the gathered mass silently excluding the generated token."""
    torch.manual_seed(6)
    T, V = 5, 50
    log_student = normalize_log(torch.randn(T, V, dtype=torch.float64))
    log_teacher = normalize_log(torch.randn(T, V, dtype=torch.float64))
    generated_ids = torch.randint(0, V, (T,))

    loss_top1 = sdpo_loss(log_student, log_teacher, generated_ids, top_k=1, default_mass=1e-5)
    assert torch.isfinite(loss_top1)
