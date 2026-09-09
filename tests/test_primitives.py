"""Phase 7: verify the TROPIC math primitives against the paper's own claims.

Every test here operates on synthetic categorical distributions (no model,
no tokenizer) so failures point straight at tropic/primitives.py.
"""
from __future__ import annotations

import math

import torch

from tropic.primitives import (
    apply_sparse_mask,
    bisect_step_size,
    build_log_pi_eps,
    build_shared_topk_mask,
    compose_log_linear,
    debias_and_project,
    debias_logits,
    kl_categorical,
    normalize_log,
    phi,
    project_to_kl_ball,
    skewed_ratio_bound_check,
    skewed_reverse_kl,
    total_variation,
)


def _random_log_probs(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(*shape, generator=g, dtype=torch.float64)
    return normalize_log(logits)


# ---------------------------------------------------------------------------
# s == 1 iff idle; phi(s) == epsilon otherwise (Proposition 2)
# ---------------------------------------------------------------------------


def test_step_size_idle_when_already_inside_ball():
    log_teacher = _random_log_probs(16, seed=0)
    log_old = _random_log_probs(16, seed=1)
    kl_at_1 = kl_categorical(log_teacher, log_old).item()

    epsilon = kl_at_1 + 1.0  # guaranteed inside the ball
    s = bisect_step_size(log_teacher, log_old, epsilon)
    assert torch.allclose(s, torch.tensor(1.0, dtype=torch.float64), atol=1e-8)

    log_pi_eps, s2 = project_to_kl_ball(log_teacher, log_old, epsilon)
    assert torch.allclose(s2, torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(log_pi_eps, log_teacher, atol=1e-8)


def test_step_size_hits_boundary_when_active():
    log_teacher = _random_log_probs(16, seed=2)
    log_old = _random_log_probs(16, seed=3)
    kl_at_1 = kl_categorical(log_teacher, log_old).item()
    assert kl_at_1 > 1e-3, "test fixture too close, regenerate with a different seed"

    epsilon = 0.3 * kl_at_1  # guaranteed outside the ball -> must bisect
    log_pi_eps, s = project_to_kl_ball(log_teacher, log_old, epsilon)
    assert 0.0 < s.item() < 1.0
    achieved = kl_categorical(log_pi_eps, log_old).item()
    assert math.isclose(achieved, epsilon, rel_tol=0, abs_tol=1e-6)


def test_step_size_batched_mix_of_idle_and_active():
    log_teacher = _random_log_probs(5, 16, seed=4)
    log_old = _random_log_probs(5, 16, seed=5)
    kl_at_1 = kl_categorical(log_teacher, log_old)
    # pick a per-row epsilon: idle for even rows, active for odd rows
    epsilon_per_row = torch.where(
        torch.arange(5) % 2 == 0, kl_at_1 + 1.0, 0.3 * kl_at_1
    )
    for i in range(5):
        log_pi_eps, s = project_to_kl_ball(log_teacher[i], log_old[i], epsilon_per_row[i].item())
        if i % 2 == 0:
            assert math.isclose(s.item(), 1.0, abs_tol=1e-8)
        else:
            assert 0.0 < s.item() < 1.0
            achieved = kl_categorical(log_pi_eps, log_old[i]).item()
            assert math.isclose(achieved, epsilon_per_row[i].item(), abs_tol=1e-6)


# ---------------------------------------------------------------------------
# phi is strictly increasing, phi(0)=0, phi'(s) = s * Var_s(u)  (Eq. 20)
# ---------------------------------------------------------------------------


def test_phi_monotonic_zero_at_origin_and_matches_derivative():
    log_teacher = _random_log_probs(32, seed=6)
    log_old = _random_log_probs(32, seed=7)

    grid = torch.linspace(0.0, 1.0, 51, dtype=torch.float64)
    values = torch.stack([phi(s, log_teacher, log_old) for s in grid])

    assert values[0].item() == 0.0 or math.isclose(values[0].item(), 0.0, abs_tol=1e-10)
    diffs = values[1:] - values[:-1]
    assert torch.all(diffs > 0), "phi must be strictly increasing"

    u = log_teacher - log_old
    h = 1e-5
    for s_val in (0.1, 0.4, 0.7, 0.95):
        s = torch.tensor(s_val, dtype=torch.float64)
        fd = (phi(s + h, log_teacher, log_old) - phi(s - h, log_teacher, log_old)) / (2 * h)

        log_pi_eps_s = build_log_pi_eps(s, log_teacher, log_old)
        probs_s = log_pi_eps_s.exp()
        mean_u = (probs_s * u).sum()
        var_u = (probs_s * (u - mean_u) ** 2).sum()
        analytic = s_val * var_u

        assert math.isclose(fd.item(), analytic.item(), rel_tol=1e-3, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# Eq. 16: debias-then-project (two calls) == one-shot log-linear composition
# ---------------------------------------------------------------------------


def test_debias_and_project_matches_log_linear_composition():
    torch.manual_seed(8)
    logits_ctx = torch.randn(20, dtype=torch.float64)
    logits_ctx_only = torch.randn(20, dtype=torch.float64)
    log_old = _random_log_probs(20, seed=9)
    alpha = 0.7
    epsilon = 0.2

    log_pi_eps_two_step, s = debias_and_project(logits_ctx, logits_ctx_only, log_old, alpha, epsilon)
    log_pi_eps_direct = compose_log_linear(logits_ctx, logits_ctx_only, log_old, alpha, s)

    assert torch.allclose(log_pi_eps_two_step, log_pi_eps_direct, atol=1e-8)


def test_debias_is_identity_when_alpha_zero():
    logits_ctx = torch.randn(10)
    out = debias_logits(logits_ctx, torch.randn(10), alpha=0.0)
    assert torch.equal(out, logits_ctx)


# ---------------------------------------------------------------------------
# Proposition 4: 0 <= D^(beta)(p||q) <= log(1/beta); ratio <= 1/beta
# ---------------------------------------------------------------------------


def test_skewed_kl_uniform_bound_and_ratio():
    torch.manual_seed(10)
    for beta in (0.02, 0.1, 0.5, 1.0):
        for trial in range(20):
            log_p = normalize_log(torch.randn(24, dtype=torch.float64))
            log_q = normalize_log(torch.randn(24, dtype=torch.float64))
            if trial % 2 == 0:
                # force q(v) -> 0 on a token where p has real mass (outlier case)
                logits_q = torch.randn(24, dtype=torch.float64)
                logits_q[0] = -50.0
                log_q = normalize_log(logits_q)

            d = skewed_reverse_kl(log_p, log_q, beta)
            assert d.item() >= -1e-9
            assert d.item() <= math.log(1.0 / beta) + 1e-9

            ratio = skewed_ratio_bound_check(log_p, log_q, beta)
            assert torch.all(ratio <= 1.0 / beta + 1e-6)


# ---------------------------------------------------------------------------
# Proposition 5: TV(pi^S, pi^old) <= 1/(1-beta) * sqrt(L1/2) + sqrt(eps/2)
# ---------------------------------------------------------------------------


def test_distillation_quality_bounds_drift():
    beta = 0.1
    epsilon = 0.15
    torch.manual_seed(11)
    for trial in range(30):
        log_teacher = normalize_log(torch.randn(24, dtype=torch.float64))
        log_old = normalize_log(torch.randn(24, dtype=torch.float64))
        log_pi_eps, _ = project_to_kl_ball(log_teacher, log_old, epsilon)  # guaranteed in B_t

        log_student = normalize_log(torch.randn(24, dtype=torch.float64))

        l1 = skewed_reverse_kl(log_student, log_pi_eps, beta).item()
        lhs = total_variation(log_student, log_old).item()
        rhs = (1.0 / (1.0 - beta)) * math.sqrt(0.5 * max(l1, 0.0)) + math.sqrt(epsilon / 2.0)

        assert lhs <= rhs + 1e-6, f"trial {trial}: {lhs} > {rhs}"


# ---------------------------------------------------------------------------
# Remark 4: sparsification error, single shared mask across distributions
# ---------------------------------------------------------------------------


def test_sparsification_shares_one_mask_and_respects_remark4_bound():
    torch.manual_seed(12)
    V, top_k, default_mass = 50, 10, 1e-5
    log_p = normalize_log(torch.randn(V, dtype=torch.float64))  # e.g. pi^S
    log_q = normalize_log(torch.randn(V, dtype=torch.float64))  # e.g. pi^old
    log_r = normalize_log(torch.randn(V, dtype=torch.float64))  # e.g. pi-bar^T
    sampled_token = torch.tensor(37)

    mask = build_shared_topk_mask(log_q.unsqueeze(0), sampled_token.unsqueeze(0), top_k).squeeze(0)
    assert sampled_token.item() in mask.tolist()

    # the SAME mask tensor is reused for all three distributions
    log_p_sparse = apply_sparse_mask(log_p.unsqueeze(0), mask.unsqueeze(0), default_mass).squeeze(0)
    log_q_sparse = apply_sparse_mask(log_q.unsqueeze(0), mask.unsqueeze(0), default_mass).squeeze(0)
    log_r_sparse = apply_sparse_mask(log_r.unsqueeze(0), mask.unsqueeze(0), default_mass).squeeze(0)
    assert log_p_sparse.shape == log_q_sparse.shape == log_r_sparse.shape == (top_k + 1,)

    # Remark 4: KL(p||q) <= gamma_s^-1 KL(p'||q') + delta*log(delta/q_min)
    kl_full = kl_categorical(log_p, log_q).item()
    kl_sparse = kl_categorical(log_p_sparse, log_q_sparse).item()

    q_kept_mass = log_q.exp()[mask].sum().item()
    gamma_s = q_kept_mass  # renormalization constant used when building q'
    delta = max(1.0 - q_kept_mass, 1e-12)
    q_min = log_q.exp()[mask].min().item()

    bound = kl_sparse / gamma_s + delta * math.log(delta / q_min)
    assert kl_full <= bound + 1e-6, f"{kl_full} > {bound}"


# ---------------------------------------------------------------------------
# Gradient isolation: only the student branch may accumulate gradient.
# ---------------------------------------------------------------------------


def test_gradient_flows_only_through_student():
    torch.manual_seed(13)
    teacher_logits_raw = torch.randn(24, requires_grad=True)
    old_logits_raw = torch.randn(24, requires_grad=True)
    student_logits_raw = torch.randn(24, requires_grad=True)

    log_teacher = normalize_log(teacher_logits_raw).detach()
    log_old = normalize_log(old_logits_raw).detach()
    log_student = normalize_log(student_logits_raw)

    log_pi_eps, _ = project_to_kl_ball(log_teacher, log_old, epsilon=0.05)
    assert not log_pi_eps.requires_grad

    loss = skewed_reverse_kl(log_student, log_pi_eps, beta=0.1).mean()
    loss.backward()

    assert student_logits_raw.grad is not None
    assert teacher_logits_raw.grad is None
    assert old_logits_raw.grad is None
