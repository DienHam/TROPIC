from __future__ import annotations

import math

import torch
import torch.nn as nn

from tropic.rlsd import (
    PeriodicTeacherSync,
    gather_token_logprob,
    group_relative_advantage,
    rlsd_lambda_schedule,
    rlsd_loss,
    rlsd_token_advantage,
    rlsd_token_weight,
)


def test_group_relative_advantage_matches_grpo_definition():
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    expected = (rewards - mean) / (std + 1e-6)
    got = group_relative_advantage(rewards, eps=1e-6)
    assert torch.allclose(got, expected)


def test_group_relative_advantage_collapses_to_zero_when_rewards_equal():
    rewards = torch.ones(8)
    advantage = group_relative_advantage(rewards)
    assert torch.allclose(advantage, torch.zeros_like(advantage), atol=1e-4)


def test_gather_token_logprob_picks_out_sampled_token():
    torch.manual_seed(0)
    T, V = 5, 12
    logits = torch.randn(T, V)
    log_probs = torch.log_softmax(logits, dim=-1)
    token_ids = torch.randint(0, V, (T,))
    got = gather_token_logprob(log_probs, token_ids)
    expected = torch.stack([log_probs[t, token_ids[t]] for t in range(T)])
    assert torch.allclose(got, expected)


def test_token_weight_is_clipped_and_strictly_positive():
    torch.manual_seed(1)
    T = 50
    log_teacher_tok = torch.randn(T) * 5
    log_student_tok = torch.randn(T) * 5
    advantage = torch.tensor(1.0)
    eps_w = 0.2
    w_t = rlsd_token_weight(log_teacher_tok, log_student_tok, advantage, eps_w)
    assert torch.all(w_t >= 1.0 - eps_w - 1e-6)
    assert torch.all(w_t <= 1.0 + eps_w + 1e-6)
    assert torch.all(w_t > 0)


def test_token_weight_matches_evidence_ratio_formula_when_unclipped():
    log_teacher_tok = torch.tensor([0.0, -0.05, 0.03])
    log_student_tok = torch.tensor([0.0, -0.02, -0.01])
    advantage_pos = torch.tensor(2.0)
    w_pos = rlsd_token_weight(log_teacher_tok, log_student_tok, advantage_pos, epsilon_w=1.0)
    expected_pos = torch.exp(log_teacher_tok - log_student_tok)
    assert torch.allclose(w_pos, torch.clamp(expected_pos, 0.0, 2.0))

    advantage_neg = torch.tensor(-2.0)
    w_neg = rlsd_token_weight(log_teacher_tok, log_student_tok, advantage_neg, epsilon_w=1.0)
    expected_neg = torch.exp(log_student_tok - log_teacher_tok)
    assert torch.allclose(w_neg, torch.clamp(expected_neg, 0.0, 2.0))


def test_lambda_zero_recovers_uniform_grpo_advantage():
    advantage = torch.tensor(0.7)
    w_t = torch.tensor([0.85, 1.0, 1.2, 1.2])
    a_hat = rlsd_token_advantage(advantage, w_t, lam=0.0)
    assert torch.allclose(a_hat, torch.full_like(w_t, 0.7))


def test_lambda_one_uses_the_full_reweighted_advantage():
    advantage = torch.tensor(0.7)
    w_t = torch.tensor([0.85, 1.0, 1.2])
    a_hat = rlsd_token_advantage(advantage, w_t, lam=1.0)
    assert torch.allclose(a_hat, advantage * w_t)


def test_lambda_schedule_decays_linearly_then_holds_at_zero():
    assert math.isclose(rlsd_lambda_schedule(0, lambda_init=0.5, decay_steps=50), 0.5)
    assert math.isclose(rlsd_lambda_schedule(25, lambda_init=0.5, decay_steps=50), 0.25)
    assert math.isclose(rlsd_lambda_schedule(50, lambda_init=0.5, decay_steps=50), 0.0)
    assert math.isclose(rlsd_lambda_schedule(1000, lambda_init=0.5, decay_steps=50), 0.0)


def test_direction_anchoring_sign_never_flips():
    torch.manual_seed(2)
    for _ in range(20):
        advantage = torch.tensor(float(torch.randn(1).item()))
        if advantage.item() == 0.0:
            continue
        log_teacher_tok = torch.randn(10) * 3
        log_student_tok = torch.randn(10) * 3
        eps_w = 0.2
        w_t = rlsd_token_weight(log_teacher_tok, log_student_tok, advantage, eps_w)
        for lam in (0.0, 0.3, 0.5, 1.0):
            a_hat = rlsd_token_advantage(advantage, w_t, lam)
            assert torch.all(torch.sign(a_hat) == torch.sign(advantage))


def test_rlsd_loss_gradient_flows_only_through_student():
    torch.manual_seed(3)
    T = 6
    student_raw = torch.randn(T, requires_grad=True)
    teacher_raw = torch.randn(T, requires_grad=True)
    log_teacher_tok = teacher_raw.detach()
    advantage = torch.tensor(1.0)

    loss, w_t = rlsd_loss(student_raw, log_teacher_tok, advantage, lam=0.5, epsilon_w=0.2)
    loss.backward()
    assert student_raw.grad is not None
    assert teacher_raw.grad is None
    assert w_t.shape == (T,)


def test_rlsd_loss_reduces_to_plain_grpo_reinforce_at_lambda_zero():
    torch.manual_seed(4)
    T = 8
    student_raw = torch.randn(T, requires_grad=True)
    log_teacher_tok = torch.randn(T)
    advantage = torch.tensor(-1.3)

    loss, _ = rlsd_loss(student_raw, log_teacher_tok, advantage, lam=0.0, epsilon_w=0.2)
    expected = -(advantage * student_raw).mean()
    assert torch.allclose(loss, expected)


def test_rlsd_loss_reward_direction_is_respected():
    torch.manual_seed(5)
    T = 4
    log_teacher_tok = torch.zeros(T)

    student_pos = torch.zeros(T, requires_grad=True)
    loss_pos, _ = rlsd_loss(student_pos, log_teacher_tok, torch.tensor(1.0), lam=0.0, epsilon_w=0.2)
    loss_pos.backward()
    assert torch.all(student_pos.grad < 0)

    student_neg = torch.zeros(T, requires_grad=True)
    loss_neg, _ = rlsd_loss(student_neg, log_teacher_tok, torch.tensor(-1.0), lam=0.0, epsilon_w=0.2)
    loss_neg.backward()
    assert torch.all(student_neg.grad > 0)


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.trainable = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.frozen = nn.Parameter(torch.tensor([9.0, 9.0]), requires_grad=False)


class _FakePolicy:
    def __init__(self, model):
        self.model = model

    def forward_teacher(self, teacher_prefix_ids, generated_ids):
        return self.model.trainable.detach().clone()


def test_teacher_sync_disabled_is_fully_live():
    model = _FakeModel()
    policy = _FakePolicy(model)
    sync = PeriodicTeacherSync(model, sync_interval=0)

    assert torch.allclose(sync.forward_teacher(policy, None, None), torch.tensor([1.0, 2.0]))
    with torch.no_grad():
        model.trainable.copy_(torch.tensor([5.0, 5.0]))
    assert torch.allclose(sync.forward_teacher(policy, None, None), torch.tensor([5.0, 5.0]))


def test_teacher_sync_freezes_at_construction_snapshot_until_synced():
    model = _FakeModel()
    policy = _FakePolicy(model)
    sync = PeriodicTeacherSync(model, sync_interval=2)

    with torch.no_grad():
        model.trainable.copy_(torch.tensor([100.0, 100.0]))

    seen = sync.forward_teacher(policy, None, None)
    assert torch.allclose(seen, torch.tensor([1.0, 2.0])), "teacher must stay frozen at the init snapshot"
    assert torch.allclose(model.trainable, torch.tensor([100.0, 100.0]))


def test_teacher_sync_refreshes_on_the_documented_schedule():
    model = _FakeModel()
    policy = _FakePolicy(model)
    sync = PeriodicTeacherSync(model, sync_interval=2)

    assert sync.maybe_sync(0) is False
    with torch.no_grad():
        model.trainable.copy_(torch.tensor([7.0, 7.0]))
    assert sync.maybe_sync(1) is False
    assert sync.maybe_sync(2) is True

    seen = sync.forward_teacher(policy, None, None)
    assert torch.allclose(seen, torch.tensor([7.0, 7.0]))


def test_teacher_sync_snapshot_only_covers_trainable_parameters():
    model = _FakeModel()
    sync = PeriodicTeacherSync(model, sync_interval=1)
    assert "trainable" in sync._snapshot
    assert "frozen" not in sync._snapshot
