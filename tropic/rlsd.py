"""The RLSD baseline (Yang et al., 2026), following Algorithm 1 of its paper and its reference implementation.

Rollouts are graded by a verifier, and the group-relative advantage A of each rollout is reweighted per
token by the teacher: A_t = A ((1 - lambda) + lambda clip(w_t, 1 - eps_w, 1 + eps_w)), with
w_t = exp(sign(A) (log pi^T(y_t) - log pi^S(y_t))). The teacher reads the final answer, and its weights are a
copy of the student refreshed every `sync_interval` steps. lambda decays linearly from 0.5 to 0 over 50 steps.
"""
from __future__ import annotations

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from tropic.chat_prompt import BOXED_INSTRUCTION, render_chat_prompt


def build_rlsd_teacher_prefix(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    gold_answer: str,
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    """Teacher context: the problem and its final answer (no reasoning trace)."""
    content = (
        f"Problem: {question}\n\n"
        f"The final answer to this problem is: {gold_answer}\n\n"
        f"Using this knowledge, work out the reasoning that leads to this answer. "
        f"{BOXED_INSTRUCTION}"
    )
    return render_chat_prompt(tokenizer, content, enable_thinking, max_length, empty_think_suffix)


def group_relative_advantage(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    """A = (R - mean) / (std + eps) over the G rollouts of one problem."""
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - mean) / (std + eps)


def gather_token_logprob(log_probs: Tensor, token_ids: Tensor) -> Tensor:
    """[T, V] log-probabilities -> [T] log-probabilities of the sampled tokens."""
    return log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)


def rlsd_token_weight(
    log_teacher_tok: Tensor, log_student_tok: Tensor, advantage: Tensor, epsilon_w: float
) -> Tensor:
    """Clipped token weights clip(exp(sign(A) (log pi^T - log pi^S)), 1 - eps_w, 1 + eps_w)."""
    assert not log_teacher_tok.requires_grad, "teacher log-prob must be detached"
    assert not log_student_tok.requires_grad, "student log-prob fed to Delta_t must be detached"
    delta_t = log_teacher_tok - log_student_tok
    sign_a = torch.sign(advantage)
    w_t = torch.exp(sign_a * delta_t)
    return torch.clamp(w_t, 1.0 - epsilon_w, 1.0 + epsilon_w)


def rlsd_token_advantage(advantage: Tensor, clipped_weight: Tensor, lam: float) -> Tensor:
    """A_t = A ((1 - lambda) + lambda w_t)."""
    return advantage * ((1.0 - lam) + lam * clipped_weight)


def rlsd_lambda_schedule(step: int, lambda_init: float = 0.5, decay_steps: int = 50) -> float:
    """lambda decays linearly from `lambda_init` to 0 over the first `decay_steps` steps."""
    if decay_steps <= 0:
        return 0.0
    frac = max(0.0, 1.0 - step / decay_steps)
    return lambda_init * frac


def rlsd_loss(
    log_student_tok: Tensor,
    log_teacher_tok: Tensor,
    advantage: Tensor,
    lam: float,
    epsilon_w: float,
) -> tuple[Tensor, Tensor]:
    """Policy-gradient surrogate -mean_t(A_t log pi^S(y_t)) of one rollout, and the token weights."""
    assert not log_teacher_tok.requires_grad, "teacher log-prob must be detached"
    w_t = rlsd_token_weight(log_teacher_tok, log_student_tok.detach(), advantage, epsilon_w)
    a_hat_t = rlsd_token_advantage(advantage, w_t, lam).detach()
    loss = -(a_hat_t * log_student_tok).mean()
    return loss, w_t


class PeriodicTeacherSync:
    """Teacher weights = a snapshot of the LoRA weights, taken at the start and refreshed every `sync_interval`
    steps; teacher passes temporarily load the snapshot into the model."""

    def __init__(self, model, sync_interval: int):
        self.model = model
        self.sync_interval = sync_interval
        self._snapshot: dict[str, Tensor] | None = None
        if sync_interval > 0:
            self.sync()

    def _trainable_named_parameters(self):
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def sync(self) -> None:
        self._snapshot = {n: p.detach().clone() for n, p in self._trainable_named_parameters()}

    def maybe_sync(self, step: int) -> bool:
        if self.sync_interval <= 0:
            return False
        if step > 0 and step % self.sync_interval == 0:
            self.sync()
            return True
        return False

    def forward_teacher(self, policy, teacher_prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        if self.sync_interval <= 0:
            return policy.forward_teacher(teacher_prefix_ids, generated_ids)

        params = self._trainable_named_parameters()
        live = {n: p.detach().clone() for n, p in params}
        with torch.no_grad():
            for n, p in params:
                p.data.copy_(self._snapshot[n])
        try:
            return policy.forward_teacher(teacher_prefix_ids, generated_ids)
        finally:
            with torch.no_grad():
                for n, p in params:
                    p.data.copy_(live[n])
