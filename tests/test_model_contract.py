from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tropic.model import ContextualPolicy


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, vocab_size)
        self.vocab_size = vocab_size

    @property
    def device(self):
        return self.proj.weight.device

    def forward(self, input_ids, attention_mask=None, logits_to_keep=0):
        h = self.embed(input_ids)
        logits = self.proj(h)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


def test_forward_checkpoint_reads_live_params_not_a_frozen_copy():
    torch.manual_seed(0)
    model = _TinyLM()
    tokenizer = None
    policy = ContextualPolicy(model, tokenizer)

    student_prompt_ids = torch.randint(0, 32, (5,))
    generated_ids = torch.randint(0, 32, (4,))

    model.train()
    log_old_before = policy.forward_checkpoint(student_prompt_ids, generated_ids)

    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)

    log_old_after = policy.forward_checkpoint(student_prompt_ids, generated_ids)

    assert not torch.allclose(log_old_before, log_old_after), (
        "forward_checkpoint must reflect the CURRENT live parameters - if this "
        "matches, something reintroduced a stale cached/frozen copy."
    )


def test_forward_checkpoint_and_teacher_restore_training_mode():
    model = _TinyLM()
    policy = ContextualPolicy(model, None)
    student_prompt_ids = torch.randint(0, 32, (5,))
    teacher_prefix_ids = torch.randint(0, 32, (6,))
    generated_ids = torch.randint(0, 32, (4,))

    model.train()
    policy.forward_checkpoint(student_prompt_ids, generated_ids)
    assert model.training is True, "forward_checkpoint must restore .train() mode"

    policy.forward_teacher(teacher_prefix_ids, generated_ids)
    assert model.training is True, "forward_teacher must restore .train() mode"

    model.eval()
    policy.forward_checkpoint(student_prompt_ids, generated_ids)
    assert model.training is False, "forward_checkpoint must restore .eval() mode too"


def test_forward_checkpoint_output_has_no_grad():
    model = _TinyLM()
    policy = ContextualPolicy(model, None)
    student_prompt_ids = torch.randint(0, 32, (5,))
    generated_ids = torch.randint(0, 32, (4,))

    model.train()
    log_old = policy.forward_checkpoint(student_prompt_ids, generated_ids)
    assert log_old.requires_grad is False

    log_teacher = policy.forward_teacher(student_prompt_ids, generated_ids)
    assert log_teacher.requires_grad is False

    log_student = policy.forward_student(student_prompt_ids, generated_ids)
    assert log_student.requires_grad is True


def test_forward_teacher_logits_matches_forward_teacher_after_log_softmax():
    model = _TinyLM()
    policy = ContextualPolicy(model, None)
    teacher_prefix_ids = torch.randint(0, 32, (6,))
    generated_ids = torch.randint(0, 32, (4,))

    log_teacher = policy.forward_teacher(teacher_prefix_ids, generated_ids)
    teacher_logits = policy.forward_teacher_logits(teacher_prefix_ids, generated_ids)

    assert torch.allclose(F.log_softmax(teacher_logits, dim=-1), log_teacher, atol=1e-6)
    assert not torch.allclose(teacher_logits.exp().sum(dim=-1), torch.ones(4), atol=1e-3)


def test_forward_teacher_context_only_returns_raw_logits():
    model = _TinyLM()
    policy = ContextualPolicy(model, None)
    context_only_prefix_ids = torch.randint(0, 32, (3,))
    generated_ids = torch.randint(0, 32, (4,))

    logits = policy.forward_teacher_context_only(context_only_prefix_ids, generated_ids)
    assert logits.requires_grad is False
    assert logits.shape == (4, model.vocab_size)
    assert not torch.allclose(logits.exp().sum(dim=-1), torch.ones(4), atol=1e-3)


def test_forward_teacher_logits_restores_training_mode_and_no_grad():
    model = _TinyLM()
    policy = ContextualPolicy(model, None)
    teacher_prefix_ids = torch.randint(0, 32, (6,))
    generated_ids = torch.randint(0, 32, (4,))

    model.train()
    out = policy.forward_teacher_logits(teacher_prefix_ids, generated_ids)
    assert model.training is True
    assert out.requires_grad is False

