"""Student, teacher and pi^old passes of one LoRA model on a sampled rollout.

The student is the LoRA model under the student context; the frozen teacher is the same model with the LoRA
adapter disabled (the initial weights) under the teacher or reference-only context.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase


class ContextualPolicy:
    """Scores a rollout (generated_ids) under the student, teacher and reference-only contexts.

    Every method returns one row per generated token: row t is the next-token distribution that predicted
    generated_ids[t]. `fixed_teacher=True` (used for every run in the paper) scores the teacher with the
    adapter disabled, i.e. the frozen initial model.
    """

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, fixed_teacher: bool = False):
        self.model = model
        self.tokenizer = tokenizer
        self.fixed_teacher = fixed_teacher
        if fixed_teacher and not hasattr(model, "disable_adapter"):
            raise ValueError(
                "fixed_teacher=True requires a PEFT model (the frozen teacher is the model with its adapter disabled)"
            )

    @staticmethod
    def _score_logits(model: PreTrainedModel, prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        device = model.device
        prefix_ids = prefix_ids.to(device)
        generated_ids = generated_ids.to(device)
        gen_len = generated_ids.shape[0]
        full_ids = torch.cat([prefix_ids, generated_ids], dim=0).unsqueeze(0)
        out = model(
            input_ids=full_ids,
            attention_mask=torch.ones_like(full_ids),
            logits_to_keep=gen_len + 1,
        )
        return out.logits[0, :gen_len, :]

    @classmethod
    def _score(cls, model: PreTrainedModel, prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        return F.log_softmax(cls._score_logits(model, prefix_ids, generated_ids), dim=-1)

    @classmethod
    def _score_no_grad_eval(cls, model: PreTrainedModel, prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return cls._score(model, prefix_ids, generated_ids).detach()
        finally:
            if was_training:
                model.train()

    @classmethod
    def _score_logits_no_grad_eval(cls, model: PreTrainedModel, prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return cls._score_logits(model, prefix_ids, generated_ids).detach()
        finally:
            if was_training:
                model.train()

    def forward_student(self, student_prompt_ids: Tensor, generated_ids: Tensor) -> Tensor:
        """log pi^S_t with gradient."""
        return self._score(self.model, student_prompt_ids, generated_ids)

    def forward_teacher(self, teacher_prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        """log pi^T_t of the frozen teacher, no gradient (OPSD)."""
        if self.fixed_teacher:
            with self.model.disable_adapter():
                return self._score_no_grad_eval(self.model, teacher_prefix_ids, generated_ids)
        return self._score_no_grad_eval(self.model, teacher_prefix_ids, generated_ids)

    def forward_teacher_logits(self, teacher_prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        """Teacher logits z^T_t (problem and reference in context), no gradient."""
        if self.fixed_teacher:
            with self.model.disable_adapter():
                return self._score_logits_no_grad_eval(self.model, teacher_prefix_ids, generated_ids)
        return self._score_logits_no_grad_eval(self.model, teacher_prefix_ids, generated_ids)

    def forward_teacher_context_only(self, context_only_prefix_ids: Tensor, generated_ids: Tensor) -> Tensor:
        """Reference-only logits z^R_t (problem emptied), no gradient; used by the debiasing of Eq. (4)."""
        if self.fixed_teacher:
            with self.model.disable_adapter():
                return self._score_logits_no_grad_eval(self.model, context_only_prefix_ids, generated_ids)
        return self._score_logits_no_grad_eval(self.model, context_only_prefix_ids, generated_ids)

    def forward_checkpoint(self, student_prompt_ids: Tensor, generated_ids: Tensor) -> Tensor:
        """log pi^old_t: the student before the update, cached without gradient."""
        return self._score_no_grad_eval(self.model, student_prompt_ids, generated_ids)

    def forward_all(
        self, student_prompt_ids: Tensor, teacher_prefix_ids: Tensor, generated_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        log_student = self.forward_student(student_prompt_ids, generated_ids)
        log_teacher = self.forward_teacher(teacher_prefix_ids, generated_ids)
        log_old = self.forward_checkpoint(student_prompt_ids, generated_ids)

        gen_len = generated_ids.shape[0]
        assert log_student.shape[0] == gen_len, (log_student.shape, gen_len)
        assert log_teacher.shape[0] == gen_len, (log_teacher.shape, gen_len)
        assert log_old.shape[0] == gen_len, (log_old.shape, gen_len)
        assert log_student.shape == log_teacher.shape == log_old.shape

        return log_student, log_teacher, log_old
