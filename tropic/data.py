"""Training data and the three contexts of Figure 5 (prompts as in OPSD's data collator).

The student sees only the problem; the teacher additionally sees the reference solution; the reference-only
context is the teacher context with the problem emptied (debiasing, Eq. (4)). Prompts are rendered with the
model's chat template and truncated to `max_length` tokens. The student generates without thinking and the
teacher scores in thinking mode. Olmo-3-7B-Think has no `enable_thinking` switch in its chat template: for it,
`empty_think_suffix` closes the template's opened <think> tag with empty content in the student prompt.

Set TROPIC_TRAIN_DATA_PATH to read the training set from a local copy instead of the Hugging Face Hub.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

OPSD_DATASET_PATH = "siyanzhao/Openthoughts_math_30k_opsd"

_BOXED_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
_TRANSITION_PROMPT = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)


@dataclass
class TropicExample:
    """One training problem with its tokenized student prompt and teacher prefix."""

    question: str
    reference_solution: str
    student_prompt_ids: torch.Tensor
    teacher_prefix_ids: torch.Tensor


def _apply_chat_template_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict],
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    if empty_think_suffix is not None:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if enable_thinking is False:
            text += empty_think_suffix
    else:
        kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    encoded = tokenizer(text, truncation=max_length is not None, max_length=max_length, return_tensors="pt")
    return encoded["input_ids"].squeeze(0)


def build_student_prompt(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    """Student context: the problem only."""
    content = f"Problem: {question}\n\n{_BOXED_INSTRUCTION}"
    messages = [{"role": "user", "content": content}]
    return _apply_chat_template_ids(tokenizer, messages, enable_thinking, max_length, empty_think_suffix)


def build_teacher_prefix(
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    reference_solution: str,
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    """Teacher context: problem, reference solution and transition instruction."""
    content = (
        f"Problem: {question}\n\n"
        f"Here is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{reference_solution}\n=== Reference Solution End ===\n"
        f"{_TRANSITION_PROMPT}\n"
        f"{_BOXED_INSTRUCTION}"
    )
    messages = [{"role": "user", "content": content}]
    return _apply_chat_template_ids(tokenizer, messages, enable_thinking, max_length, empty_think_suffix)


def build_teacher_context_only_prefix(
    tokenizer: PreTrainedTokenizerBase,
    reference_solution: str,
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    """Reference-only context: the teacher context with the problem emptied."""
    return build_teacher_prefix(tokenizer, "", reference_solution, enable_thinking, max_length, empty_think_suffix)


def load_opsd_math_examples(
    tokenizer: PreTrainedTokenizerBase,
    num_examples: int,
    split: str = "train",
    seed: int = 0,
    only_correct: bool = True,
    teacher_thinking: bool = True,
    student_thinking: bool = False,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> list[TropicExample]:
    """The mathematics subset of OpenThoughts released with OPSD, keeping the problems whose reference
    solution is marked correct (29,434), shuffled with `seed`; the first `num_examples` are returned
    (steps x batch size: each problem is used once)."""
    dataset_path = os.environ.get("TROPIC_TRAIN_DATA_PATH", OPSD_DATASET_PATH)
    ds = load_dataset(dataset_path, split=split)
    if only_correct and "correct" in ds.column_names:
        ds = ds.filter(lambda r: bool(r["correct"]))
    ds = ds.shuffle(seed=seed).select(range(min(num_examples, len(ds))))

    examples: list[TropicExample] = []
    for row in ds:
        question = row["problem"]
        reference_solution = row["solution"]
        student_ids = build_student_prompt(
            tokenizer, question, enable_thinking=student_thinking, max_length=max_length,
            empty_think_suffix=empty_think_suffix,
        )
        teacher_ids = build_teacher_prefix(
            tokenizer, question, reference_solution, enable_thinking=teacher_thinking, max_length=max_length,
            empty_think_suffix=empty_think_suffix,
        )
        examples.append(
            TropicExample(
                question=question,
                reference_solution=reference_solution,
                student_prompt_ids=student_ids,
                teacher_prefix_ids=teacher_ids,
            )
        )
    return examples
