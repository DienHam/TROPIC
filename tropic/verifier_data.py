"""Training data for the verifier-based baselines (RLSD, SDPO): the same problems, filtering, shuffling and
student prompts as tropic/data.py, plus the final answer used to grade the rollouts."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from tropic.data import OPSD_DATASET_PATH, build_student_prompt


@dataclass
class VerifierExample:
    """One training problem with its final answer and tokenized student prompt."""

    question: str
    answer: str
    student_prompt_ids: torch.Tensor


def load_opsd_math_examples_with_answer(
    tokenizer: PreTrainedTokenizerBase,
    num_examples: int,
    split: str = "train",
    seed: int = 0,
    only_correct: bool = True,
    student_thinking: bool = False,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> list[VerifierExample]:
    """Like `tropic.data.load_opsd_math_examples`, keeping only problems with a non-empty `Answer`."""
    dataset_path = os.environ.get("TROPIC_TRAIN_DATA_PATH", OPSD_DATASET_PATH)
    ds = load_dataset(dataset_path, split=split)
    if only_correct and "correct" in ds.column_names:
        ds = ds.filter(lambda r: bool(r["correct"]))
    if "Answer" not in ds.column_names:
        raise ValueError(f"{dataset_path!r} has no 'Answer' column - cannot compute a verifier reward")
    ds = ds.filter(lambda r: r["Answer"] is not None and str(r["Answer"]).strip() != "")
    ds = ds.shuffle(seed=seed).select(range(min(num_examples, len(ds))))

    examples: list[VerifierExample] = []
    for row in ds:
        question = row["problem"]
        student_ids = build_student_prompt(
            tokenizer, question, enable_thinking=student_thinking, max_length=max_length,
            empty_think_suffix=empty_think_suffix,
        )
        examples.append(
            VerifierExample(question=question, answer=str(row["Answer"]), student_prompt_ids=student_ids)
        )
    return examples
