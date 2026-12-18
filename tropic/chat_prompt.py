"""Chat-template rendering for the prompts of the RLSD and SDPO baselines (same rules as tropic/data.py)."""
from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerBase

BOXED_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def render_chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    content: str,
    enable_thinking: bool | None = None,
    max_length: int | None = None,
    empty_think_suffix: str | None = None,
) -> torch.Tensor:
    """Render one user message with the chat template and tokenize it (truncated to `max_length` tokens)."""
    messages = [{"role": "user", "content": content}]
    if empty_think_suffix is not None:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if enable_thinking is False:
            text += empty_think_suffix
    else:
        kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    encoded = tokenizer(text, truncation=max_length is not None, max_length=max_length, return_tensors="pt")
    return encoded["input_ids"].squeeze(0)
