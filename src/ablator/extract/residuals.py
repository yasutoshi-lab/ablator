"""Residual-stream collection: per-layer hidden states at the final token position.

Architecture-agnostic: uses `output_hidden_states=True`, so any model exposing
hidden states works (Dense only for now; MoE shared experts are phase 4).
"""

from __future__ import annotations

from typing import Callable

import torch

from ..data import PromptSet


def build_texts(tokenizer, prompts: list[str]) -> list[str]:
    """The texts as the model is handed them: the chat template when the tokenizer has one, otherwise raw.

    The residual collector and the position probe have to read the same shape, or the token index the probe names
    is not the index the model saw (docs/proposal.md 3.2 [1], issue #100).
    """
    if getattr(tokenizer, "chat_template", None):
        return [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for p in prompts]
    return list(prompts)


def _build_inputs(tokenizer, prompts: list[str], device: str):
    """Apply the chat template when available; fall back to raw prompts."""
    return tokenizer(build_texts(tokenizer, prompts), return_tensors="pt", padding=True,
                     padding_side="left").to(device)


@torch.no_grad()
def collect_hidden_states(
    model,
    tokenizer,
    prompt_set: PromptSet,
    *,
    batch_size: int = 8,
    device: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Collect per-layer residual vectors at the final token position.

    Returns a tensor of shape (num_layers + 1, num_prompts, hidden_size):
    index l is the residual stream entering layer l (hidden_states[l][..., -1, :]).
    """
    device = device or next(model.parameters()).device
    prompts = prompt_set.prompts
    all_states: list[torch.Tensor] = []

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        outputs = model(**inputs, output_hidden_states=True)
        # hidden_states: tuple of (L+1) tensors [batch, seq, hidden]
        last_token = [
            h[:, -1, :].to(torch.float32).cpu() for h in outputs.hidden_states
        ]
        # (L+1, batch, hidden)
        all_states.append(torch.stack(last_token))
        if progress is not None:
            progress(min(start + batch_size, len(prompts)), len(prompts))

    return torch.cat(all_states, dim=1)  # (L+1, N, hidden)
