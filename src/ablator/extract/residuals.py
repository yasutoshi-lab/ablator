"""Residual-stream collection: per-layer hidden states at the final token position.

Architecture-agnostic: uses `output_hidden_states=True`, so any model exposing hidden states works, including
MoE models whose shared expert the edit reaches (issue #135). A model that keeps more than one residual stream
per layer is not covered: the direction is read on one stream, and the record cannot name which stream the model
averaged into the hidden state the collection reads.
"""

from __future__ import annotations

from typing import Callable

import torch

from ..provenance import real_device
from ..data import PromptSet


def render_pair(tokenizer, prompt: str) -> tuple[str, str]:
    """The item as the model is handed it, rendered twice: without the generation prompt and with it (issue #100).

    The first render ends where the user turn ends, which is the end-of-turn marker the template wrote rather than
    the last word of the content. The second ends where the model begins generating. A tokenizer with no chat
    template writes the prompt as it is, so the two renders are the same text and the two positions are one place.
    """
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        return (tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False),
                tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return prompt, prompt


def build_texts(tokenizer, prompts: list[str]) -> list[str]:
    """The texts as the model is handed them: the chat template when the tokenizer has one, otherwise raw.

    The residual collector and the position probe have to read the same shape, or the token index the probe names
    is not the index the model saw (docs/proposal.md 3.2 [1], issue #100).
    """
    return [render_pair(tokenizer, prompt)[1] for prompt in prompts]


def tokenize_rendered(tokenizer, texts, **kwargs):
    """The texts `render_pair` wrote, as the token ids the model reads (issue #269).

    A chat template writes the special tokens the model expects itself (Llama-3's `<|begin_of_text|>`, Gemma's
    `<bos>`), so a rendered text is tokenized without the tokenizer adding its own: adding them puts a second BOS
    in front of the turn. A tokenizer with no template hands the raw prompt over, and that one takes the
    tokenizer's special tokens as before. Every path that tokenizes a rendered prompt reads through here, so the
    prefix a continuation is generated after is the prefix its likelihood is scored on.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer(texts, add_special_tokens=False, **kwargs)
    return tokenizer(texts, **kwargs)


def _build_inputs(tokenizer, prompts: list[str], device: str):
    """Apply the chat template when available; fall back to raw prompts."""
    return tokenize_rendered(tokenizer, build_texts(tokenizer, prompts), return_tensors="pt", padding=True,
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
    device = device or real_device(model)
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

    if not all_states:
        # An empty prompt set reads no residual. It is answered as a stack with no prompts in it, the shape a
        # non-empty set has, instead of `torch.cat([])` raising (issue #193).
        from ..edit.weights import layer_count_from

        config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        layers, _ = layer_count_from(model.config)
        if layers is None:
            raise ValueError("an empty prompt set reads no residual, and the config names no layer count to shape "
                             "the empty stack with (issue #193)")
        return torch.empty((layers + 1, 0, int(config.hidden_size)), dtype=torch.float32)
    return torch.cat(all_states, dim=1)  # (L+1, N, hidden)
