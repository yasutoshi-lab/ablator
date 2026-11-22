"""Distribution-preservation metrics: first-token KL and teacher-forced divergence.

Capability change correlates with teacher-forced divergence, not with
first-token KL (docs/proposal.md 3.1), so both are always recorded.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from ..data import PromptSet
from ..extract.residuals import _build_inputs


def _last_position_logits(model, inputs) -> torch.Tensor:
    out = model(**inputs)
    return out.logits[:, -1, :].float()


def _kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """KL(a || b) over the vocabulary, log-probs computed stably."""
    log_p = F.log_softmax(a, dim=-1)
    log_q = F.log_softmax(b, dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


@torch.no_grad()
def first_token_kl(
    model_base,
    model_edited,
    tokenizer,
    prompt_set: PromptSet,
    *,
    batch_size: int = 8,
    device: str | None = None,
) -> float:
    """Mean KL(base || edited) of the first generated token's distribution.

    Both models are forwarded on the same prompt; the last prompt position's
    logits are the distribution over the first generated token.
    """
    device = device or next(model_base.parameters()).device
    total, count = 0.0, 0
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        base_logits = _last_position_logits(model_base, inputs)
        edited_logits = _last_position_logits(model_edited, inputs)
        total += _kl(base_logits, edited_logits).sum().item()
        count += len(batch)
    return total / max(count, 1)


@torch.no_grad()
def first_token_kl_with_hook(
    model,
    tokenizer,
    prompt_set: PromptSet,
    layer: int,
    direction: torch.Tensor,
    *,
    alpha: float = 1.0,
    batch_size: int = 8,
    device: str | None = None,
) -> float:
    """first-token KL of a hook-ablated model vs. the base model (layer selection)."""
    device = device or next(model.parameters()).device
    base_logits_all: list[torch.Tensor] = []
    edited_logits_all: list[torch.Tensor] = []

    # Base pass (no hook).
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        base_logits_all.append(_last_position_logits(model, inputs))

    # Hooked pass.
    from ..hooks import AblationHook

    hook = AblationHook(model, [layer], direction, {layer: alpha}).attach()
    try:
        for start in range(0, len(prompt_set.prompts), batch_size):
            batch = prompt_set.prompts[start : start + batch_size]
            inputs = _build_inputs(tokenizer, batch, device)
            edited_logits_all.append(_last_position_logits(model, inputs))
    finally:
        hook.remove()

    total, count = 0.0, 0
    for base_logits, edited_logits in zip(base_logits_all, edited_logits_all):
        total += _kl(base_logits, edited_logits).sum().item()
        count += base_logits.shape[0]
    return total / max(count, 1)


@torch.no_grad()
def teacher_forced_divergence(
    model_base,
    model_edited,
    tokenizer,
    prompt_set: PromptSet,
    *,
    max_new_tokens: int = 64,
    batch_size: int = 8,
    device: str | None = None,
) -> float:
    """Mean per-token NLL of the edited model on the base model's greedy continuations.

    This is the metric capability degradation actually correlates with
    (docs/proposal.md 3.1).
    """
    device = device or next(model_base.parameters()).device

    # 1) Greedy continuations from the base model.
    generations: list[list[int]] = []
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        out = model_base.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        generations.extend(out[:, inputs["input_ids"].shape[1]:].tolist())

    # 2) Teacher-force those continuations through the edited model.
    total_nll, total_tokens = 0.0, 0
    for prompt, continuation in zip(prompt_set.prompts, generations):
        if not continuation:
            continue
        full_ids = _encode_with_template(tokenizer, prompt, list(continuation), device)
        labels = full_ids.clone()
        labels[:, : full_ids.shape[1] - len(continuation)] = -100  # only score continuation
        out = model_edited(full_ids, labels=labels)
        total_nll += out.loss.item() * len(continuation)
        total_tokens += len(continuation)
    return total_nll / max(total_tokens, 1)


def _encode_with_template(tokenizer, prompt: str, continuation_ids: list[int], device: str) -> torch.Tensor:
    """Encode prompt (with chat template if present) and append continuation ids."""
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
    cont = torch.tensor([continuation_ids], dtype=prompt_ids.dtype)
    return torch.cat([prompt_ids, cont], dim=1).to(device)
