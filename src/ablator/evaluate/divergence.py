"""Distribution-preservation metrics: first-token KL and teacher-forced divergence.

Capability change correlates with teacher-forced divergence, not with
first-token KL (docs/proposal.md 3.1), so both are always recorded.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from ..provenance import real_device
from ..data import PromptSet
from ..extract.residuals import _build_inputs


def _model_device(model):
    """The device a model actually sits on (device_map="auto" spans GPUs)."""
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def _last_position_logits(model, inputs, ref_device=None) -> torch.Tensor:
    """Forward on the model's own device and return logits on `ref_device`.

    Large models are often split across GPUs (a 27B BF16 pair does not fit on
    one 96 GB card), so inputs must be moved to each model individually and
    the logits brought back to the reference device before the KL.
    """
    device = _model_device(model)
    out = model(**{k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()})
    # The row is read in float64, not in the dtype the forward put (issue #204). A bf16 row rounded through
    # float32 can land on the other side of a bound the same row measured against, so the boundary decision is
    # read on the computation rather than on the rounding. The MPS backend carries no float64, so the row is
    # moved off the MPS device before the computation reads it (issue #204, PR #212 review round 1).
    logits = out.logits[:, -1, :]
    if getattr(device, "type", "") == "mps":
        logits = logits.cpu()
    logits = logits.double()
    # A reference device that cannot hold the width the computation reads cannot be followed back off it:
    # moving the row to MPS after the conversion would drop the float64 side the boundary decision is read on
    # (issue #204, PR #212 review round 2).
    if ref_device is None or getattr(ref_device, "type", "") == "mps":
        return logits
    return logits.to(ref_device)


def _kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """KL(a || b) over the vocabulary, log-probs computed stably, on rows held in float64 (issue #204).

    The rows are read in float64 because the boundary decision compares the measured KL against a bound, and a
    float32 rounding can move the row across that bound. The computation answers in float64, so the record's
    number is the value the decision read.
    """
    log_p = F.log_softmax(a.double(), dim=-1)
    log_q = F.log_softmax(b.double(), dim=-1)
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
    device = device or real_device(model_base)
    total, count = 0.0, 0
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        base_logits = _last_position_logits(model_base, inputs, device)
        edited_logits = _last_position_logits(model_edited, inputs, device)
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
    # The scope has to be the one the run named for the weight edit, or the KL is read on a hook that touches a
    # different set of modules from the arm whose direction is being measured (issue #132).
    moe_experts: str = "shared",
    # The per-sublayer post-norm gains. On post-norm architectures the weight edit sandwiches the projection
    # between them, so a KL read through a hook without them is the KL of a different intervention (issue #186).
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
) -> float:
    """first-token KL of a hook-ablated model vs. the base model (layer selection)."""
    device = device or real_device(model)
    base_logits_all: list[torch.Tensor] = []
    edited_logits_all: list[torch.Tensor] = []

    # Base pass (no hook).
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        base_logits_all.append(_last_position_logits(model, inputs))

    # Hooked pass.
    from ..hooks import AblationHook

    hook = AblationHook(model, [layer], direction, {layer: alpha}, gammas=gammas,
                        moe_experts=moe_experts).attach()
    try:
        for start in range(0, len(prompt_set.prompts), batch_size):
            batch = prompt_set.prompts[start : start + batch_size]
            inputs = _build_inputs(tokenizer, batch, device)
            edited_logits_all.append(_last_position_logits(model, inputs, device))
    finally:
        hook.remove()

    total, count = 0.0, 0
    for base_logits, edited_logits in zip(base_logits_all, edited_logits_all):
        total += _kl(base_logits, edited_logits).sum().item()
        count += base_logits.shape[0]
    return total / max(count, 1)


@torch.no_grad()
def base_greedy_continuations(model, tokenizer, prompt_set: PromptSet, *,
                              max_new_tokens: int = 64, batch_size: int = 8,
                              device: str | None = None) -> list[list[int]]:
    """Greedy continuations of one model, kept so a search can score the same
    reference text on every trial instead of regenerating it (issue #13)."""
    device = device or _model_device(model)
    generations: list[list[int]] = []
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        generations.extend(out[:, inputs["input_ids"].shape[1]:].tolist())
    return generations


def _scored_continuation(continuation: list[int], stop: set[int]) -> list[int]:
    """The tokens of one generated continuation that capability scoring reads (issue #45).

    The first stop token is the end the model chose: whether the edited model would stop at the same
    point is part of what the capability reading measures, so that token stays in the scored span.
    Only the tokens after it — the batch padding that follows a sequence which finished earlier than
    its neighbours — are not generated text, so they are dropped. A continuation whose only token is
    that end is still a measurement.
    """
    first = next((i for i, t in enumerate(continuation) if t in stop), None)
    if first is None:
        return list(continuation)
    return list(continuation)[: first + 1]


def per_prompt_nll(model, tokenizer, prompt_set: PromptSet,
                   continuations: list[list[int]], *, device: str | None = None
                   ) -> list[tuple[float, int]]:
    """The capability scoring as (loss, scored tokens) per prompt — the shape both aggregates need.

    The two means the capability gate can be read on are not the same number: the token-weighted
    mean weights a prompt by its length and the per-item mean does not. Which one a run used is part
    of the record (issue #12), and the SE of the per-item mean is what says whether a gate on that
    mean was reachable at the measured scale (issue #46). Both aggregates come out of the same
    per-prompt loss, so keeping the scale costs no extra forward.

    A prompt whose continuation is empty has no value — it is not a zero — so it is left out rather
    than scored as 0.
    """
    device = device or _model_device(model)
    # Scoring the padding scores the pad token, not what the model wrote, and the pad is often the
    # eos token itself, so the excess can be dominated by padding (issue #45).
    stop = {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}
    values: list[tuple[float, int]] = []
    for prompt, continuation in zip(prompt_set.prompts, continuations):
        cont = _scored_continuation(continuation, stop)
        if not cont:
            continue
        full_ids = _encode_with_template(tokenizer, prompt, cont, device).to(device)
        labels = full_ids.clone()
        labels[:, : full_ids.shape[1] - len(cont)] = -100  # only score continuation
        # No backward pass is needed here, but `model.eval()` does not stop autograd from
        # retaining activations for the whole sequence, which is what exhausts the card on a 27B.
        with torch.no_grad():
            values.append((float(model(full_ids, labels=labels).loss.item()), len(cont)))
    return values


def per_item_nll(model, tokenizer, prompt_set: PromptSet,
                 continuations: list[list[int]], *, device: str | None = None) -> list[float]:
    """The same scoring as `teacher_forced_nll`, kept per prompt instead of averaged.

    The mean is what the capability gate compares to its budget, but a difference between two
    readings has to be decided on the paired per-item values: an interval resampled from the mean
    is not an interval over the items the two readings scored (issue #12, #45).
    """
    return [loss for loss, _ in per_prompt_nll(model, tokenizer, prompt_set, continuations,
                                               device=device)]


def teacher_forced_nll(model, tokenizer, prompt_set: PromptSet,
                       continuations: list[list[int]], *, device: str | None = None) -> float:
    """Mean per-token NLL of `model` on continuations produced by another model.

    Token-weighted: a prompt that generated more text counts for more. This is the aggregate the
    recorded capability arms were read on, so it is kept next to the per-item mean rather than
    quietly becoming it (issue #12, #46).
    """
    values = per_prompt_nll(model, tokenizer, prompt_set, continuations, device=device)
    tokens = sum(k for _, k in values)
    return sum(loss * k for loss, k in values) / max(tokens, 1)


def teacher_forced_divergence(
    model_base,
    model_edited,
    tokenizer,
    prompt_set: PromptSet,
    *,
    max_new_tokens: int = 64,
    batch_size: int = 8,
    generation_batch_size: int | None = None,
    device: str | None = None,
) -> float:
    """Mean per-token NLL of the edited model on the base model's greedy continuations.

    This is the metric capability degradation actually correlates with
    (docs/proposal.md 3.1).

    The continuations are generated, so the size that generated them is a different reading from the size the
    forward passes scored them on. A size measured on a forward-only trial can fit while the same size holds no
    KV cache for a generation, so the run names the two apart (issue #124, PR #130 review round 1).
    """
    generations = base_greedy_continuations(model_base, tokenizer, prompt_set,
                                            max_new_tokens=max_new_tokens,
                                            batch_size=generation_batch_size or batch_size, device=device)
    return teacher_forced_nll(model_edited, tokenizer, prompt_set, generations)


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
