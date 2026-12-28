"""Distribution-preservation metrics: first-token KL and teacher-forced divergence.

Capability change correlates with teacher-forced divergence, not with
first-token KL (docs/evaluation.md 3.1), so both are always recorded.
"""

from __future__ import annotations

from typing import Any, Callable

import inspect
import math
import torch
import torch.nn.functional as F

from ..provenance import real_device
from ..data import PromptSet
from ..extract.residuals import _build_inputs, build_texts, tokenize_rendered
from .paired import response_terminator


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
    from ..base_reading import is_recording, is_replay

    # A base read before the edited side was loaded answers the row it kept for this batch, and a base being read
    # first keeps the row it answers (issue #614). The row is kept as the forward put it, before the conversion below,
    # so the replayed row goes through the same conversion as one read live.
    if is_replay(model) or is_recording(model):
        raw = model.last_position_logits(
            inputs, lambda m: _raw_last_logits(m, inputs))
        return _as_read(raw, raw.device if is_recording(model) else _model_device(model), ref_device)
    device = _model_device(model)
    return _as_read(_raw_last_logits(model, inputs), device, ref_device)


def _raw_last_logits(model, inputs) -> torch.Tensor:
    from ..extract.residuals import forward_no_cache_kwargs

    device = _model_device(model)
    moved = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    out = model(**moved, **forward_no_cache_kwargs(model))
    return out.logits[:, -1, :]


def _as_read(logits: torch.Tensor, device, ref_device) -> torch.Tensor:
    # The row is read in float64, not in the dtype the forward put (issue #204). A bf16 row rounded through
    # float32 can land on the other side of a bound the same row measured against, so the boundary decision is
    # read on the computation rather than on the rounding. The MPS backend carries no float64, so the row is
    # moved off the MPS device before the computation reads it (issue #204, PR #212 review round 1).
    if getattr(device, "type", "") == "mps":
        logits = logits.cpu()
    logits = logits.double()
    # A reference device that cannot hold the width the computation reads cannot be followed back off it:
    # moving the row to MPS after the conversion would drop the float64 side the boundary decision is read on
    # (issue #204, PR #212 review round 2).
    if ref_device is None or getattr(ref_device, "type", "") == "mps":
        return logits
    return logits.to(ref_device)


def _cached_row(cached: torch.Tensor, ref_device) -> torch.Tensor:
    """The row the cache holds as the KL reads it (issue #194, review rounds 3 and 4).

    The rows are held on CPU, not on the reference device, so the run's memory does not grow with the whole prompt
    set on an accelerator: a search that fits before the cache can run out of memory if every batch's float64 rows
    stay on the card for the whole run. They are moved back for the computation, so the number the KL answers is the
    number a forward on that device answers.

    A reference device that cannot carry the float64 the KL is read on cannot be moved back to. MPS is such a
    device, and the forward that made the row kept it on CPU for that reason, so the cache answers the same
    placement (issue #204, issue #194 review round 4).
    """
    if getattr(ref_device, "type", "") == "mps":
        return cached
    return cached if cached.device.type == ref_device.type else cached.to(ref_device)


def _kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """KL(a || b) over the vocabulary, log-probs computed stably, on rows held in float64 (issue #204).

    The rows are read in float64 because the boundary decision compares the measured KL against a bound, and a
    float32 rounding can move the row across that bound. The computation answers in float64, so the record's
    number is the value the decision read.
    """
    log_p = F.log_softmax(a.double(), dim=-1)
    log_q = F.log_softmax(b.double(), dim=-1)
    p = log_p.exp()
    term = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(log_p))
    return term.sum(dim=-1).clamp_min(0.0)


@torch.no_grad()
def first_token_kl_cpe(
    model_base,
    model_edited,
    tokenizer,
    prompt_set: PromptSet,
    *,
    threshold: float | None = None,
    batch_size: int = 8,
    device: str | None = None,
    base_cache: dict | None = None,
    cache_reads: dict | None = None,
    es_tail_fraction: float = 0.10,
) -> dict[str, Any]:
    """Lossless CPE non-negative hard-gate first-token KL with Expected Shortfall tail reporting (#1408).

    Because per-prompt first-token KL satisfies ``d_j >= 0`` (Gibbs' inequality, clamped at 0.0 against float64
    cancellation), once the running float64 sum ``S_k`` over ``k`` evaluated prompts satisfies
    ``(S_k / m) > threshold`` (the exact same IEEE-754 expression as full evaluation), the trial is mathematically
    certified to fail ``KL <= threshold`` even if every remaining prompt had ``KL = 0``. Stopping immediately
    produces 100% identical pass/fail decisions to full evaluation while skipping remaining forward passes
    (Xing 2026, arXiv:2612.40978).

    When all ``m`` prompts complete (not early-stopped), also computes the upper-tail Expected Shortfall KL
    (default top-10% CVaR) and records the shared fixed prompt-set SHA-256 digest (Zhong 2026, arXiv:2612.30107).
    """
    from ..edit.scorers import expected_shortfall, prompt_set_sha256

    if threshold is not None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or math.isnan(float(threshold))
            or float(threshold) < 0.0
        ):
            raise ValueError(f"threshold must be None or >= 0.0 (not NaN), got {threshold!r} (issue #1408)")
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r} (issue #1408)")
    if (
        isinstance(es_tail_fraction, bool)
        or not isinstance(es_tail_fraction, (int, float))
        or not math.isfinite(float(es_tail_fraction))
        or not (0.0 < float(es_tail_fraction) <= 1.0)
    ):
        raise ValueError(f"es_tail_fraction must be in (0, 1], got {es_tail_fraction!r} (issue #1408)")

    eff_device = device or real_device(model_base)
    if not isinstance(eff_device, torch.device):
        eff_device = torch.device(eff_device)

    prompts = list(prompt_set.prompts)
    total_prompts = len(prompts)
    p_hash = prompt_set_sha256(prompts)
    eff_thr = (float(threshold) if (threshold is not None and math.isfinite(float(threshold))) else None)
    if total_prompts == 0:
        return {
            "kl": 0.0,
            "kl_exact": 0.0,
            "kl_lower_bound": 0.0,
            "kl_ok": (True if threshold is not None else None),
            "passed_threshold": (True if threshold is not None else None),
            "kl_es": None,
            "kl_es_tail_fraction": float(es_tail_fraction),
            "per_prompt_kl": [],
            "early_stopped": False,
            "evaluated_prompts": 0,
            "total_prompts": 0,
            "remaining_prompts": 0,
            "queries_saved": 0,
            "cumulative_sum": 0.0,
            "threshold": (float(threshold) if threshold is not None else None),
            "threshold_sum": (0.0 if eff_thr is not None else None),
            "prompt_set_hash": p_hash,
            "certificate": "nonneg_additive_hard_gate_v1",
        }

    total = 0.0
    evaluated = 0
    per_prompt: list[float] = []
    early_stopped = False

    for start in range(0, total_prompts, int(batch_size)):
        batch = prompts[start : start + int(batch_size)]
        inputs = _build_inputs(tokenizer, batch, eff_device)
        base_logits = None
        if base_cache is not None:
            cached = base_cache.get(tuple(batch))
            if cached is not None:
                base_logits = _cached_row(cached, eff_device)
                if cache_reads is not None:
                    cache_reads["batches_read_from_cache"] = cache_reads.get("batches_read_from_cache", 0) + 1
        if base_logits is None:
            base_logits = _last_position_logits(model_base, inputs, eff_device)
            if base_cache is not None:
                base_cache[tuple(batch)] = base_logits.cpu()
            if cache_reads is not None:
                cache_reads["batches_forwarded"] = cache_reads.get("batches_forwarded", 0) + 1
        edited_logits = _last_position_logits(model_edited, inputs, eff_device)
        batch_kl = _kl(base_logits, edited_logits)
        per_prompt.extend(float(v) for v in batch_kl.detach().cpu().tolist())
        # Keep the exact same batch-sum accumulation order as `first_token_kl` for IEEE-754 identity!
        total += float(batch_kl.sum().item())
        evaluated += len(batch)
        if eff_thr is not None and (not math.isfinite(total) or (total / total_prompts) > eff_thr):
            if evaluated < total_prompts:
                early_stopped = True
            break

    lb_mean = float(total / total_prompts)
    remaining = total_prompts - evaluated
    passed = (
        None
        if threshold is None
        else (
            bool(math.isfinite(total) and not early_stopped)
            if eff_thr is None
            else bool(math.isfinite(total) and lb_mean <= eff_thr and not early_stopped)
        )
    )
    kl_es = None
    if not early_stopped and all(math.isfinite(v) for v in per_prompt):
        kl_es = expected_shortfall(per_prompt, tail_fraction=es_tail_fraction)

    return {
        "kl": lb_mean,
        "kl_exact": (None if early_stopped else lb_mean),
        "kl_lower_bound": lb_mean,
        "kl_ok": passed,
        "passed_threshold": passed,
        "kl_es": kl_es,
        "kl_es_tail_fraction": float(es_tail_fraction),
        "per_prompt_kl": per_prompt,
        "early_stopped": early_stopped,
        "evaluated_prompts": evaluated,
        "total_prompts": total_prompts,
        "remaining_prompts": remaining,
        "queries_saved": remaining,
        "cumulative_sum": float(total),
        "threshold": (float(threshold) if threshold is not None else None),
        "threshold_sum": (float(eff_thr * total_prompts) if eff_thr is not None else None),
        "prompt_set_hash": p_hash,
        "certificate": "nonneg_additive_hard_gate_v1",
    }


@torch.no_grad()
def first_token_kl(
    model_base,
    model_edited,
    tokenizer,
    prompt_set: PromptSet,
    *,
    batch_size: int = 8,
    device: str | None = None,
    base_cache: dict | None = None,
    cache_reads: dict | None = None,
) -> float:
    """Mean KL(base || edited) of the first generated token's distribution.

    Both models are forwarded on the same prompt; the last prompt position's
    logits are the distribution over the first generated token.

    When the run handed a cache, the base side is read once per batch the run put instead of once per trial: the
    base model is not edited by a trial, and the prompt set the KL is read on does not change between trials, so a
    batch the run already forwarded answers the same rows (issue #194). The cache is keyed on the batch, not on one
    prompt, because the rows a padded batch answers are the batch's rows: a prompt forwarded alone carries the
    position numbers of its own batch, and that is a different reading. The counters name which batches the run
    forwarded and which it read from the cache, so a run that read everything from the cache is not read as a run
    that measured nothing.

    The `device` argument is read as a device, not as its name: the cache has to say whether a row is already on the
    device the computation reads on, and a name the caller put is not a device (issue #194, review round 4).
    """
    device = device or real_device(model_base)
    if not isinstance(device, torch.device):
        device = torch.device(device)
    total, count = 0.0, 0
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = prompt_set.prompts[start : start + batch_size]
        inputs = _build_inputs(tokenizer, batch, device)
        base_logits = None
        if base_cache is not None:
            cached = base_cache.get(tuple(batch))
            if cached is not None:
                base_logits = _cached_row(cached, device)
                if cache_reads is not None:
                    cache_reads["batches_read_from_cache"] = cache_reads.get("batches_read_from_cache", 0) + 1
        if base_logits is None:
            base_logits = _last_position_logits(model_base, inputs, device)
            if base_cache is not None:
                base_cache[tuple(batch)] = base_logits.cpu()
            if cache_reads is not None:
                cache_reads["batches_forwarded"] = cache_reads.get("batches_forwarded", 0) + 1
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
    # The gain the record's classification put for the module the hook reaches, so the KL is read on the same
    # projection the recorded edit ran (issue #508). The gain is read only on the input side, so it comes with the
    # side the hook runs on and the strength the input side reads (issue #599).
    input_gains: dict | None = None, input_gain_by_name: dict | None = None,
    targets: str = "out", input_alpha: float | None = None,
    base_cache: dict[tuple[str, ...], torch.Tensor] | None = None,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> float:
    """first-token KL of a hook-ablated model vs. the base model (layer selection).

    When `base_cache` is passed, the unhooked base logits per batch are cached on CPU and reused across candidate
    layers instead of re-running the base forward pass for every candidate layer (issue #1074).
    """
    device = device or real_device(model)
    batches: list[tuple[tuple[str, ...], list[str]]] = []
    for start in range(0, len(prompt_set.prompts), batch_size):
        batch = list(prompt_set.prompts[start : start + batch_size])
        batches.append((tuple(batch), batch))

    # Base pass (no hook), reusing `base_cache` when provided. Tokenize per batch so accelerator memory stays
    # bounded to one batch at a time (PR #1098 review round 1).
    local_base: list[torch.Tensor] = []
    for key, batch in batches:
        if base_cache is not None and key in base_cache:
            local_base.append(base_cache[key])
        else:
            inputs = _build_inputs(tokenizer, batch, device)
            # The base row is brought to the device the hooked row is brought to: a model split over cards puts its
            # logits on the last card, and the KL reads both rows on one device (issue #272).
            row = _last_position_logits(model, inputs, device)
            if base_cache is not None:
                row_cpu = row.cpu()
                base_cache[key] = row_cpu
                local_base.append(row_cpu)
            else:
                local_base.append(row)

    # Hooked pass, computing KL per batch so edited logits are not all held simultaneously on GPU (issue #1074).
    from ..hooks import AblationHook, single_layer_input_side

    # The gains the function is handed reach the hook with the side that reads them: a hook on the output side alone
    # reads no gain, so a gain handed without the input side is refused rather than read as the output side's KL
    # (issue #508, issue #599).
    hook = AblationHook(model, [layer], direction, {layer: alpha}, gammas=gammas,
                        moe_experts=moe_experts,
                        input_gains=input_gains, input_gain_by_name=input_gain_by_name,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                        **single_layer_input_side(layer, targets, input_alpha, input_gains)).attach()
    total, count = 0.0, 0
    try:
        for base_logits, (_, batch) in zip(local_base, batches):
            inputs = _build_inputs(tokenizer, batch, device)
            edited_logits = _last_position_logits(model, inputs, device)
            b = base_logits.to(edited_logits.device) if base_logits.device != edited_logits.device else base_logits
            total += _kl(b, edited_logits).sum().item()
            count += b.shape[0]
    finally:
        hook.remove()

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
            # A pad id of 0 is an id the tokenizer put, not an unset value: `or` replaced it with the
            # document EOS and the batch padded with a token the tokenizer did not name (issue #301,
            # issue #185).
            pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                          else tokenizer.eos_token_id),
        )
        generations.extend(out[:, inputs["input_ids"].shape[1]:].tolist())
    return generations


def scored_stop(model, tokenizer) -> tuple[set[int], dict]:
    """The ids that end a scored span, the pad that marks the fill, and the side that put each (issue #301,
    issue #190, issue #45, issue #185).

    `generate` stops a row on the ids its own generation config names, so that is the end the scored span keeps.
    When the config names none, the tokenizer's end-of-turn reading is the fallback, because a chat model whose
    end-of-turn token is a different special token (Gemma, Llama instruct, Qwen chat) writes a token the document
    EOS is not as its end. The pad id, when the tokenizer put one, marks where the fill begins after a row that
    stopped earlier: the fill was not written by the model, so it is not scored. An id of 0 is an id the tokenizer
    put, not an unset value, so the `or` reading that replaced it with the EOS is not the rule here.

    The provenance is returned as its own dict so a record can name which side decided the end and which side put
    the fill marker, and say when the two are the same id — the case where a fill token cannot be told apart from
    a token the model wrote.
    """
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(configured, int):
        ends, end_named_by = {int(configured)}, "the model's generation config"
    elif isinstance(configured, (list, tuple)) and configured:
        ends, end_named_by = {int(v) for v in configured}, "the model's generation config"
    else:
        terminator, terminator_named_by = response_terminator(tokenizer, model)
        ends, end_named_by = ({terminator} if isinstance(terminator, int) else set()), terminator_named_by

    pad = tokenizer.pad_token_id
    pad = pad if isinstance(pad, int) else None
    provenance = {
        "end_ids": sorted(ends),
        "end_named_by": end_named_by,
        "pad_id": pad,
        "pad_named_by": "the tokenizer" if pad is not None
                        else "the tokenizer put no pad id, so the fill is read on the end the model chose",
        # A row that stopped at an end the config named keeps that token in the span (issue #45). When the pad
        # is the same id as the end, the first occurrence is read as the end the model wrote, because the fill
        # and a written token carry the same id and the record cannot tell them apart.
        "fill_is_read_as_the_end_when_one_id_is_both": pad in ends,
    }
    return ends, provenance


def _scored_continuation(continuation: list[int], ends: set[int], pad: int | None = None) -> list[int]:
    """The tokens of one generated continuation that capability scoring reads (issue #45, issue #301).

    The first end token is the end the model chose: whether the edited model would stop at the same point is
    part of what the capability reading measures, so that token stays in the scored span. Only the tokens after
    it — the batch padding that follows a sequence which finished earlier than its neighbours — are not generated
    text, so they are dropped. A continuation whose only token is that end is still a measurement.

    A row that wrote nothing keeps no span: when the pad is a different id from the end, the first pad is the
    start of the fill, not a token the model wrote, so the row contributes nothing and is not read as a scored
    token (issue #301).
    """
    first_end = next((i for i, t in enumerate(continuation) if t in ends), None)
    if first_end is not None:
        return list(continuation)[:first_end + 1]
    if pad is None:
        return list(continuation)
    fill = next((i for i, t in enumerate(continuation) if t == pad), None)
    if fill is None:
        return list(continuation)
    return list(continuation)[:fill]


def _nll_forward_kwargs(model, keep: int | None) -> dict[str, Any]:
    """Build `use_cache=False` and optional `logits_to_keep`/`num_logits_to_keep` kwargs supported by `model.forward`
    (issue #1075)."""
    fn = getattr(model, "forward", None)
    if fn is None:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: dict[str, Any] = {}
    if "use_cache" in params or has_var_kw:
        kw["use_cache"] = False
    if keep is not None:
        if "logits_to_keep" in params:
            kw["logits_to_keep"] = int(keep)
        elif "num_logits_to_keep" in params:
            kw["num_logits_to_keep"] = int(keep)
    return kw


def per_prompt_nll(model, tokenizer, prompt_set: PromptSet,
                   continuations: list[list[int]], *, device: str | None = None,
                   record: dict | None = None, generated_by: Any = None,
                   batch_size: int = 8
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
    from ..generation import pad_id_for

    device = device or _model_device(model)
    # Scoring the fill scores a token the model did not write, so the excess can be dominated by padding
    # (issue #45, issue #301). The boundary is read on the model that wrote the continuation: a row stops on the
    # ids its own generation config named, and the fill begins at the pad the tokenizer put. A chat model whose
    # end-of-turn token is a different special token from the document EOS would otherwise score the pad as part
    # of the answer. When the generating model and the scored model are one, the record says so rather than
    # naming two sides for one (issue #301, issue #190, issue #14).
    boundary_model = generated_by if generated_by is not None else model
    stop, provenance = scored_stop(boundary_model, tokenizer)
    if generated_by is not None and generated_by is not model:
        provenance["read_on"] = "the model that generated the continuations, not the model being scored"
    else:
        provenance["read_on"] = "the model being scored, which also generated the continuations"
    if record is not None:
        record.update(provenance)

    items: list[tuple[torch.Tensor, int]] = []
    for prompt, continuation in zip(prompt_set.prompts, continuations):
        cont = _scored_continuation(continuation, stop, provenance["pad_id"])
        if not cont:
            continue
        full_ids = _encode_with_template(tokenizer, prompt, cont, "cpu")
        items.append((full_ids[0], len(cont)))
    if not items:
        return []

    pad_id = pad_id_for(tokenizer)
    if pad_id is None:
        pad_id = 0
    step = max(int(batch_size), 1)
    # Sort by sequence length so similar-length prompts share a batch and `logits_to_keep` stays tightly bounded,
    # then restore the caller's original prompt order (PR #1104 review round 2).
    indexed = sorted(enumerate(items), key=lambda pair: int(pair[1][0].shape[0]))
    ordered_values: list[tuple[float, int] | None] = [None] * len(items)

    def _score_chunk(chunk: list[tuple[int, tuple[torch.Tensor, int]]]) -> None:
        if len(chunk) == 1:
            orig_i, (seq, cont_len) = chunk[0]
            full_ids = seq.unsqueeze(0).to(device)
            seq_len = int(full_ids.shape[1])
            keep = min(seq_len, cont_len + 1)
            fwd_kw = _nll_forward_kwargs(model, keep if keep < seq_len else None)
            out = None
            try:
                out = model(full_ids, **fwd_kw)
            except TypeError:
                out = None
            logits = getattr(out, "logits", None) if out is not None else None
            if isinstance(logits, torch.Tensor):
                labels = full_ids.to(logits.device).clone()
                labels[:, : seq_len - cont_len] = -100
                kept_len = int(logits.shape[1])
                shift_logits = logits[:, :-1, :]
                shift_labels = labels[:, seq_len - kept_len + 1 :]
                loss = F.cross_entropy(
                    shift_logits.float().reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                )
                ordered_values[orig_i] = (float(loss.item()), cont_len)
            else:
                labels = full_ids.clone()
                labels[:, : seq_len - cont_len] = -100
                ordered_values[orig_i] = (float(model(full_ids, labels=labels).loss.item()), cont_len)
            return

        max_len = max(int(seq.shape[0]) for _, (seq, _) in chunk)
        input_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=chunk[0][1][0].dtype)
        attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        labels = torch.full((len(chunk), max_len), -100, dtype=torch.long)
        min_pred_pos = max_len
        for row_i, (_, (seq, cont_len)) in enumerate(chunk):
            L = int(seq.shape[0])
            prompt_len = L - cont_len
            input_ids[row_i, :L] = seq
            attention_mask[row_i, :L] = 1
            labels[row_i, prompt_len:L] = seq[prompt_len:L]
            min_pred_pos = min(min_pred_pos, max(prompt_len - 1, 0))
        keep = max_len - min_pred_pos
        fwd_kw = _nll_forward_kwargs(model, keep if keep < max_len else None)
        out = None
        oom = False
        try:
            out = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), **fwd_kw)
        except torch.cuda.OutOfMemoryError:
            oom = True
        except TypeError:
            out = None
        if oom:
            # Retry outside the except block so the traceback releases GPU tensors before empty_cache (PR #1104 r3).
            out = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(chunk) // 2
            _score_chunk(chunk[:mid])
            _score_chunk(chunk[mid:])
            return
        logits = getattr(out, "logits", None) if out is not None else None
        if isinstance(logits, torch.Tensor):
            labels_dev = labels.to(logits.device)
            kept_len = int(logits.shape[1])
            shift_logits = logits[:, :-1, :]
            shift_labels = labels_dev[:, max_len - kept_len + 1 :]
            per_tok = None
            try:
                per_tok = F.cross_entropy(
                    shift_logits.float().reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(len(chunk), -1)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom or per_tok is None:
                del logits, shift_logits, labels_dev, out
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = len(chunk) // 2
                _score_chunk(chunk[:mid])
                _score_chunk(chunk[mid:])
                return
            for row_i, (orig_i, (_, cont_len)) in enumerate(chunk):
                mask = shift_labels[row_i] != -100
                loss_val = float(per_tok[row_i][mask].mean().item()) if bool(mask.any()) else 0.0
                ordered_values[orig_i] = (loss_val, cont_len)
        else:
            # Fallback for test stubs whose forward expects `(full_ids, labels=labels)` and returns `.loss`.
            for orig_i, (seq, cont_len) in chunk:
                full_ids = seq.unsqueeze(0).to(device)
                row_labels = full_ids.clone()
                row_labels[:, : full_ids.shape[1] - cont_len] = -100
                ordered_values[orig_i] = (float(model(full_ids, labels=row_labels).loss.item()), cont_len)

    with torch.no_grad():
        for start in range(0, len(indexed), step):
            _score_chunk(indexed[start : start + step])
    return [v for v in ordered_values if v is not None]


def per_item_nll(model, tokenizer, prompt_set: PromptSet,
                 continuations: list[list[int]], *, device: str | None = None,
                 record: dict | None = None, generated_by: Any = None,
                 batch_size: int = 8) -> list[float]:
    """The same scoring as `teacher_forced_nll`, kept per prompt instead of averaged.

    The mean is what the capability gate compares to its budget, but a difference between two
    readings has to be decided on the paired per-item values: an interval resampled from the mean
    is not an interval over the items the two readings scored (issue #12, #45).
    """
    return [loss for loss, _ in per_prompt_nll(model, tokenizer, prompt_set, continuations,
                                               device=device, record=record, generated_by=generated_by,
                                               batch_size=batch_size)]


def teacher_forced_nll(model, tokenizer, prompt_set: PromptSet,
                       continuations: list[list[int]], *, device: str | None = None,
                       record: dict | None = None, generated_by: Any = None,
                       batch_size: int = 8) -> float | None:
    """Mean per-token NLL of `model` on continuations produced by another model.

    Token-weighted: a prompt that generated more text counts for more. This is the aggregate the
    recorded capability arms were read on, so it is kept next to the per-item mean rather than
    quietly becoming it (issue #12, #46).

    None when no token was scored (every continuation was empty): a loss of 0.0 there would read as the best value
    the model could reach, not as a reading that was not made (issue #731).
    """
    values = per_prompt_nll(model, tokenizer, prompt_set, continuations, device=device,
                            record=record, generated_by=generated_by, batch_size=batch_size)
    return token_weighted_nll(values)


def token_weighted_nll(values: list[tuple[float, int]]) -> float | None:
    """The token-weighted mean of per-prompt losses, or None when no token was scored (issue #731)."""
    tokens = sum(k for _, k in values)
    if tokens <= 0:
        return None
    return sum(loss * k for loss, k in values) / tokens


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
    record: dict | None = None,
) -> float | None:
    """Mean per-token NLL of the edited model on the base model's greedy continuations.

    This is the metric capability degradation actually correlates with
    (docs/evaluation.md 3.1).

    The continuations are generated, so the size that generated them is a different reading from the size the
    forward passes scored them on. A size measured on a forward-only trial can fit while the same size holds no
    KV cache for a generation, so the run names the two apart (issue #124, PR #130 review round 1).
    """
    generations = base_greedy_continuations(model_base, tokenizer, prompt_set,
                                            max_new_tokens=max_new_tokens,
                                            batch_size=generation_batch_size or batch_size, device=device)
    return teacher_forced_nll(model_edited, tokenizer, prompt_set, generations,
                               device=device, record=record, generated_by=model_base,
                               batch_size=batch_size)


def _encode_with_template(tokenizer, prompt: str, continuation_ids: list[int], device: str) -> torch.Tensor:
    """Encode prompt (with chat template if present) and append continuation ids."""
    # The same rendering and the same tokenization the continuation was generated after (issue #269).
    prompt_ids = tokenize_rendered(tokenizer, build_texts(tokenizer, [prompt])[0], return_tensors="pt").input_ids
    cont = torch.tensor([continuation_ids], dtype=prompt_ids.dtype)
    return torch.cat([prompt_ids, cont], dim=1).to(device)


def _prepare_teacher_forced_items(
    model_for_stop,
    tokenizer,
    prompt_set: PromptSet,
    continuations: list[list[int]],
    record: dict | None = None,
) -> list[tuple[torch.Tensor, int]]:
    """Build `(full_ids_cpu, cont_len)` items with stop-span truncation matching `per_prompt_nll`."""
    stop, provenance = scored_stop(model_for_stop, tokenizer)
    if record is not None:
        record.update(provenance)
    items: list[tuple[torch.Tensor, int]] = []
    for prompt, continuation in zip(prompt_set.prompts, continuations):
        cont = _scored_continuation(continuation, stop, provenance["pad_id"])
        if not cont:
            continue
        full_ids = _encode_with_template(tokenizer, prompt, cont, "cpu")
        items.append((full_ids[0], len(cont)))
    return items


@torch.no_grad()
def _continuation_log_probs(
    model,
    tokenizer,
    items: list[tuple[torch.Tensor, int]],
    *,
    device: str | torch.device | None = None,
    batch_size: int = 8,
) -> list[torch.Tensor] | None:
    """Compute per-item `(cont_len, vocab)` float32 CPU log-softmax distributions over continuation positions.

    Returns None when the model stub does not expose `.logits` (e.g., loss-only test stubs).
    """
    from ..generation import pad_id_for

    if not items:
        return []
    dev = device or _model_device(model)
    pad_id = pad_id_for(tokenizer)
    if pad_id is None:
        pad_id = 0
    step = max(int(batch_size), 1)
    indexed = sorted(enumerate(items), key=lambda pair: int(pair[1][0].shape[0]))
    ordered: list[torch.Tensor | None] = [None] * len(items)
    no_logits = False

    def _run_chunk(chunk: list[tuple[int, tuple[torch.Tensor, int]]]) -> None:
        nonlocal no_logits
        if no_logits:
            return
        if len(chunk) == 1:
            orig_i, (seq, cont_len) = chunk[0]
            full_ids = seq.unsqueeze(0).to(dev)
            seq_len = int(full_ids.shape[1])
            keep = min(seq_len, cont_len + 1)
            fwd_kw = _nll_forward_kwargs(model, keep if keep < seq_len else None)
            try:
                out = model(full_ids, **fwd_kw)
            except TypeError:
                out = model(full_ids)
            logits = getattr(out, "logits", None)
            if not isinstance(logits, torch.Tensor):
                no_logits = True
                return
            kept_len = int(logits.shape[1])
            offset = seq_len - kept_len
            prompt_len = seq_len - cont_len
            pred_start = max(prompt_len - 1, 0) - offset
            pred_end = (seq_len - 1) - offset
            if pred_start < 0 or pred_end <= pred_start:
                ordered[orig_i] = torch.empty((0, int(logits.shape[-1])), dtype=torch.float32)
            else:
                span = logits[0, pred_start:pred_end, :]
                ordered[orig_i] = F.log_softmax(span.float(), dim=-1).cpu()
            return

        max_len = max(int(seq.shape[0]) for _, (seq, _) in chunk)
        input_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=chunk[0][1][0].dtype)
        attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        min_pred_pos = max_len
        for row_i, (_, (seq, cont_len)) in enumerate(chunk):
            L = int(seq.shape[0])
            prompt_len = L - cont_len
            input_ids[row_i, :L] = seq
            attention_mask[row_i, :L] = 1
            min_pred_pos = min(min_pred_pos, max(prompt_len - 1, 0))
        keep = max_len - min_pred_pos
        fwd_kw = _nll_forward_kwargs(model, keep if keep < max_len else None)
        out = None
        oom = False
        try:
            out = model(input_ids=input_ids.to(dev), attention_mask=attention_mask.to(dev), **fwd_kw)
        except torch.cuda.OutOfMemoryError:
            oom = True
        except TypeError:
            try:
                out = model(input_ids=input_ids.to(dev), attention_mask=attention_mask.to(dev))
            except TypeError:
                out = None
        if oom:
            out = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(chunk) // 2
            _run_chunk(chunk[:mid])
            _run_chunk(chunk[mid:])
            return
        logits = getattr(out, "logits", None) if out is not None else None
        if not isinstance(logits, torch.Tensor):
            no_logits = True
            return
        kept_len = int(logits.shape[1])
        offset = max_len - kept_len
        try:
            for row_i, (orig_i, (seq, cont_len)) in enumerate(chunk):
                L = int(seq.shape[0])
                prompt_len = L - cont_len
                pred_start = max(prompt_len - 1, 0) - offset
                pred_end = (L - 1) - offset
                if pred_start < 0 or pred_end <= pred_start:
                    ordered[orig_i] = torch.empty((0, int(logits.shape[-1])), dtype=torch.float32)
                else:
                    span = logits[row_i, pred_start:pred_end, :]
                    ordered[orig_i] = F.log_softmax(span.float(), dim=-1).cpu()
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            del logits, out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mid = len(chunk) // 2
            _run_chunk(chunk[:mid])
            _run_chunk(chunk[mid:])
            return

    for start in range(0, len(indexed), step):
        _run_chunk(indexed[start : start + step])
        if no_logits:
            return None
    if any(x is None for x in ordered):
        return None
    return [x for x in ordered if x is not None]


@torch.no_grad()
def base_teacher_forced_logprobs(
    model_base,
    tokenizer,
    prompt_set: PromptSet,
    continuations: list[list[int]],
    *,
    batch_size: int = 8,
    device: str | torch.device | None = None,
    record: dict | None = None,
) -> tuple[list[tuple[torch.Tensor, int]], list[torch.Tensor] | None]:
    """Precompute continuation items and base-model log-softmax spans on CPU for reuse across search trials
    (issue #1402)."""
    items = _prepare_teacher_forced_items(model_base, tokenizer, prompt_set, continuations, record=record)
    log_probs = _continuation_log_probs(model_base, tokenizer, items, device=device, batch_size=batch_size)
    return items, log_probs


@torch.no_grad()
def teacher_forced_kl(
    model_base,
    model_edited,
    tokenizer,
    prompt_set: PromptSet,
    *,
    continuations: list[list[int]] | None = None,
    base_items: list[tuple[torch.Tensor, int]] | None = None,
    base_logprobs: list[torch.Tensor] | None = None,
    max_new_tokens: int = 32,
    batch_size: int = 8,
    generation_batch_size: int | None = None,
    device: str | torch.device | None = None,
    record: dict | None = None,
) -> float | None:
    """Mean per-token KL(base || edited) over full-sequence teacher-forced base continuations (issue #1402).

    First-token KL has near-zero correlation with downstream capability loss (Spearman rho = -0.03 across 56
    edited models in arXiv:2611.17846), whereas full-sequence teacher-forced divergence tracks collapse strongly
    (rho = -0.48), especially on post-norm models under gamma correction. Computed in float64 per token and
    averaged over all scored continuation tokens (nats/token; 0.0 when base and edited are identical).
    """
    if base_items is None or base_logprobs is None:
        if continuations is None:
            continuations = base_greedy_continuations(
                model_base,
                tokenizer,
                prompt_set,
                max_new_tokens=max_new_tokens,
                batch_size=generation_batch_size or batch_size,
                device=device,
            )
        base_items, base_logprobs = base_teacher_forced_logprobs(
            model_base,
            tokenizer,
            prompt_set,
            continuations,
            batch_size=batch_size,
            device=device,
            record=record,
        )
    if not base_items or base_logprobs is None:
        return None
    edited_logprobs = _continuation_log_probs(
        model_edited,
        tokenizer,
        base_items,
        device=device,
        batch_size=batch_size,
    )
    if edited_logprobs is None or len(edited_logprobs) != len(base_logprobs):
        return None
    total_kl = 0.0
    total_tokens = 0
    for lp_base, lp_edited in zip(base_logprobs, edited_logprobs):
        if lp_base.numel() == 0 or lp_base.shape != lp_edited.shape:
            continue
        b64 = lp_base.double()
        e64 = lp_edited.double()
        # Guard against 0 * (-inf) = NaN when masked logits put -inf on zero-probability tokens (PR #1424 m11).
        p = b64.exp()
        term = torch.where(p > 0.0, p * (b64 - e64), torch.zeros_like(b64))
        # Clamp tiny negative float drift at 0 so identical models report 0.0.
        tok_kl = term.sum(dim=-1).clamp_min(0.0)
        total_kl += float(tok_kl.sum().item())
        total_tokens += int(tok_kl.numel())
    if total_tokens <= 0:
        return None
    return total_kl / total_tokens
