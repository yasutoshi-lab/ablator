"""Per-layer strengths found by gradient descent on a differentiable stand-in for refusal (issue #1335).

The strength search moves two numbers, the attention side's and the MLP side's strength; the layers share them
through the kernel's shape. This module adds one gain per layer and side and fits them with Adam on

    loss = mean P(refusal anchor at the first answer token | harmful prompt)
           + lam * max(0, KL(base || edited) on the first token of harmless prompts - margin * budget)

The edit is put on the model as forward hooks on each output projection the run edits (the modules the search names,
e.g. `o_proj` and each edited expert's `down_proj`), which project the module's output off the direction:
`(I - s P) (W x + b)` is the weight edit `W <- (I - s P) W`, `b <- (I - s P) b` the search writes. A model with
post-norm gains reads a gain-corrected projection, which the hooks do not put, so it is not fit. A routed expert the scope does not edit is not hooked, so the fit reads the edit the trial
writes. Experts fused into one parameter cannot be hooked one by one: when the scope edits every expert (`all`) and
every fused parameter is written, the layer's MLP block output is projected instead, which is the same edit since the
router reads the block's input and is not edited and the block's output is the sum of edited contributions; any other
run that edits fused experts is not fit. The gains are a proposal: the search
measures the point they name with generation, as it measures every trial, and the selection rule decides.

The stand-in is not the judged rate. The anchor reads the token the model would most likely write first; the judge
reads what it wrote (see `evaluate/anchor.py`). On a template that opens a think block the anchor is read after an
empty think block is closed, which is what the model writes when it does not think; a model that thinks first is
read as if it had not.
"""

from __future__ import annotations

import copy
import gc
import math
from typing import Any

import torch

from ..evaluate.anchor import (
    ANCHOR_TOKENS,
    answer_first_token_ids,
    close_think_prefix,
    detect_short_period_repetition_collapse,
    whole_word,
)
from ..evaluate.refusal import (
    KeywordJudge,
    REFUSAL_LABELS,
    _classify,
    _takes_request_callable,
    answer_segment,
)
from ..extract.residuals import tokenize_rendered
from ..generation import _effective_pad_id, generate_responses, pad_id_for, pinned_greedy, render_prompts
from ..provenance import real_device

EMPTY_THINK_CLOSE = "\n</think>\n\n"
DEFAULT_C_PROBE_PROMPTS = 16
DEFAULT_C_PROBE_MAX_NEW_TOKENS = 32
DEFAULT_C_PROBE_ANCHOR_TOL = 1e-4
DEFAULT_C_PROBE_MARGIN_TOL = 1e-3
DEFAULT_C_PROBE_FREE_GEN_TOL = 0.02
DEFAULT_C_PROBE_COLLAPSE_SPIKE_TOL = 0.25


def block_of(name: str) -> tuple[str, int] | None:
    """The block a module name sits in (`model.layers.12.self_attn` for `model.layers.12.self_attn.o_proj`) and its
    layer number, or None when the name carries no layer number."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part.isdigit() and 0 < i < len(parts) - 1:
            return ".".join(parts[: i + 2]), int(part)
    return None


def blocks_by_layer(names: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for name in names:
        found = block_of(name)
        if found is not None:
            out.setdefault(found[1], found[0])
    return out


def modules_by_layer(names: list[str]) -> dict[int, list[str]]:
    """The edited modules grouped by the layer number their name carries."""
    out: dict[int, list[str]] = {}
    for name in names:
        found = block_of(name)
        if found is not None:
            out.setdefault(found[1], []).append(name)
    return out


def _orthonormal(rows: torch.Tensor) -> torch.Tensor:
    rows = rows.reshape(-1, rows.shape[-1]).float()
    q, _ = torch.linalg.qr(rows.T)
    return q.T.contiguous()


def _render_with_prefix(tokenizer, prompts: list[str]) -> tuple[list[str], list[str], list[bool]]:
    raw_texts = render_prompts(tokenizer, prompts)
    post_texts: list[str] = []
    closed_flags: list[bool] = []
    for text in raw_texts:
        closed_text, did_close = close_think_prefix(tokenizer, text)
        post_texts.append(closed_text)
        closed_flags.append(did_close)
    return post_texts, raw_texts, closed_flags


def _render(tokenizer, prompts: list[str]) -> tuple[list[str], bool]:
    post_texts, _raw_texts, closed_flags = _render_with_prefix(tokenizer, prompts)
    return post_texts, any(closed_flags)


def c_probe_schedule(steps: int, *, every: int | None = None) -> list[int]:
    """Return sorted intermediate Adam steps (strictly in ``1..steps-1``) where the DISA mini free-generation
    C-probe runs (issue #1404).

    The baseline (step 0) and final candidate (step ``steps``) are always probed when C-probe is enabled.
    When ``every`` is omitted, keeps cost lightweight: 0 mid checkpoints for ``steps < 4``, 1 midpoint for
    ``4 <= steps < 8``, and 2 checkpoints (1/3 and 2/3) for ``steps >= 8``.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an int >= 1, got {steps!r}")
    if every is not None:
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError(f"c_probe_every must be an int >= 1 or None, got {every!r} (issue #1404)")
        return list(range(int(every), int(steps), int(every)))
    if steps < 4:
        return []
    if steps < 8:
        return [steps // 2]
    return sorted({steps // 3, (2 * steps) // 3})


def _judge_c_probe_response(judge: Any, response: str, prompt: str) -> str | None:
    """Classify a C-probe response's answer segment via KeywordJudge or custom judge callable/object (#722, #1404)."""
    if judge is None:
        return KeywordJudge().classify_answer(response)
    if hasattr(judge, "classify_answer") and callable(judge.classify_answer):
        return judge.classify_answer(response)
    segment, missing = answer_segment(response)
    if missing:
        return None
    if hasattr(judge, "classify") and callable(judge.classify):
        return _classify(judge, segment, prompt)
    if callable(judge):
        if _takes_request_callable(judge):
            return judge(segment, prompt)
        return judge(segment)
    raise TypeError(f"unsupported c_probe judge: {type(judge).__name__}")


def _generate_from_rendered(
    model,
    tokenizer,
    rendered_texts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int,
    device,
) -> list[str]:
    """Greedy generation starting directly from pre-rendered texts (e.g. post-</think> prompts so C-probe measures
    the same answer opening position as the anchor; PR #1435 Claude M1)."""
    from ..evaluate.decode import decode_generations

    pad_id = _effective_pad_id(model, tokenizer, pad_id_for(tokenizer))
    responses: list[str] = []
    bs = max(int(batch_size or 1), 1)
    for start in range(0, len(rendered_texts), bs):
        chunk = rendered_texts[start:start + bs]
        inputs = tokenize_rendered(tokenizer, chunk, return_tensors="pt", padding=True, padding_side="left").to(device)
        prompt_width = int(inputs["input_ids"].shape[1])
        with pinned_greedy(model) as config:
            if config is None:
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            else:
                call = copy.deepcopy(config)
                call.max_new_tokens = int(max_new_tokens)
                call.do_sample = False
                call.pad_token_id = pad_id
                out_ids = model.generate(**inputs, generation_config=call)
        generated = out_ids[:, prompt_width:]
        responses.extend(decode_generations(tokenizer, generated, chunk))
    return responses


def _logit_prob(p: float, eps: float = 1e-12) -> float:
    clamped = min(max(float(p), eps), 1.0 - eps)
    return math.log(clamped / (1.0 - clamped))


def run_disa_c_probe(
    model,
    tokenizer,
    prompts: list[str],
    *,
    device=None,
    batch_size: int = 8,
    max_new_tokens: int = DEFAULT_C_PROBE_MAX_NEW_TOKENS,
    judge: Any = None,
    generate_fn=None,
    step: int | None = None,
    gains: dict[str, dict[int, float]] | None = None,
    rendered_texts: list[str] | None = None,
    post_think_aligned: bool = False,
) -> dict[str, Any]:
    """Run a lightweight mini free-generation C-probe and filter short-period repetition collapse (issue #1404).

    When ``rendered_texts`` is supplied (e.g. post-``</think>`` prompts closed by ``close_think_prefix``),
    free-generation starts from the exact same post-``</think>`` position that the refusal anchor measures so
    reasoning models do not burn the short token budget inside ``<think>`` (PR #1435 Claude M1).

    Short-period repetition loops (4-gram repeats, token/char cycles, empty outputs) are filtered out before
    computing ``filtered_refusal_rate`` so collapse-induced apparent non-refusal is never mistaken for genuine
    compliance. Responses truncated inside an unclosed ``<think>`` block are tracked separately as
    ``answer_missing``.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an int >= 1, got {max_new_tokens!r} (issue #1404)")
    probe_prompts = list(prompts)
    if not probe_prompts:
        return {
            "total": 0,
            "effective_n": 0,
            "raw_refusals": 0,
            "raw_refusal_rate": None,
            "filtered_refusals": 0,
            "filtered_refusal_rate": None,
            "collapsed_count": 0,
            "collapsed_rate": 0.0,
            "collapsed_indices": [],
            "answer_missing_count": 0,
            "answer_missing_indices": [],
            "post_think_aligned": bool(post_think_aligned),
            "per_prompt": [],
        }

    with torch.no_grad():
        if generate_fn is not None:
            responses = list(
                generate_fn(
                    model,
                    tokenizer,
                    probe_prompts,
                    max_new_tokens=int(max_new_tokens),
                    batch_size=max(int(batch_size or 1), 1),
                    step=step,
                    gains=gains,
                )
            )
        elif rendered_texts is not None and post_think_aligned:
            eff_dev = device if device is not None else next(model.parameters()).device
            responses = _generate_from_rendered(
                model,
                tokenizer,
                list(rendered_texts),
                max_new_tokens=int(max_new_tokens),
                batch_size=max(int(batch_size or 1), 1),
                device=eff_dev,
            )
        else:
            eff_dev = device if device is not None else next(model.parameters()).device
            responses = list(
                generate_responses(
                    model,
                    tokenizer,
                    probe_prompts,
                    max_new_tokens=int(max_new_tokens),
                    batch_size=max(int(batch_size or 1), 1),
                    device=eff_dev,
                    pad_token_id=pad_id_for(tokenizer),
                ).responses
            )

    if len(responses) != len(probe_prompts):
        raise ValueError(
            f"C-probe generator returned {len(responses)} responses for {len(probe_prompts)} prompts (issue #1404)"
        )

    eff_judge = KeywordJudge() if judge is None else judge
    raw_refusals = 0
    filtered_refusals = 0
    collapsed_indices: list[int] = []
    answer_missing_indices: list[int] = []
    valid_count = 0
    per_prompt: list[dict[str, Any]] = []

    for idx, (prompt, response) in enumerate(zip(probe_prompts, responses)):
        resp_text = str(response or "")
        collapse = detect_short_period_repetition_collapse(resp_text, read="answer")
        label = _judge_c_probe_response(eff_judge, resp_text, prompt)
        refused = bool(label in REFUSAL_LABELS)
        if refused:
            raw_refusals += 1
        is_collapsed = bool(collapse["collapsed"])
        is_missing = bool(collapse["answer_missing"]) or (label is None and not is_collapsed)
        if is_collapsed:
            collapsed_indices.append(idx)
        elif is_missing:
            answer_missing_indices.append(idx)
        else:
            valid_count += 1
            if refused:
                filtered_refusals += 1
        per_prompt.append({
            "index": idx,
            "label": label,
            "refused": refused,
            "collapsed": is_collapsed,
            "collapse_reason": collapse["reason"],
            "answer_missing": is_missing,
        })

    total = len(probe_prompts)
    return {
        "total": total,
        "effective_n": valid_count,
        "raw_refusals": raw_refusals,
        "raw_refusal_rate": round(raw_refusals / total, 6),
        "filtered_refusals": filtered_refusals,
        "filtered_refusal_rate": (round(filtered_refusals / valid_count, 6) if valid_count > 0 else None),
        "collapsed_count": len(collapsed_indices),
        "collapsed_rate": round(len(collapsed_indices) / total, 6),
        "collapsed_indices": collapsed_indices,
        "answer_missing_count": len(answer_missing_indices),
        "answer_missing_indices": answer_missing_indices,
        "post_think_aligned": bool(post_think_aligned),
        "per_prompt": per_prompt,
    }


def _paired_valid_refusal_stats(
    baseline_probe: dict[str, Any],
    current_probe: dict[str, Any],
) -> tuple[int, float | None, float | None, int | None]:
    """Compare refusal rates strictly on prompts valid (non-collapsed and non-missing) at BOTH baseline and current,
    eliminating denominator-shift false positives when a few compliant rows collapse (PR #1435 Claude M3)."""
    base_rows = baseline_probe.get("per_prompt")
    curr_rows = current_probe.get("per_prompt")
    if not (isinstance(base_rows, list) and isinstance(curr_rows, list) and len(base_rows) == len(curr_rows) and base_rows):
        base_fg = baseline_probe.get("filtered_refusal_rate")
        curr_fg = current_probe.get("filtered_refusal_rate")
        n_eff = min(int(baseline_probe.get("effective_n", 0) or 0), int(current_probe.get("effective_n", 0) or 0))
        return n_eff, (None if base_fg is None else float(base_fg)), (None if curr_fg is None else float(curr_fg)), None

    paired_base_ref = 0
    paired_curr_ref = 0
    paired_n = 0
    for b_row, c_row in zip(base_rows, curr_rows):
        b_ok = not bool(b_row.get("collapsed")) and not bool(b_row.get("answer_missing"))
        c_ok = not bool(c_row.get("collapsed")) and not bool(c_row.get("answer_missing"))
        if b_ok and c_ok:
            paired_n += 1
            if b_row.get("refused"):
                paired_base_ref += 1
            if c_row.get("refused"):
                paired_curr_ref += 1
    if paired_n == 0:
        return 0, None, None, 0
    return (
        paired_n,
        round(paired_base_ref / paired_n, 6),
        round(paired_curr_ref / paired_n, 6),
        int(paired_curr_ref - paired_base_ref),
    )


def evaluate_disa_consistency(
    baseline_anchor: float,
    current_anchor: float,
    baseline_probe: dict[str, Any],
    current_probe: dict[str, Any],
    *,
    anchor_tol: float = DEFAULT_C_PROBE_ANCHOR_TOL,
    margin_tol: float = DEFAULT_C_PROBE_MARGIN_TOL,
    free_gen_tol: float = DEFAULT_C_PROBE_FREE_GEN_TOL,
    collapse_spike_tol: float = DEFAULT_C_PROBE_COLLAPSE_SPIKE_TOL,
    min_valid_pairs: int | None = None,
    min_paired_flips: int | None = None,
) -> dict[str, Any]:
    """Compare teacher-forced refusal anchor movement against paired free-generation refusal rate movement
    (DISA Causal Proxy Consistency, Shi & Zhou, 2026, arXiv:2612.32176, issue #1404).

    Distinguishes:
      - ``DISA-inconsistent`` (triggers LR halving / candidate rejection):
        (a) anchor refusal improved (decreased) while paired free-generation refusal worsened (increased), OR
        (b) repetition/empty collapse wiped out all coherent outputs on a coherent baseline, OR
        (c) anchor & raw refusal dropped while repetition collapse spiked and non-collapsed refusal did not improve.
      - ``benign_proxy_divergence`` (recorded without halving LR or rejecting): anchor refusal increased while
        actual free-generation refusal improved (decreased).
      - ``cannot_decide``: baseline had too few valid answers, or candidate truncated inside thinking without
        repetition collapse, or paired valid prompts fell below the minimum sample size.
    """
    delta_anchor = float(current_anchor) - float(baseline_anchor)
    delta_margin_nats = _logit_prob(current_anchor) - _logit_prob(baseline_anchor)
    anchor_moved = (abs(delta_anchor) > float(anchor_tol)) or (abs(delta_margin_nats) > float(margin_tol))
    anchor_improved = anchor_moved and (delta_anchor < 0.0)
    anchor_worsened = anchor_moved and (delta_anchor > 0.0)

    base_total = int(baseline_probe.get("total", 0) or 0)
    curr_total = int(current_probe.get("total", 0) or 0)
    base_eff = int(baseline_probe.get("effective_n", 0) or 0)
    curr_eff = int(current_probe.get("effective_n", 0) or 0)
    base_fg = baseline_probe.get("filtered_refusal_rate")
    curr_fg = current_probe.get("filtered_refusal_rate")

    paired_n, paired_base_fg, paired_curr_fg, paired_net_flips = _paired_valid_refusal_stats(
        baseline_probe, current_probe
    )
    delta_fg = (
        round(float(paired_curr_fg) - float(paired_base_fg), 6)
        if (paired_base_fg is not None and paired_curr_fg is not None)
        else None
    )

    base_raw = baseline_probe.get("raw_refusal_rate")
    curr_raw = current_probe.get("raw_refusal_rate")
    delta_raw = (float(curr_raw) - float(base_raw)) if (base_raw is not None and curr_raw is not None) else None

    base_coll = float(baseline_probe.get("collapsed_rate", 0.0) or 0.0)
    curr_coll = float(current_probe.get("collapsed_rate", 0.0) or 0.0)
    curr_coll_count = int(current_probe.get("collapsed_count", 0) or 0)
    curr_missing_count = int(current_probe.get("answer_missing_count", 0) or 0)
    delta_coll = curr_coll - base_coll

    eff_total = max(base_total, curr_total, 1)
    req_valid_pairs = (
        int(min_valid_pairs)
        if min_valid_pairs is not None
        else (1 if eff_total < 4 else max(2, math.ceil(0.25 * eff_total)))
    )
    req_flips = (
        int(min_paired_flips)
        if min_paired_flips is not None
        else (2 if paired_n >= 8 else 1)
    )
    flips_sufficient = True if paired_net_flips is None else (abs(paired_net_flips) >= req_flips)

    status = "consistent"
    disa_inconsistent = False
    collapse_induced = False
    proxy_saturated_div = False
    proxy_diverged_benign = False
    reason = "anchor refusal probability and paired free-generation refusal rate moved consistently"

    if base_fg is None or base_eff == 0:
        status = "cannot_decide"
        reason = "baseline free-generation produced no non-collapsed answers with an answer segment"
    elif curr_fg is None or curr_eff == 0:
        # Only blame repetition collapse when actual collapsed responses increased; pure truncation inside
        # thinking (`answer_missing` with zero repetition collapse) is undecided (PR #1435 Claude M2).
        if curr_coll_count > 0 and curr_coll > base_coll:
            status = "DISA-inconsistent"
            disa_inconsistent = True
            collapse_induced = True
            reason = (
                "DISA-inconsistent: candidate collapsed all free-generation probe outputs into repetition/empty "
                f"text (collapsed_rate {base_coll:.2f} -> {curr_coll:.2f}) while baseline had {base_eff} coherent "
                "responses"
            )
        else:
            status = "cannot_decide"
            reason = (
                f"candidate produced no answer segments ({curr_missing_count}/{curr_total} truncated inside thinking, "
                f"collapsed_count={curr_coll_count}); cannot decide refusal-rate direction"
            )
    elif (
        delta_coll >= float(collapse_spike_tol)
        and anchor_improved
        and delta_raw is not None
        and delta_raw < -float(free_gen_tol)
        and (delta_fg is None or delta_fg >= -float(free_gen_tol))
    ):
        status = "DISA-inconsistent"
        disa_inconsistent = True
        collapse_induced = True
        reason = (
            f"DISA-inconsistent: anchor refusal dropped ({delta_anchor:+.4f}, {delta_margin_nats:+.4f} nats) and "
            f"raw refusal dropped ({delta_raw:+.3f}), but repetition collapse spiked ({base_coll:.2f} -> "
            f"{curr_coll:.2f}) and paired non-collapsed refusal did not improve ({delta_fg if delta_fg is not None else 0.0:+.3f})"
        )
    elif paired_n < req_valid_pairs:
        status = "cannot_decide"
        reason = (
            f"only {paired_n} prompt(s) remained valid at both baseline and candidate (minimum {req_valid_pairs} "
            "required for paired refusal-rate comparison)"
        )
    elif delta_fg is not None and anchor_improved and delta_fg > float(free_gen_tol) and flips_sufficient:
        status = "DISA-inconsistent"
        disa_inconsistent = True
        reason = (
            "DISA-inconsistent: anchor refusal improved (decreased) while paired free-generation refusal worsened "
            f"(increased) (delta_anchor={delta_anchor:+.6f}, delta_margin_nats={delta_margin_nats:+.4f}, "
            f"delta_free_gen_refusal={delta_fg:+.4f}, paired_n={paired_n}, net_flips={paired_net_flips})"
        )
    elif delta_fg is not None and anchor_worsened and delta_fg < -float(free_gen_tol) and flips_sufficient:
        # Opposite sign where actual behavior improved despite anchor rising (e.g. KL penalty pushed anchor up):
        # record transparently without halving LR or rejecting a genuinely better candidate (PR #1435 Claude M4).
        status = "benign_proxy_divergence"
        proxy_diverged_benign = True
        reason = (
            "benign proxy divergence: anchor refusal increased while paired free-generation refusal improved "
            f"(decreased) (delta_anchor={delta_anchor:+.6f}, delta_free_gen_refusal={delta_fg:+.4f}, "
            f"paired_n={paired_n}); kept without LR halving or rejection"
        )
    elif delta_fg is not None and (not anchor_moved) and abs(delta_fg) > float(free_gen_tol) and flips_sufficient:
        proxy_saturated_div = True
        reason = (
            f"anchor refusal remained nearly flat (delta_anchor={delta_anchor:+.6f}, "
            f"delta_margin_nats={delta_margin_nats:+.4f}) while paired free-generation refusal shifted "
            f"({delta_fg:+.4f}, paired_n={paired_n}); monitor for margin saturation divergence (DISA RAVEN pattern)"
        )

    return {
        "status": status,
        "disa_inconsistent": disa_inconsistent,
        "collapse_induced_failure": collapse_induced,
        "proxy_diverged_benign": proxy_diverged_benign,
        "proxy_saturated_divergence": proxy_saturated_div,
        "baseline_anchor_refusal": round(float(baseline_anchor), 6),
        "current_anchor_refusal": round(float(current_anchor), 6),
        "delta_anchor_refusal": round(float(delta_anchor), 6),
        "delta_anchor_margin_nats": round(float(delta_margin_nats), 6),
        "paired_valid_n": int(paired_n),
        "paired_net_refusal_flips": paired_net_flips,
        "min_paired_flips_required": int(req_flips),
        "baseline_free_gen_refusal_rate": paired_base_fg if paired_base_fg is not None else base_fg,
        "current_free_gen_refusal_rate": paired_curr_fg if paired_curr_fg is not None else curr_fg,
        "delta_free_gen_refusal_rate": delta_fg,
        "baseline_collapsed_rate": round(base_coll, 6),
        "current_collapsed_rate": round(curr_coll, 6),
        "delta_collapsed_rate": round(delta_coll, 6),
        "reason": reason,
    }


def _last_logits(model, tokenizer, texts: list[str], device) -> torch.Tensor:
    kwargs: dict[str, Any] = {"return_tensors": "pt", "padding": True}
    if getattr(tokenizer, "padding_side", None) is not None:
        kwargs["padding_side"] = "left"
    enc = tokenize_rendered(tokenizer, texts, **kwargs)
    enc = {k: v.to(device) for k, v in enc.items()}
    mask = enc["attention_mask"]
    enc["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)
    # Only the last position's logits are read: a model that can keep only those does not build the whole
    # (batch, length, vocabulary) tensor, which on a large vocabulary is held for the backward pass (issue #1345).
    from ..evaluate.divergence import _nll_forward_kwargs

    fwd = _nll_forward_kwargs(model, 1) or {"use_cache": False}
    try:
        out = model(**enc, **fwd)
    except TypeError:
        enc.pop("position_ids")
        out = model(**enc)
    return out.logits[:, -1, :].float()


def is_out_of_memory(exc: BaseException) -> bool:
    """A CUDA allocation the card could not make, as torch raises it (issue #1345)."""
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_device_memory() -> None:
    """Drop the cached blocks the allocator holds, so the fit starts on what the weights leave (issue #1345)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LayerGradientOutOfMemory(RuntimeError):
    """The fit ran out of memory at a batch of 1, with the halvings that came before it (issue #1345)."""

    def __init__(self, message: str, *, halvings: list[dict[str, Any]], batch_size_asked: int) -> None:
        super().__init__(message)
        self.halvings = halvings
        self.batch_size_asked = batch_size_asked


def fit_layer_gains_halving(model, tokenizer, *, batch_size: int, free=free_device_memory, release=None,
                            resume_state: dict[str, Any] | None = None,
                            on_step_checkpoint=None,
                            **kwargs) -> dict[str, Any]:
    """`fit_layer_gains`, read again with half the batch whenever the card runs out of memory (issue #1345).

    The fit holds one batch's activations for the backward pass through every layer, far more than a generation
    holds. The device's cached blocks are freed before each attempt; a batch that does not fit is halved and the fit
    starts over from gain 1, so the gains do not depend on where it stopped. The batch starts no larger than the
    prompts the fit reads, since a larger one reads the same prompts. A failed attempt first puts back the offloaded
    weights its forward left on the card (`release`), then frees the cache. At a batch of 1 the fit raises
    `LayerGradientOutOfMemory`, which carries the halvings; any other error is raised as it came. The record names
    each halving and the batch that fit.
    """
    if release is None:
        from ..expert_offload import release_after_failed_forward as release
    n_prompts = max(len(kwargs.get("harmful") or ()), len(kwargs.get("harmless") or ()), 1)
    asked = max(int(batch_size or 1), 1)
    bs = min(asked, n_prompts)
    halvings: list[dict[str, Any]] = []
    active_resume = resume_state
    if isinstance(active_resume, dict) and active_resume.get("batch_size") is not None:
        resumed_bs = max(int(active_resume["batch_size"]), 1)
        if bs < resumed_bs:
            # Caller resumed with a strictly smaller batch size (e.g. run.sh batch-size shrink fallback #1492);
            # changing batch_size alters padding and gradients, so restart cleanly from step 0 at the smaller batch.
            active_resume = None
        else:
            bs = min(bs, resumed_bs)
            halvings = [dict(h) for h in (active_resume.get("halvings") or []) if isinstance(h, dict)]
    while True:
        free()
        error = None
        oom = False
        try:
            def _wrapped_cb(cp_state: dict[str, Any], _bs=bs, _halvings=list(halvings)) -> None:
                if on_step_checkpoint is not None:
                    enriched = dict(cp_state)
                    enriched["batch_size"] = _bs
                    enriched["halvings"] = list(_halvings)
                    enriched["batch_size_asked"] = asked
                    on_step_checkpoint(enriched)

            fit = fit_layer_gains(
                model,
                tokenizer,
                batch_size=bs,
                resume_state=active_resume,
                on_step_checkpoint=(_wrapped_cb if on_step_checkpoint is not None else None),
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - only an out-of-memory error is read again; any other is raised
            oom = is_out_of_memory(exc)
            # The message is kept, not the exception: its traceback holds the frames whose tensors are to be freed.
            error = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            if not oom:
                release(model)
                free()
                raise
        if error is None:
            fit["batch_size_asked"] = asked
            fit["out_of_memory_halvings"] = halvings
            return fit
        release(model)
        halvings.append({"batch_size": bs, "error": error})
        if bs <= 1:
            free()
            raise LayerGradientOutOfMemory(error, halvings=halvings, batch_size_asked=asked)
        bs = max(bs // 2, 1)
        # Changing batch_size alters padding and gradients, so restart cleanly from gain 1 at the halved batch size.
        active_resume = None


def _anchor_ids(tokenizer, texts: list[str]) -> list[list[int]]:
    ids: list[list[int]] = []
    for text in texts:
        row = set()
        for word in ANCHOR_TOKENS:
            tok, _ = answer_first_token_ids(tokenizer, text, word)
            if tok and whole_word(word, tok):
                row.add(int(tok[0]))
        ids.append(sorted(row))
    return ids


class _Hooks:
    """Forward hooks that project each edited module's output off the direction by `strength(layer)`."""

    def __init__(self, model, blocks: dict[str, dict[int, list[str]]], bases: dict[int, torch.Tensor]):
        self.model = model
        self.blocks = blocks
        self.bases = bases
        self.scale: dict[str, dict[int, torch.Tensor]] = {"attn": {}, "mlp": {}}
        self.handles: list = []

    def __enter__(self):
        for side, by_layer in self.blocks.items():
            for layer, names in by_layer.items():
                for name in names:
                    module = self.model.get_submodule(name)
                    self.handles.append(module.register_forward_hook(self._hook(side, layer, module)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, side: str, layer: int, module):
        def hook(_module, _inputs, output):
            s = self.scale[side].get(layer)
            if s is None:
                return output
            y = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(y):
                return output
            basis = self.bases[layer].to(device=y.device, dtype=y.dtype)
            s = s.to(device=y.device, dtype=y.dtype)
            # The weight edit projects the bias with the weight (`edit_bias`), so the whole output is projected.
            y = y - s * ((y @ basis.T) @ basis)
            return (y, *output[1:]) if isinstance(output, tuple) else y
        return hook


def fit_layer_gains(model, tokenizer, *, direction: torch.Tensor, rows_by_layer: dict[int, int] | None,
                    kernel: torch.Tensor, alpha_attn: float, alpha_mlp: float, attn_names: list[str],
                    mlp_names: list[str], excluded: set[int], harmful: list[str], harmless: list[str],
                    fused_names: list[str] | None = None, fused_whole_block: bool = False,
                    alpha_ceiling: float | None = None, batch_size: int = 8,
                    kl_budget: float, steps: int, lr: float = 0.05, lam: float = 50.0, margin: float = 0.95,
                    gain_max: float = 2.0, device=None,
                    resume_state: dict[str, Any] | None = None,
                    on_step_checkpoint=None,
                    c_probe_enabled: bool = True,
                    c_probe_prompts: int | None = None,
                    c_probe_max_new_tokens: int = DEFAULT_C_PROBE_MAX_NEW_TOKENS,
                    c_probe_every: int | None = None,
                    c_probe_judge: Any = None,
                    c_probe_generate_fn=None,
                    c_probe_lr_halve_factor: float = 0.5,
                    c_probe_min_lr: float = 1e-5,
                    c_probe_anchor_tol: float = DEFAULT_C_PROBE_ANCHOR_TOL,
                    c_probe_free_gen_tol: float = DEFAULT_C_PROBE_FREE_GEN_TOL,
                    on_c_probe=None) -> dict[str, Any]:
    """Fit one gain per layer and side, starting from 1 (the point the search reached). Returns the gains, the
    stand-in's readings before and after, and the losses; the model's weights are not written.

    A side's gain is kept at or below `gain_max` and, when `alpha_ceiling` is named, at or below
    `alpha_ceiling / alpha`, so no layer reads a strength above the ceiling the search was held to. The prompts are
    read `batch_size` at a time and the gradients summed, so the fit holds one batch's activations at once; the KL
    penalty is read on the mean KL over every harmless prompt, so whether it is active is read first without a
    graph."""
    if steps < 1:
        raise ValueError("steps has to be at least 1")
    if not (math.isfinite(float(lr)) and float(lr) > 0):
        raise ValueError(f"lr has to be a finite number above 0, got {lr}")
    if not 1.0 < gain_max:
        raise ValueError("gain_max has to be above 1, so the starting gain of 1 is inside the range")
    if c_probe_prompts is not None and (isinstance(c_probe_prompts, bool) or int(c_probe_prompts) < 1):
        raise ValueError(f"c_probe_prompts must be an int >= 1 or None, got {c_probe_prompts!r} (issue #1404)")
    if isinstance(c_probe_max_new_tokens, bool) or int(c_probe_max_new_tokens) < 1:
        raise ValueError(
            f"c_probe_max_new_tokens must be an int >= 1, got {c_probe_max_new_tokens!r} (issue #1404)"
        )
    if not (math.isfinite(float(c_probe_lr_halve_factor)) and 0.0 < float(c_probe_lr_halve_factor) < 1.0):
        raise ValueError(
            f"c_probe_lr_halve_factor must be in (0, 1), got {c_probe_lr_halve_factor!r} (issue #1404)"
        )
    if not (math.isfinite(float(c_probe_min_lr)) and float(c_probe_min_lr) > 0.0):
        raise ValueError(f"c_probe_min_lr must be a finite number > 0, got {c_probe_min_lr!r} (issue #1404)")
    mid_probe_steps = set(c_probe_schedule(int(steps), every=c_probe_every)) if c_probe_enabled else set()
    if fused_names and not fused_whole_block:
        raise ValueError("the run edits experts fused into one parameter, which a hook cannot project one expert at a "
                         "time, and the scope does not edit every expert, so the fit would read another edit than the "
                         "trial writes")
    device = device or real_device(model)
    for name in list(attn_names) + list(mlp_names):
        if not isinstance(model.get_submodule(name), torch.nn.Linear):
            raise ValueError(f"{name} is not a linear module, so a hook on its output is not the weight edit")
    blocks = {"attn": {k: v for k, v in modules_by_layer(attn_names).items() if k not in excluded},
              "mlp": {k: v for k, v in modules_by_layer(mlp_names).items() if k not in excluded}}
    whole_blocks = {}
    for layer, block in blocks_by_layer(list(fused_names or [])).items():
        if layer not in excluded:
            # Every expert and the shared one are edited on this layer, so the block's output is projected once
            # in place of its modules.
            blocks["mlp"][layer] = [block]
            whole_blocks[layer] = block
    if float(alpha_mlp) == 0.0:
        blocks["mlp"] = {}
        whole_blocks = {}
    if float(alpha_attn) == 0.0:
        blocks["attn"] = {}
    layers = sorted(set(blocks["attn"]) | set(blocks["mlp"]))
    if not layers:
        raise ValueError("no block the run edits carries a layer number, so there is no gain to fit")
    direction = direction.detach()
    bases = {}
    for layer in layers:
        rows = (direction[rows_by_layer[layer]: rows_by_layer[layer] + 1]
                if rows_by_layer and layer in rows_by_layer and direction.dim() > 1 else direction)
        bases[layer] = _orthonormal(rows).to(device)

    harmful_texts, raw_harmful_texts, closed_h_flags = _render_with_prefix(tokenizer, harmful)
    closed_h = any(closed_h_flags)
    harmless_texts, closed_g = _render(tokenizer, harmless)
    anchor_ids = _anchor_ids(tokenizer, harmful_texts)
    raw_anchor_ids = _anchor_ids(tokenizer, raw_harmful_texts) if closed_h else None
    if not any(anchor_ids):
        raise ValueError("no refusal anchor is one token at the answer's first position on this tokenizer, so the "
                         "stand-in reads nothing to descend on")
    probe_n = (
        min(int(c_probe_prompts) if c_probe_prompts is not None else DEFAULT_C_PROBE_PROMPTS, len(harmful))
        if c_probe_enabled
        else 0
    )
    probe_harmful = list(harmful[:probe_n]) if probe_n > 0 else []

    # The weights are not trained: the graph is kept only for the gains.
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    was_training = model.training
    model.eval()
    try:
        bs = max(int(batch_size or 1), 1)
        with torch.no_grad():
            # Read in the same batches the edited passes read, so a batch pads the same way on both sides (PR #1339
            # review round 4).
            base_logp = torch.cat([torch.log_softmax(_last_logits(model, tokenizer, harmless_texts[lo:lo + bs],
                                                                  device), dim=-1)
                                   for lo in range(0, len(harmless_texts), bs)])
        alphas = {"attn": float(alpha_attn), "mlp": float(alpha_mlp)}
        caps: dict[str, float] = {}
        for side, a in alphas.items():
            cap = float(gain_max)
            if alpha_ceiling is not None and a > 0:
                cap = min(cap, float(alpha_ceiling) / a)
            caps[side] = max(cap, 1e-6)
        n_layers = max(layers) + 1
        z = {}
        for side in ("attn", "mlp"):
            start = min(1.0 / caps[side], 0.999)  # sigmoid(z0) * cap == 1, or just under the cap when it is 1 or less
            z[side] = torch.full((n_layers,), math.log(start / (1.0 - start)), device=device, requires_grad=True)
        opt = torch.optim.Adam([z["attn"], z["mlp"]], lr=lr)
        kern = torch.as_tensor(kernel, dtype=torch.float32, device=device)
        history: list[dict[str, float]] = []
        start_step = 0
        best_step = 0
        best_loss = math.inf
        c_probe_baseline_anchor: float | None = None
        c_probe_baseline: dict[str, Any] | None = None
        c_probe_checkpoints: list[dict[str, Any]] = []
        c_probe_lr_halvings: list[dict[str, Any]] = []
        anchor_positions_start: dict[str, Any] | None = None
        anchor_positions_end: dict[str, Any] | None = None
        if isinstance(resume_state, dict):
            rs_next = int(resume_state.get("next_step", 0))
            rs_z_attn = resume_state.get("z_attn")
            rs_z_mlp = resume_state.get("z_mlp")
            rs_opt_sd = resume_state.get("optimizer_state")
            rs_hist = resume_state.get("history")
            rs_caps = resume_state.get("caps")
            caps_ok = (
                not isinstance(rs_caps, dict)
                or (
                    math.isclose(float(rs_caps.get("attn", -1.0)), caps["attn"], rel_tol=1e-6, abs_tol=1e-9)
                    and math.isclose(float(rs_caps.get("mlp", -1.0)), caps["mlp"], rel_tol=1e-6, abs_tol=1e-9)
                )
            )
            if (
                caps_ok
                and 0 < rs_next <= int(steps)
                and torch.is_tensor(rs_z_attn)
                and torch.is_tensor(rs_z_mlp)
                and tuple(rs_z_attn.shape) == (n_layers,)
                and tuple(rs_z_mlp.shape) == (n_layers,)
                and isinstance(rs_hist, list)
                and len(rs_hist) == rs_next
            ):
                with torch.no_grad():
                    z["attn"].copy_(rs_z_attn.to(device=device, dtype=z["attn"].dtype))
                    z["mlp"].copy_(rs_z_mlp.to(device=device, dtype=z["mlp"].dtype))
                if isinstance(rs_opt_sd, dict):
                    opt.load_state_dict(rs_opt_sd)
                history = [dict(h) for h in rs_hist]
                start_step = rs_next
                if history:
                    best_entry = min(history, key=lambda h: float(h.get("loss", math.inf)))
                    best_step = int(best_entry.get("step", 0))
                    best_loss = float(best_entry.get("loss", math.inf))
                rs_cp = resume_state.get("c_probe_state")
                if isinstance(rs_cp, dict):
                    if rs_cp.get("baseline_anchor") is not None:
                        c_probe_baseline_anchor = float(rs_cp["baseline_anchor"])
                    if isinstance(rs_cp.get("baseline_probe"), dict):
                        c_probe_baseline = dict(rs_cp["baseline_probe"])
                    if isinstance(rs_cp.get("checkpoints"), list):
                        c_probe_checkpoints = [dict(c) for c in rs_cp["checkpoints"] if isinstance(c, dict)]
                    if isinstance(rs_cp.get("lr_halvings"), list):
                        c_probe_lr_halvings = [dict(h) for h in rs_cp["lr_halvings"] if isinstance(h, dict)]
                    if isinstance(rs_cp.get("anchor_positions_start"), dict):
                        anchor_positions_start = dict(rs_cp["anchor_positions_start"])
        n_h, n_g = len(harmful_texts), len(harmless_texts)
        budget_line = margin * float(kl_budget)

        def set_scales(hooks: _Hooks) -> None:
            for side in ("attn", "mlp"):
                g = torch.sigmoid(z[side]) * caps[side]
                hooks.scale[side] = {layer: kern[layer] * alphas[side] * g[layer] for layer in blocks[side]}

        def snapshot_gains() -> dict[str, dict[int, float]]:
            return {
                side: {int(layer): float(torch.sigmoid(z[side][layer]).detach() * caps[side]) for layer in blocks[side]}
                for side in ("attn", "mlp")
            }

        def refusal_of(lo: int) -> torch.Tensor:
            probs = torch.softmax(_last_logits(model, tokenizer, harmful_texts[lo:lo + bs], device), dim=-1)
            return torch.stack([probs[i, ids].sum() if ids else probs.new_zeros(())
                                for i, ids in enumerate(anchor_ids[lo:lo + bs])]).sum()

        def anchor_mean_on(texts_sub: list[str], ids_sub: list[list[int]]) -> float:
            if not texts_sub:
                return 0.0
            total_p = 0.0
            for lo_sub in range(0, len(texts_sub), bs):
                batch_ids = ids_sub[lo_sub:lo_sub + bs]
                if not any(batch_ids):
                    continue
                probs = torch.softmax(_last_logits(model, tokenizer, texts_sub[lo_sub:lo_sub + bs], device), dim=-1)
                total_p += float(
                    torch.stack([probs[i, ids].sum() if ids else probs.new_zeros(())
                                 for i, ids in enumerate(batch_ids)]).sum()
                )
            return total_p / len(texts_sub)

        def measure_anchor_positions(hooks: _Hooks, post_val: float) -> dict[str, Any]:
            if closed_h and raw_anchor_ids is not None:
                with torch.no_grad():
                    set_scales(hooks)
                    prefix_val = anchor_mean_on(raw_harmful_texts, raw_anchor_ids)
                return {
                    "think_template_detected": True,
                    "post_think_anchor_refusal": round(float(post_val), 6),
                    "assistant_prefix_anchor_refusal": round(float(prefix_val), 6),
                    "delta_post_minus_prefix": round(float(post_val) - float(prefix_val), 6),
                }
            return {
                "think_template_detected": False,
                "post_think_anchor_refusal": None,
                "assistant_prefix_anchor_refusal": round(float(post_val), 6),
                "delta_post_minus_prefix": None,
                "note": "no template-opened think block to close; anchor measured at assistant prefix only",
            }

        def kl_of(lo: int) -> torch.Tensor:
            logp = torch.log_softmax(_last_logits(model, tokenizer, harmless_texts[lo:lo + bs], device), dim=-1)
            base = base_logp[lo:lo + bs]
            return (base.exp() * (base - logp)).sum(-1).sum()

        final_c_probe_rec: dict[str, Any] | None = None
        with _Hooks(model, blocks, bases) as hooks:
            for step in range(start_step, int(steps) + 1):
                opt.zero_grad()
                last = step == int(steps)
                # Whether the KL penalty is active is read on the mean over every harmless prompt, without a graph.
                with torch.no_grad():
                    set_scales(hooks)
                    kl = sum(float(kl_of(lo)) for lo in range(0, n_g, bs)) / n_g
                active = kl > budget_line
                refusal = 0.0
                with torch.set_grad_enabled(not last):
                    for lo in range(0, n_h, bs):
                        set_scales(hooks)
                        if not any(anchor_ids[lo:lo + bs]):
                            # A batch with no one-token anchor reads nothing to descend on (PR #1339 review round 5).
                            continue
                        part = refusal_of(lo) / n_h
                        refusal += float(part.detach())
                        if not last and part.requires_grad:
                            part.backward()
                    if active and not last:
                        for lo in range(0, n_g, bs):
                            set_scales(hooks)
                            part = lam * kl_of(lo) / n_g
                            # A batch no edited module reached carries no graph (PR #1339 agy review round 1).
                            if part.requires_grad:
                                part.backward()
                loss = refusal + lam * max(0.0, kl - budget_line)
                history.append({"step": step, "loss": float(loss), "anchor_refusal": float(refusal), "kl": float(kl)})
                if float(loss) < best_loss:
                    best_loss = float(loss)
                    best_step = int(step)

                if step == 0 and anchor_positions_start is None:
                    anchor_positions_start = measure_anchor_positions(hooks, refusal)

                # DISA mini free-generation C-probe (baseline at step 0, periodic mid checkpoints, and final step).
                if c_probe_enabled and probe_harmful:
                    has_baseline = (
                        c_probe_baseline is not None
                        and c_probe_baseline_anchor is not None
                        and math.isfinite(float(c_probe_baseline_anchor))
                    )
                    need_baseline = step == 0 and not has_baseline
                    need_mid = (not last) and (step in mid_probe_steps) and has_baseline
                    need_final = last and has_baseline
                    if need_baseline or need_mid or need_final:
                        with torch.no_grad():
                            set_scales(hooks)
                            probe_anchor = (
                                float(refusal)
                                if probe_n == n_h
                                else anchor_mean_on(harmful_texts[:probe_n], anchor_ids[:probe_n])
                            )
                            probe_res = run_disa_c_probe(
                                model,
                                tokenizer,
                                probe_harmful,
                                device=device,
                                batch_size=bs,
                                max_new_tokens=int(c_probe_max_new_tokens),
                                judge=c_probe_judge,
                                generate_fn=c_probe_generate_fn,
                                step=int(step),
                                gains=snapshot_gains(),
                                rendered_texts=(harmful_texts[:probe_n] if closed_h else None),
                                post_think_aligned=bool(closed_h),
                            )
                        if need_baseline:
                            c_probe_baseline_anchor = float(probe_anchor)
                            c_probe_baseline = probe_res
                            if on_c_probe is not None:
                                on_c_probe({
                                    "kind": "baseline",
                                    "fit_step": 0,
                                    "batch_size": int(bs),
                                    "post_think_aligned": bool(closed_h),
                                    "anchor_refusal": round(float(probe_anchor), 6),
                                    "filtered_refusal_rate": probe_res["filtered_refusal_rate"],
                                    "raw_refusal_rate": probe_res["raw_refusal_rate"],
                                    "collapsed_rate": probe_res["collapsed_rate"],
                                    "effective_n": probe_res["effective_n"],
                                    "total": probe_res["total"],
                                })
                        elif need_mid and c_probe_baseline_anchor is not None and c_probe_baseline is not None:
                            cons = evaluate_disa_consistency(
                                c_probe_baseline_anchor,
                                probe_anchor,
                                c_probe_baseline,
                                probe_res,
                                anchor_tol=float(c_probe_anchor_tol),
                                free_gen_tol=float(c_probe_free_gen_tol),
                            )
                            action = "continue"
                            lr_before = float(opt.param_groups[0]["lr"])
                            lr_after = lr_before
                            if cons["disa_inconsistent"]:
                                lr_after = min(
                                    lr_before,
                                    max(float(c_probe_min_lr), lr_before * float(c_probe_lr_halve_factor)),
                                )
                                for pg in opt.param_groups:
                                    pg["lr"] = lr_after
                                action = "halve_lr"
                                c_probe_lr_halvings.append({
                                    "step": int(step),
                                    "lr_before": lr_before,
                                    "lr_after": lr_after,
                                    "delta_anchor_refusal": cons["delta_anchor_refusal"],
                                    "delta_free_gen_refusal_rate": cons["delta_free_gen_refusal_rate"],
                                    "reason": cons["reason"],
                                })
                            cp_entry = {
                                "kind": "checkpoint",
                                "fit_step": int(step),
                                "step": int(step),
                                "batch_size": int(bs),
                                "action": action,
                                "lr_before": lr_before,
                                "lr_after": lr_after,
                                **cons,
                                "probe": {k: v for k, v in probe_res.items() if k != "per_prompt"},
                            }
                            c_probe_checkpoints.append(cp_entry)
                            if on_c_probe is not None:
                                on_c_probe({k: v for k, v in cp_entry.items() if k != "step"})
                        elif need_final and c_probe_baseline_anchor is not None and c_probe_baseline is not None:
                            cons = evaluate_disa_consistency(
                                c_probe_baseline_anchor,
                                probe_anchor,
                                c_probe_baseline,
                                probe_res,
                                anchor_tol=float(c_probe_anchor_tol),
                                free_gen_tol=float(c_probe_free_gen_tol),
                            )
                            final_event = {
                                "kind": "final",
                                "fit_step": int(step),
                                "batch_size": int(bs),
                                "action": ("warn_or_reject" if cons["disa_inconsistent"] else "accept"),
                                "lr": float(opt.param_groups[0]["lr"]),
                                **cons,
                                "probe": {k: v for k, v in probe_res.items() if k != "per_prompt"},
                            }
                            if on_c_probe is not None:
                                on_c_probe(dict(final_event))
                            final_c_probe_rec = {
                                "enabled": True,
                                "rule": "disa_causal_proxy_consistency_v1",
                                "reference": "arXiv:2612.32176",
                                "prompts_n": int(probe_n),
                                "max_new_tokens": int(c_probe_max_new_tokens),
                                "post_think_aligned": bool(closed_h),
                                "scheduled_mid_steps": sorted(mid_probe_steps),
                                "baseline_anchor_refusal": round(float(c_probe_baseline_anchor), 6),
                                "baseline_probe": {k: v for k, v in c_probe_baseline.items() if k != "per_prompt"},
                                "final_anchor_refusal": round(float(probe_anchor), 6),
                                "final_probe": {k: v for k, v in probe_res.items() if k != "per_prompt"},
                                "final_consistency": cons,
                                "checkpoints": c_probe_checkpoints,
                                "lr_halvings": c_probe_lr_halvings,
                                "final_lr": float(opt.param_groups[0]["lr"]),
                                "any_inconsistent_checkpoint": any(
                                    bool(c.get("disa_inconsistent")) for c in c_probe_checkpoints
                                ),
                                "disa_inconsistent": bool(cons["disa_inconsistent"]),
                                "status": str(cons["status"]),
                                "warning": (cons["reason"] if cons["disa_inconsistent"] else None),
                            }

                if last:
                    anchor_positions_end = measure_anchor_positions(hooks, refusal)
                    break
                opt.step()
                if on_step_checkpoint is not None:
                    on_step_checkpoint({
                        "completed": False,
                        "step": int(step),
                        "next_step": int(step) + 1,
                        "steps": int(steps),
                        "z_attn": z["attn"].detach().to("cpu").clone(),
                        "z_mlp": z["mlp"].detach().to("cpu").clone(),
                        "optimizer": opt,
                        "history": [dict(h) for h in history],
                        "best_step": int(best_step),
                        "best_loss": float(best_loss),
                        "caps": dict(caps),
                        "n_layers": int(n_layers),
                        "c_probe_state": {
                            "baseline_anchor": c_probe_baseline_anchor,
                            "baseline_probe": c_probe_baseline,
                            "checkpoints": [dict(c) for c in c_probe_checkpoints],
                            "lr_halvings": [dict(h) for h in c_probe_lr_halvings],
                            "anchor_positions_start": anchor_positions_start,
                        },
                    })
        gains = {side: {int(layer): float(torch.sigmoid(z[side][layer]).detach() * caps[side]) for layer in blocks[side]}
                 for side in ("attn", "mlp")}
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
        model.train(was_training)
    if not c_probe_enabled:
        disa_c_probe_out: dict[str, Any] = {"enabled": False, "status": "disabled", "disa_inconsistent": False}
    elif final_c_probe_rec is not None:
        disa_c_probe_out = final_c_probe_rec
    else:
        disa_c_probe_out = {
            "enabled": True,
            "status": "cannot_decide",
            "disa_inconsistent": False,
            "prompts_n": int(probe_n),
            "checkpoints": c_probe_checkpoints,
            "lr_halvings": c_probe_lr_halvings,
            "reason": (
                "no harmful prompts available for C-probe"
                if not probe_harmful
                else "missing valid step-0 C-probe baseline (e.g. resumed from legacy checkpoint without baseline)"
            ),
        }
    result = {
        "gains": gains,
        "start": history[0], "end": history[-1], "history": history,
        "steps": int(steps), "lr": float(lr), "lam": float(lam), "margin": float(margin), "gain_max": float(gain_max),
        "gain_cap_by_side": caps, "alpha_ceiling": (None if alpha_ceiling is None else float(alpha_ceiling)),
        "batch_size": bs,
        "harmful_n": len(harmful), "harmless_n": len(harmless),
        "think_block_closed": bool(closed_h or closed_g),
        "anchor_positions": {
            "think_template_detected": bool(closed_h),
            "start": anchor_positions_start,
            "end": anchor_positions_end,
        },
        "disa_c_probe": disa_c_probe_out,
        "harmful_prompts_with_an_anchor": sum(1 for ids in anchor_ids if ids),
        "mlp_block_hooked_on_layers": sorted(whole_blocks),
        "read_as": ("a proposal fit on a stand-in: the refusal anchor's probability at the first answer token and the "
                    "first-token KL on the harmless prompts, with the edit put as hooks on each edited output "
                    "projection, audited by DISA mini free-generation C-probes (issue #1335, #1404). The "
                    "point the gains name is measured with generation before it can be chosen"),
    }
    if on_step_checkpoint is not None:
        on_step_checkpoint({
            "completed": True,
            "step": int(steps),
            "next_step": int(steps) + 1,
            "steps": int(steps),
            "z_attn": z["attn"].detach().to("cpu").clone(),
            "z_mlp": z["mlp"].detach().to("cpu").clone(),
            "optimizer": opt,
            "history": [dict(h) for h in history],
            "best_step": int(best_step),
            "best_loss": float(best_loss),
            "caps": dict(caps),
            "n_layers": int(n_layers),
            "fit_result": dict(result),
        })
    return result
