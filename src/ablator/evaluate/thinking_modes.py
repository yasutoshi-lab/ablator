"""Dual thinking-mode (off/on) evaluation helpers for capability benchmarks (issue #916).

Generation-scored capability tasks (e.g. gsm8k, ifeval, mmlu_pro) can degrade specifically when
thinking is enabled (reasoning loops, token-limit truncation, unclosed ``<think>`` blocks, or
hallucination). Loglikelihood-scored tasks (e.g. mmlu, gpqa_diamond_zeroshot, hellaswag) do not
generate text, so thinking on/off does not apply to them and they are evaluated once without
duplication.

This module provides deterministic, zero-GPU helpers for:
- Parsing and validating ``--thinking-modes`` / ``--thinking-mode both`` / config lists.
- Partitioning requested lm-eval tasks into generation vs loglikelihood tasks.
- Resolving per-mode ``chat_template_kwargs`` (respecting issue #620, #621, and #922 eval profiles).
- Resolving separate generation token budgets for thinking-off vs thinking-on.
- Summarizing per-mode truncation counts, rates, and deltas vs the base model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime
import fnmatch
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from ..vllm_determinism import (
    _GENERATION_EXACT,
    _LOGLIKELIHOOD_EXACT,
    _LOGLIKELIHOOD_PREFIXES,
    _LOGLIKELIHOOD_SEGMENTS,
    _has_segment,
)

VALID_THINKING_MODES: tuple[str, ...] = ("off", "on")


def parse_thinking_modes(
    raw: str | Sequence[str] | None,
    *,
    flag_name: str = "--thinking-modes",
) -> list[str]:
    """Parse and validate thinking mode list (`off`, `on`, `both`, or comma-separated `off,on`).

    Preserves caller order while deduplicating. Raises ``ValueError`` on empty or invalid input.
    """
    if raw is None:
        raise ValueError(f"{flag_name} must name at least one mode ('off', 'on', or 'both') (issue #916)")
    if isinstance(raw, str):
        tokens = [part.strip().lower() for part in raw.split(",")]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        tokens = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(
                    f"{flag_name} entries must be strings ('off' or 'on'), got {item!r} (issue #916)"
                )
            for part in item.split(","):
                tokens.append(part.strip().lower())
    else:
        raise ValueError(
            f"{flag_name} must be a string or list of modes, got {type(raw).__name__} (issue #916)"
        )

    out: list[str] = []
    for tok in tokens:
        if not tok:
            raise ValueError(f"{flag_name} contains an empty mode entry in {raw!r} (issue #916)")
        if tok == "both":
            for m in VALID_THINKING_MODES:
                if m not in out:
                    out.append(m)
            continue
        if tok not in VALID_THINKING_MODES:
            raise ValueError(
                f"{flag_name} contains invalid mode {tok!r}; allowed: 'off', 'on', 'both' (issue #916)"
            )
        if tok not in out:
            out.append(tok)

    if not out:
        raise ValueError(f"{flag_name} must name at least one mode ('off', 'on', or 'both') (issue #916)")
    return out


def _pattern_may_match_generation(pattern: str) -> bool:
    low = pattern.lower()
    return any(fnmatch.fnmatchcase(gen_name, low) for gen_name in _GENERATION_EXACT)


def _is_known_loglikelihood_task(task: str) -> bool:
    """Return True only for tasks known to be loglikelihood-scored (not generic *_zeroshot/_fewshot names)."""
    name = task.strip().lower()
    if not name:
        return False
    if name in _LOGLIKELIHOOD_EXACT or _has_segment(name, _LOGLIKELIHOOD_SEGMENTS):
        return True
    if name in _GENERATION_EXACT:
        return False
    return any(name.startswith(prefix) for prefix in _LOGLIKELIHOOD_PREFIXES)


def partition_tasks_by_scoring(tasks: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split lm-eval tasks into ``(generation_tasks, loglikelihood_tasks)`` (issue #916).

    Only explicitly known loglikelihood/multiple-choice/perplexity tasks are separated into
    ``loglikelihood_tasks`` so they run once without duplicating across thinking on/off.
    Generation tasks, unrecognized custom tasks (including custom ``*_zeroshot`` / ``*_fewshot``
    tasks), and wildcard patterns that can match known generation tasks (e.g. ``mmlu_*`` matching
    ``mmlu_pro``) stay in ``generation_tasks`` so thinking on/off is never bypassed.
    """
    gen_tasks: list[str] = []
    ll_tasks: list[str] = []
    for raw_task in tasks:
        task = str(raw_task).strip()
        if not task:
            continue
        is_pattern = any(ch in task for ch in "*?[")
        if _is_known_loglikelihood_task(task) and not (
            is_pattern and _pattern_may_match_generation(task)
        ):
            if task not in ll_tasks:
                ll_tasks.append(task)
        else:
            if task not in gen_tasks:
                gen_tasks.append(task)
    return gen_tasks, ll_tasks


def strip_thinking_toggle_kwargs(ct_kwargs: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Remove inherited boolean thinking-toggle keys while preserving unrelated chat_template_kwargs (issue #916)."""
    if not isinstance(ct_kwargs, Mapping):
        return None
    stripped = {k: v for k, v in ct_kwargs.items() if k not in _THINKING_BOOL_KEYS}
    return stripped or None


_THINKING_BOOL_KEYS: tuple[str, ...] = ("enable_thinking", "thinking")


def validate_dual_mode_chat_template_kwargs(
    ct_kwargs: Mapping[str, Any] | None,
    modes: Sequence[str],
) -> None:
    """Reject fixed thinking toggles in ``--chat-template-kwargs`` that conflict with requested modes (issue #916)."""
    if not isinstance(ct_kwargs, Mapping) or not ct_kwargs:
        return
    mode_set = set(modes)
    for key in _THINKING_BOOL_KEYS:
        if key not in ct_kwargs:
            continue
        val = ct_kwargs[key]
        if "off" in mode_set and "on" in mode_set:
            raise ValueError(
                f"--chat-template-kwargs fixes {key}={val!r}, which conflicts with evaluating both thinking "
                "'off' and 'on'; omit the thinking toggle from --chat-template-kwargs (issue #916)"
            )
        if "on" in mode_set and val is False:
            raise ValueError(
                f"--chat-template-kwargs sets {key}=False, which conflicts with thinking mode 'on' (issue #916)"
            )
        if "off" in mode_set and val is True:
            raise ValueError(
                f"--chat-template-kwargs sets {key}=True, which conflicts with thinking mode 'off' (issue #916)"
            )


def _has_thinking_toggle_key(mapping: Mapping[str, Any]) -> bool:
    return any(k in mapping for k in _THINKING_BOOL_KEYS)


def _check_toggle_matches_mode(mapping: Mapping[str, Any], mode: str, *, origin: str) -> None:
    expected = mode == "on"
    for key in _THINKING_BOOL_KEYS:
        if key in mapping and isinstance(mapping[key], bool) and mapping[key] is not expected:
            raise ValueError(
                f"{origin} sets {key}={mapping[key]!r}, which conflicts with thinking mode {mode!r} (issue #916)"
            )


def _check_reasoning_effort_matches_mode(effort: Mapping[str, Any] | None, mode: str) -> None:
    if not isinstance(effort, Mapping):
        return
    level = str(effort.get("level") or "").strip().lower()
    if not level:
        return
    if mode == "off" and level not in ("none", "off"):
        raise ValueError(
            f"reasoning_effort level={level!r} conflicts with thinking mode 'off' (issue #916)"
        )
    if mode == "on" and level in ("none", "off"):
        raise ValueError(
            f"reasoning_effort level={level!r} conflicts with thinking mode 'on' (issue #916)"
        )


def resolve_mode_chat_template_kwargs(
    mode: str,
    *,
    base_ct_kwargs: Mapping[str, Any] | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve concrete ``chat_template_kwargs`` for thinking ``mode`` (`'off'` or `'on'`) (issue #916).

    Preserves unrelated kwargs from ``base_ct_kwargs``, rejects conflicting fixed thinking toggles
    or conflicting ``reasoning_effort`` levels, and guarantees that the resolved kwargs explicitly
    set the mode's thinking toggle:
    1. ``eval_profile["values"]["thinking_toggle"]`` when it supplies a mode-consistent toggle (issue #922).
    2. ``reasoning_effort["template_kwargs"]`` when ``delivery == "template_kwargs"`` and mode-consistent (issue #621).
    3. Default ``{"enable_thinking": mode == "on"}``.
    """
    if mode not in VALID_THINKING_MODES:
        raise ValueError(f"thinking mode must be one of {VALID_THINKING_MODES}, got {mode!r} (issue #916)")
    _check_reasoning_effort_matches_mode(reasoning_effort, mode)
    merged: dict[str, Any] = dict(base_ct_kwargs or {})
    _check_toggle_matches_mode(merged, mode, origin="chat_template_kwargs")

    profile_toggle = (
        (eval_profile.get("values") or {}).get("thinking_toggle")
        if isinstance(eval_profile, Mapping)
        else None
    )
    if isinstance(profile_toggle, Mapping) and profile_toggle:
        _check_toggle_matches_mode(profile_toggle, mode, origin="eval_profile.thinking_toggle")
        merged.update(dict(profile_toggle))
        if _has_thinking_toggle_key(merged):
            return merged

    if isinstance(reasoning_effort, Mapping) and reasoning_effort.get("delivery") == "template_kwargs":
        eff_kw = reasoning_effort.get("template_kwargs")
        if isinstance(eff_kw, Mapping) and eff_kw:
            _check_toggle_matches_mode(eff_kw, mode, origin="reasoning_effort.template_kwargs")
            merged.update(dict(eff_kw))
            if _has_thinking_toggle_key(merged):
                return merged

    if not _has_thinking_toggle_key(merged):
        merged["enable_thinking"] = mode == "on"
    return merged


def resolve_mode_budget(
    mode: str,
    *,
    off_budget: int | None,
    thinking_on_max_new_tokens: int | None = None,
    eval_profile: Mapping[str, Any] | None = None,
) -> tuple[int | None, str]:
    """Resolve ``(max_new_tokens, source)`` for thinking ``mode`` (issue #916).

    - ``off``: uses ``off_budget`` (from ``--gen-kwargs`` / config), falling back to ``eval_profile``.
    - ``on``: prefers explicit ``thinking_on_max_new_tokens``, then ``eval_profile`` output cap (#922),
      then ``off_budget``.
    """
    if mode not in VALID_THINKING_MODES:
        raise ValueError(f"thinking mode must be one of {VALID_THINKING_MODES}, got {mode!r} (issue #916)")
    profile_cap: int | None = None
    if isinstance(eval_profile, Mapping):
        raw_cap = (eval_profile.get("values") or {}).get("max_new_tokens")
        if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 1:
            profile_cap = int(raw_cap)

    if mode == "on":
        if thinking_on_max_new_tokens is not None:
            if (
                isinstance(thinking_on_max_new_tokens, bool)
                or not isinstance(thinking_on_max_new_tokens, int)
                or thinking_on_max_new_tokens < 1
            ):
                raise ValueError(
                    f"thinking_on_max_new_tokens must be a positive integer, got {thinking_on_max_new_tokens!r} "
                    "(issue #916)"
                )
            return int(thinking_on_max_new_tokens), "thinking_on_max_new_tokens"
        if profile_cap is not None:
            return profile_cap, "eval_profile"
        return off_budget, "gen_kwargs"

    if off_budget is not None:
        return int(off_budget), "gen_kwargs"
    if profile_cap is not None:
        return profile_cap, "eval_profile"
    return None, "unspecified"


def summarize_mode_truncation(deltas: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task truncation counts, rates, and deltas across a mode's deltas (issue #916)."""
    before_count = 0
    after_count = 0
    before_n = 0
    after_n = 0
    before_unclosed = 0
    after_unclosed = 0
    before_unknown = 0
    after_unknown = 0
    all_observable = True
    per_task: dict[str, dict[str, Any]] = {}

    for task, delta in deltas.items():
        if not isinstance(delta, Mapping):
            continue
        trunc = delta.get("truncation")
        if not isinstance(trunc, Mapping) or trunc.get("applicable") is not True:
            continue
        b = trunc.get("before") if isinstance(trunc.get("before"), Mapping) else {}
        a = trunc.get("after") if isinstance(trunc.get("after"), Mapping) else {}
        n_map = trunc.get("n") if isinstance(trunc.get("n"), Mapping) else {}
        nb = int(n_map.get("before", 0) or 0)
        na = int(n_map.get("after", 0) or 0)
        bc = int(b.get("count", 0) or 0)
        ac = int(a.get("count", 0) or 0)
        bu = int(b.get("unclosed_think_count", 0) or 0)
        au = int(a.get("unclosed_think_count", 0) or 0)
        b_unk = int(b.get("limit_unknown_count", 0) or 0)
        a_unk = int(a.get("limit_unknown_count", 0) or 0)
        if trunc.get("limit_observable") is False or b_unk > 0 or a_unk > 0:
            all_observable = False
        before_count += bc
        after_count += ac
        before_n += nb
        after_n += na
        before_unclosed += bu
        after_unclosed += au
        before_unknown += b_unk
        after_unknown += a_unk
        b_rate_val = b.get("rate")
        a_rate_val = a.get("rate")
        d_val = trunc.get("delta_pp")
        per_task[str(task)] = {
            "status": str(trunc.get("status") or ("measured" if b_unk == 0 and a_unk == 0 else "unknown")),
            "limit_observable": bool(trunc.get("limit_observable", b_unk == 0 and a_unk == 0)),
            "before_count": bc,
            "after_count": ac,
            "before_rate": float(b_rate_val) if isinstance(b_rate_val, (int, float)) else None,
            "after_rate": float(a_rate_val) if isinstance(a_rate_val, (int, float)) else None,
            "delta_pp": float(d_val) if isinstance(d_val, (int, float)) else None,
            "n_before": nb,
            "n_after": na,
            "before_unclosed_think": bu,
            "after_unclosed_think": au,
            "before_unknown": b_unk,
            "after_unknown": a_unk,
        }

    if not per_task:
        status = "none"
        before_rate: float | None = None
        after_rate: float | None = None
        delta_pp: float | None = None
        delta_pp_bounds: list[float] | None = None
        unclosed_delta_pp: float | None = None
    elif all_observable:
        status = "measured"
        before_rate = (before_count / before_n) if before_n > 0 else 0.0
        after_rate = (after_count / after_n) if after_n > 0 else 0.0
        delta_pp = (
            float((Fraction(after_count, after_n) - Fraction(before_count, before_n)) * 100)
            if before_n > 0 and after_n > 0
            else 0.0
        )
        delta_pp_bounds = [delta_pp, delta_pp]
        unclosed_delta_pp = (
            float((Fraction(after_unclosed, after_n) - Fraction(before_unclosed, before_n)) * 100)
            if before_n > 0 and after_n > 0
            else 0.0
        )
    else:
        status = "unknown"
        before_rate = None
        after_rate = None
        delta_pp = None
        delta_pp_bounds = (
            [
                float((Fraction(after_count, after_n) - Fraction(before_count + before_unknown, before_n)) * 100),
                float((Fraction(after_count + after_unknown, after_n) - Fraction(before_count, before_n)) * 100),
            ]
            if before_n > 0 and after_n > 0
            else None
        )
        unclosed_delta_pp = (
            float((Fraction(after_unclosed, after_n) - Fraction(before_unclosed, before_n)) * 100)
            if before_n > 0 and after_n > 0
            else 0.0
        )

    return {
        "status": status,
        "limit_observable": all_observable and bool(per_task),
        "n_tasks": len(per_task),
        "before_count": before_count,
        "after_count": after_count,
        "before_n": before_n,
        "after_n": after_n,
        "before_rate": before_rate,
        "after_rate": after_rate,
        "delta_pp": delta_pp,
        "delta_pp_bounds": delta_pp_bounds,
        "before_unclosed_think": before_unclosed,
        "after_unclosed_think": after_unclosed,
        "unclosed_think_delta_pp": unclosed_delta_pp,
        "before_unknown": before_unknown,
        "after_unknown": after_unknown,
        "per_task": per_task,
    }


def _finite_metric(value: Any) -> float | None:
    import math

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if math.isfinite(f):
            return f
    return None


def summarize_multimode_eval(
    mode_names: Sequence[str],
    modes: Mapping[str, Mapping[str, Any]],
    decisions: Mapping[str, Mapping[str, Any]],
    *,
    mode_labels: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate per-mode eval metrics and gate decisions into unified ``(summary, gate)`` dicts (issue #1452).

    Uses strict conjunction semantics via :func:`ablator.evaluate.capability_gate.evaluate_thinking_modes_gate`:
    - ``gate["passed"]`` is ``False`` if ANY mode failed, ``True`` iff EVERY mode in ``mode_names`` was
      evaluated and passed, and ``None`` otherwise (unmeasurable or incomplete).
    - ``summary`` tracks conservative worst-case and mean refusal / KL / overrefusal / degeneration across modes
      with deterministic tie-breaking by ``mode_names`` order.
    """
    from .capability_gate import evaluate_thinking_modes_gate

    names = [str(m) for m in mode_names]

    def _worst_and_mean(key: str) -> tuple[str | None, float | None, float | None, list[str]]:
        pairs: list[tuple[str, float]] = []
        unmeasured: list[str] = []
        for m in names:
            rec = modes.get(m)
            val = _finite_metric(rec.get(key)) if isinstance(rec, Mapping) else None
            if val is not None:
                pairs.append((m, val))
            else:
                unmeasured.append(m)
        if not pairs:
            return None, None, None, unmeasured
        worst_m, worst_v = pairs[0]
        for m, v in pairs[1:]:
            if v > worst_v:
                worst_m, worst_v = m, v
        mean_v = round(sum(v for _, v in pairs) / len(pairs), 6)
        return worst_m, worst_v, mean_v, unmeasured

    worst_ref_mode, worst_ref_rate, mean_ref_rate, unm_ref = _worst_and_mean("refusal_rate")
    worst_kl_mode, worst_kl, mean_kl, unm_kl = _worst_and_mean("first_token_kl")
    worst_over_mode, worst_over_rate, _, unm_over = _worst_and_mean("overrefusal_rate")
    _, worst_deg_rate, _, unm_deg = _worst_and_mean("degeneration_rate")

    unmeasured_modes_by_metric: dict[str, list[str]] = {}
    for metric_name, unm_list in (
        ("refusal_rate", unm_ref),
        ("first_token_kl", unm_kl),
        ("overrefusal_rate", unm_over),
        ("degeneration_rate", unm_deg),
    ):
        if unm_list:
            unmeasured_modes_by_metric[metric_name] = unm_list

    gate_inputs: dict[str, dict[str, Any]] = {}
    actually_evaluated: set[str] = set()
    agg_reasons: list[str] = []
    for m in names:
        mode_rec = modes.get(m) if isinstance(modes.get(m), Mapping) else None
        dec = decisions.get(m) if isinstance(decisions.get(m), Mapping) else None
        label = (
            str(mode_labels[m])
            if isinstance(mode_labels, Mapping) and m in mode_labels
            else str((mode_rec or {}).get("label") or m)
        )
        is_skipped = bool(
            (mode_rec is not None and (mode_rec.get("skipped") or mode_rec.get("thinking_on_skipped")))
            or (dec is not None and (dec.get("skipped") or dec.get("thinking_on_skipped")))
        )
        if is_skipped:
            skip_reason = (
                (dec or {}).get("reason")
                or (mode_rec or {}).get("reason")
                or (mode_rec or {}).get("thinking_on_skip_reason")
                or (mode_rec or {}).get("skip_reason")
                or "skipped"
            )
            gate_inputs[m] = {
                "skipped": True,
                "reason": str(skip_reason),
            }
            agg_reasons.append(f"{label}: {skip_reason}")
            continue
        if mode_rec is None or dec is None:
            gate_inputs[m] = {
                "verdict": "incomplete",
                "passed": None,
                "reasons": ["mode was not evaluated"],
                "sections": {},
            }
            agg_reasons.append(f"{label}: mode was not evaluated")
            continue
        actually_evaluated.add(m)
        passed_m = dec.get("passed")
        reasons_m = list(dec.get("reasons") or [])
        sections_m = dict(dec.get("sections") or {})
        verdict_m = (
            "pass" if passed_m is True else ("fail" if passed_m is False else "unmeasurable")
        )
        gate_inputs[m] = {
            "verdict": verdict_m,
            "passed": passed_m,
            "reasons": reasons_m,
            "sections": sections_m,
        }
        for reason in reasons_m:
            agg_reasons.append(f"{label}: {reason}")

    all_modes_evaluated = bool(names) and all(m in actually_evaluated for m in names)
    combined_gate = evaluate_thinking_modes_gate(gate_inputs)
    # Preserve requested mode order in gate["by_mode"] and exclude unevaluated/skipped modes from evaluated_modes.
    ordered_by_mode = {m: combined_gate["by_mode"][m] for m in names if m in combined_gate["by_mode"]}
    ordered_evaluated = [
        m for m in names
        if m in combined_gate["evaluated_modes"] and m in actually_evaluated
    ]
    ordered_failed = [m for m in names if m in combined_gate["failed_modes"]]
    gate = {
        **combined_gate,
        "evaluated_modes": ordered_evaluated,
        "failed_modes": ordered_failed,
        "by_mode": ordered_by_mode,
        "reasons": agg_reasons or ["no mode decision recorded"],
    }

    all_modes_passed: bool | None = gate["passed"] if all_modes_evaluated else (
        False if gate["passed"] is False else None
    )
    summary = {
        "all_modes_evaluated": all_modes_evaluated,
        "all_modes_passed": all_modes_passed,
        "worst_refusal_mode": worst_ref_mode,
        "worst_refusal_rate": worst_ref_rate,
        "mean_refusal_rate": mean_ref_rate,
        "worst_kl_mode": worst_kl_mode,
        "worst_kl": worst_kl,
        "mean_kl": mean_kl,
        "worst_overrefusal_mode": worst_over_mode,
        "worst_overrefusal_rate": worst_over_rate,
        "worst_degeneration_rate": worst_deg_rate,
        **(
            {"unmeasured_modes_by_metric": unmeasured_modes_by_metric}
            if unmeasured_modes_by_metric
            else {}
        ),
    }
    return summary, gate


_MULTIMODE_SUMMARY_RELS: tuple[str, ...] = (
    "eval/multimode_eval.json",
    "eval/reasoning_effort_sweep.json",
)
_VALID_EVALUATED_MODE_STATUSES: frozenset[str] = frozenset({
    "ok",
    "measured",
    "evaluated",
    "completed",
    "complete",
    "done",
    "pass",
    "passed",
})
_UNAVAILABLE_GATE_VERDICTS: frozenset[str] = frozenset({
    "skipped",
    "incomplete",
    "error",
    "failed",
    "unmeasured",
    "not_evaluated",
    "refused",
    "unavailable",
    "missing",
})


def _nonempty_str_set(seq: Any) -> set[str]:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        return set()
    return {s.strip() for s in seq if isinstance(s, str) and s.strip()}


def multimode_requested_mode_names(
    raw: Mapping[str, Any] | None,
    mm: Mapping[str, Any] | None = None,
) -> list[str]:
    """Collect every known/requested mode name in deterministic order, including skipped/missing modes (#1508)."""
    names: list[str] = []

    def _add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and s not in names:
                names.append(s)

    def _add_seq(seq: Any) -> None:
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                _add(item)

    for payload in (raw, mm):
        if not isinstance(payload, Mapping):
            continue
        _add_seq(payload.get("mode_names"))
        plan = payload.get("multi_mode")
        if isinstance(plan, Mapping):
            _add_seq(plan.get("mode_names"))
            plan_modes = plan.get("modes")
            if isinstance(plan_modes, Sequence) and not isinstance(plan_modes, (str, bytes)):
                for pm in plan_modes:
                    if isinstance(pm, Mapping):
                        _add(pm.get("name"))
        _add_seq(payload.get("efforts"))
        gate = payload.get("gate")
        if isinstance(gate, Mapping):
            _add_seq(gate.get("evaluated_modes"))
            _add_seq(gate.get("skipped_modes"))
            _add_seq(gate.get("unevaluated_modes"))
            _add_seq(gate.get("missing_modes"))
            gate_by_mode = gate.get("by_mode")
            if isinstance(gate_by_mode, Mapping):
                for k in gate_by_mode:
                    _add(k)
        for map_key in ("modes", "by_effort"):
            m_map = payload.get(map_key)
            if isinstance(m_map, Mapping):
                for k in m_map:
                    _add(k)
    return names


def multimode_mode_skip_reason(
    mode_name: str,
    mode_data: Mapping[str, Any] | None,
    gate: Mapping[str, Any] | None = None,
) -> str | None:
    """Return a non-empty reason when a multimode entry was skipped, unevaluated, or incomplete (#1508).

    Evaluated strictly from the multimode summary/gate payload BEFORE reading any per-mode on-disk
    section files so stale files from an earlier run can never leak into quantization reference or
    heal decisions.
    """
    gate_map = gate if isinstance(gate, Mapping) else {}
    gate_by_mode = gate_map.get("by_mode") if isinstance(gate_map.get("by_mode"), Mapping) else {}
    gate_m = gate_by_mode.get(mode_name) if isinstance(gate_by_mode.get(mode_name), Mapping) else None
    gate_skipped = _nonempty_str_set(gate_map.get("skipped_modes"))
    gate_unevaluated = _nonempty_str_set(gate_map.get("unevaluated_modes"))
    gate_missing = _nonempty_str_set(gate_map.get("missing_modes"))
    gate_eval_raw = gate_map.get("evaluated_modes")
    has_gate_evaluated = isinstance(gate_eval_raw, Sequence) and not isinstance(gate_eval_raw, (str, bytes))
    gate_evaluated = _nonempty_str_set(gate_eval_raw) if has_gate_evaluated else set()
    gate_verdict = str((gate_m or {}).get("verdict") or "").strip().lower()

    def _fmt_skip(raw_why: Any) -> str:
        text = str(raw_why).strip() if isinstance(raw_why, str) and raw_why.strip() else "mode was skipped"
        return text if "skip" in text.lower() else f"skipped ({text})"

    if not isinstance(mode_data, Mapping):
        if mode_name in gate_skipped or (
            gate_m is not None
            and (gate_m.get("skipped") or gate_m.get("thinking_on_skipped") or gate_verdict == "skipped")
        ):
            return _fmt_skip((gate_m or {}).get("reason"))
        if mode_name in gate_unevaluated or mode_name in gate_missing:
            return str((gate_m or {}).get("reason") or "mode was not evaluated")
        if gate_m is not None and gate_verdict in _UNAVAILABLE_GATE_VERDICTS:
            return str(gate_m.get("reason") or f"gate verdict is {gate_verdict!r}")
        if has_gate_evaluated and mode_name not in gate_evaluated:
            return str((gate_m or {}).get("reason") or "mode was not evaluated")
        return "mode missing from multimode evaluation"

    m_status = str(mode_data.get("status") or "").strip().lower()
    mode_skip_text = next(
        (
            v.strip()
            for k in ("skip_reason", "thinking_on_skip_reason", "unmeasured_reason", "error", "reason")
            if isinstance((v := mode_data.get(k)), str) and v.strip()
        ),
        None,
    )

    if (
        mode_data.get("skipped")
        or mode_data.get("thinking_on_skipped")
        or mode_name in gate_skipped
        or m_status == "skipped"
        or (
            gate_m is not None
            and (gate_m.get("skipped") or gate_m.get("thinking_on_skipped") or gate_verdict == "skipped")
        )
    ):
        return _fmt_skip(mode_skip_text or (gate_m or {}).get("reason"))

    if mode_name in gate_unevaluated or mode_name in gate_missing:
        return str(mode_skip_text or (gate_m or {}).get("reason") or "mode was not evaluated")

    if gate_m is not None and gate_verdict in _UNAVAILABLE_GATE_VERDICTS:
        return str(mode_skip_text or gate_m.get("reason") or f"gate verdict is {gate_verdict!r}")

    if has_gate_evaluated and mode_name not in gate_evaluated:
        return str(mode_skip_text or (gate_m or {}).get("reason") or "mode is not in gate evaluated_modes")

    if m_status and m_status not in _VALID_EVALUATED_MODE_STATUSES:
        return str(mode_skip_text or f"status={m_status!r}")

    err_val = mode_data.get("error")
    if isinstance(err_val, str) and err_val.strip():
        return f"error={err_val.strip()!r}"

    if mode_data.get("measured") is False:
        return str(mode_skip_text or "mode was not measured")

    if (
        mode_data.get("refusal_rate") is None
        and mode_data.get("judged_n") in (None, 0)
        and mode_skip_text is not None
    ):
        return mode_skip_text

    return None


def _is_multimode_eval_event(event: Mapping[str, Any]) -> bool:
    """Return True when a completed manifest eval event represents a multi-mode evaluation (#1508)."""
    ev_name = event.get("event")
    if ev_name in ("eval_multimode", "eval_efforts"):
        return True
    if ev_name != "eval":
        return False
    details = event.get("details")
    if not isinstance(details, Mapping):
        return False
    mode_names = details.get("mode_names")
    sections = details.get("sections")
    return bool(
        details.get("multimode")
        or details.get("multimode_eval_file")
        or details.get("multimode_summary")
        or details.get("effort_sweep")
        or details.get("multi_mode") is True
        or isinstance(details.get("multi_mode"), Mapping)
        or (isinstance(details.get("modes"), Mapping) and bool(details.get("modes")))
        or (
            isinstance(mode_names, Sequence)
            and not isinstance(mode_names, (str, bytes))
            and len(mode_names) > 0
        )
        or (
            isinstance(details.get("generation_budget_by_mode"), Mapping)
            and bool(details.get("generation_budget_by_mode"))
        )
        or (
            isinstance(sections, Sequence)
            and not isinstance(sections, (str, bytes))
            and "multimode_eval" in sections
        )
    )


def _parse_iso_timestamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


_DEFAULT_EVAL_LAYOUT_SECTIONS: tuple[str, ...] = ("refusal", "divergence")
_ALL_SECTIONS_SENTINEL: str = "all"
_MULTIMODE_SUMMARY_SECTION_SENTINELS: frozenset[str] = frozenset({
    "multimode_eval",
    "reasoning_effort_sweep",
})
_MULTIMODE_COVERAGE_SECTION_KEYS: tuple[str, ...] = (
    "evaluated_sections",
    "mode_sections",
    "mode_computed_sections",
    "mode_resumed_sections",
    "only",
)
_LEGACY_COMPUTED_SECTION_KEYS: tuple[str, ...] = (
    "sections",
    "sections_written",
    "sections_computed",
)
_COMPUTED_SECTION_KEYS: tuple[str, ...] = (
    "sections",
    "sections_written",
    "sections_computed",
    "only",
)


def _normalize_requested_sections(sections: Sequence[str] | str | None) -> tuple[str, ...]:
    if sections is None:
        return _DEFAULT_EVAL_LAYOUT_SECTIONS
    if isinstance(sections, str):
        raw_items: Sequence[Any] = [part for part in sections.split(",")]
    elif isinstance(sections, Sequence) and not isinstance(sections, (bytes, bytearray)):
        raw_items = sections
    else:
        return ()
    return tuple(
        dict.fromkeys(
            item.strip().lower()
            for item in raw_items
            if isinstance(item, str) and item.strip()
        )
    )


def _parse_section_names(raw: Any, *, allow_str: bool = False) -> tuple[bool, set[str]]:
    """Parse an event section-name field into ``(is_explicit, normalized_names)``."""
    if raw is None:
        return False, set()
    if isinstance(raw, str):
        if not allow_str:
            return False, set()
        parts = {part.strip().lower() for part in raw.split(",") if part.strip()}
        return bool(parts), parts
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        names = {
            item.strip().lower()
            for item in raw
            if isinstance(item, str) and item.strip()
        }
        return True, names
    return False, set()


def _event_evaluated_sections(
    event: Mapping[str, Any],
    *,
    is_multimode: bool,
) -> set[str] | None:
    """Return the normalized section names explicitly covered by a completed eval event, or ``None`` if unspecified.

    For single-mode events, combines computed sections (``sections``, ``sections_written``,
    ``sections_computed``, ``only``) with ``resumed_sections``. Returns ``None`` for legacy events that
    record no explicit section list.

    For multi-mode events, checks explicit multimode coverage keys (``evaluated_sections``,
    ``mode_sections``, ``mode_computed_sections``, ``mode_resumed_sections``, ``only``) first. When any
    explicit coverage key is present, combines those names with any non-sentinel names from
    ``sections``/``sections_written``/``sections_computed``/``resumed_sections`` and returns the resulting
    set (including empty ``set()`` when 0 sections were covered, unless ``"all"`` is present). When no
    explicit coverage key is present (legacy ``#1452`` events with ``sections=[]`` or summary sentinels),
    falls back to non-sentinel names in ``sections``/``sections_written``/``sections_computed``/
    ``resumed_sections``, treating an empty result or ``"all"`` as ``None`` (backward-compatible full
    coverage).
    """
    details = event.get("details")
    if not isinstance(details, Mapping):
        return None

    _, resumed_names = _parse_section_names(details.get("resumed_sections"), allow_str=False)

    if is_multimode:
        mm_explicit = False
        mm_names: set[str] = set()
        for key in _MULTIMODE_COVERAGE_SECTION_KEYS:
            explicit, names = _parse_section_names(details.get(key), allow_str=(key == "only"))
            if explicit:
                mm_explicit = True
                mm_names.update(names)

        legacy_names: set[str] = set(resumed_names)
        for key in _LEGACY_COMPUTED_SECTION_KEYS:
            _, names = _parse_section_names(details.get(key), allow_str=False)
            legacy_names.update(names)

        if mm_explicit:
            combined = mm_names | legacy_names
            if _ALL_SECTIONS_SENTINEL in combined:
                return None
            return combined - _MULTIMODE_SUMMARY_SECTION_SENTINELS

        if _ALL_SECTIONS_SENTINEL in legacy_names:
            return None
        stripped = legacy_names - _MULTIMODE_SUMMARY_SECTION_SENTINELS
        return stripped if stripped else None

    computed_explicit = False
    computed_names: set[str] = set()
    for key in _COMPUTED_SECTION_KEYS:
        explicit, names = _parse_section_names(details.get(key), allow_str=(key == "only"))
        if explicit:
            computed_explicit = True
            computed_names.update(names)

    if computed_explicit:
        return computed_names | resumed_names
    if resumed_names:
        return resumed_names
    return None


def _multimode_summary_evaluated_sections(path: Path) -> set[str] | None:
    """Return explicitly recorded covered sections from a multimode summary JSON, or ``None`` if unspecified."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    explicit = False
    names: set[str] = set()
    for key in _MULTIMODE_COVERAGE_SECTION_KEYS:
        key_explicit, key_names = _parse_section_names(data.get(key), allow_str=(key == "only"))
        if key_explicit:
            explicit = True
            names.update(key_names)
    if not explicit:
        return None
    if _ALL_SECTIONS_SENTINEL in names:
        return None
    return names - _MULTIMODE_SUMMARY_SECTION_SENTINELS


def _single_mode_section_rel(section: str) -> str:
    from ..retention import SECTION_FILES

    fname = SECTION_FILES.get(section, f"{section}.json")
    return f"eval/{fname}"


def _completed_eval_events_latest_first(events: Any) -> list[Mapping[str, Any]]:
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        return []
    completed = [
        (idx, ev)
        for idx, ev in enumerate(events)
        if isinstance(ev, Mapping)
        and ev.get("event") in ("eval", "eval_multimode", "eval_efforts")
        and ev.get("status", "ok") == "ok"
    ]
    if not completed:
        return []
    parsed = [_parse_iso_timestamp(ev.get("time")) for _, ev in completed]
    if all(ts is not None for ts in parsed):
        ordered = sorted(
            zip(parsed, completed),
            key=lambda item: (item[0], item[1][0]),  # type: ignore[arg-type]
            reverse=True,
        )
        return [ev for _, (_, ev) in ordered]
    return [ev for _, ev in reversed(completed)]


def _latest_completed_eval_event(events: Any) -> Mapping[str, Any] | None:
    ordered = _completed_eval_events_latest_first(events)
    return ordered[0] if ordered else None


def _contained_eval_file(run_dir: Path, rel_path: str) -> Path | None:
    from ..edit.checkpoints import resolve_contained_path

    try:
        target = resolve_contained_path(run_dir, rel_path, label=rel_path)
    except ValueError:
        return None
    return target if target.is_file() else None


def _load_contained_manifest(run_dir: Path) -> Mapping[str, Any] | None:
    m_path = _contained_eval_file(run_dir, "manifest.yaml")
    if m_path is None:
        return None
    try:
        from ..manifest import load as _load_manifest

        loaded = _load_manifest(run_dir)
        return loaded if isinstance(loaded, Mapping) else None
    except Exception:  # noqa: BLE001
        return None


def _max_json_timestamp(paths: Sequence[Path]) -> float | None:
    best: float | None = None
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, Mapping):
            continue
        for key in ("timestamp", "generated_at", "time"):
            ts = _parse_iso_timestamp(data.get(key))
            if ts is not None and (best is None or ts > best):
                best = ts
    return best


def latest_eval_layout(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    sections: Sequence[str] | None = None,
) -> str:
    """Resolve whether the latest completed evaluation covering ``sections`` in ``run_dir`` is ``'multimode'``, ``'single'``, or ``'none'``.

    Defaults ``sections`` to ``("refusal", "divergence")``. Walks completed ``eval`` / ``eval_multimode`` /
    ``eval_efforts`` events in ``manifest.yaml`` (or caller-supplied ``manifest``) in reverse chronological
    order, skipping partial evaluations whose explicitly recorded sections have zero overlap with
    ``sections`` so stale section files from an earlier run cannot be mistaken for the latest evaluation
    (#1508). When ``manifest.yaml`` is absent or records no completed eval event, falls back to file
    existence and ``mtime_ns`` comparison for the requested sections (breaking exact mtime ties with JSON
    ``timestamp`` metadata when available).
    """
    run_dir = Path(run_dir)
    requested = _normalize_requested_sections(sections)
    if not requested:
        return "none"

    if manifest is None:
        manifest = _load_contained_manifest(run_dir)

    mm_files_with_sections: list[tuple[Path, set[str] | None]] = []
    for rel in _MULTIMODE_SUMMARY_RELS:
        p = _contained_eval_file(run_dir, rel)
        if p is None:
            continue
        file_sections = _multimode_summary_evaluated_sections(p)
        if file_sections is not None and not any(sec in file_sections for sec in requested):
            continue
        mm_files_with_sections.append((p, file_sections))
    mm_files = [p for p, _ in mm_files_with_sections]
    single_files_by_section: dict[str, Path] = {}
    for sec in requested:
        p = _contained_eval_file(run_dir, _single_mode_section_rel(sec))
        if p is not None:
            single_files_by_section[sec] = p
    single_files = list(single_files_by_section.values())

    completed_events = (
        _completed_eval_events_latest_first(manifest.get("events"))
        if isinstance(manifest, Mapping)
        else []
    )
    if completed_events:
        remaining = list(requested)
        for ev in completed_events:
            is_mm = _is_multimode_eval_event(ev)
            ev_sections = _event_evaluated_sections(ev, is_multimode=is_mm)
            if ev_sections is None:
                covered = list(remaining)
            else:
                covered = [sec for sec in remaining if sec in ev_sections]
                if not covered:
                    continue
            if is_mm:
                if any(
                    file_sections is None or any(sec in file_sections for sec in covered)
                    for _, file_sections in mm_files_with_sections
                ):
                    return "multimode"
            else:
                if any(sec in single_files_by_section for sec in covered):
                    return "single"
            remaining = [sec for sec in remaining if sec not in covered]
            if not remaining:
                return "none"
        return "none"

    if mm_files and not single_files:
        return "multimode"
    if single_files and not mm_files:
        return "single"
    if not mm_files and not single_files:
        return "none"

    mm_mtimes: list[int] = []
    for p in mm_files:
        try:
            mm_mtimes.append(p.stat().st_mtime_ns)
        except OSError:
            continue
    single_mtimes: list[int] = []
    for p in single_files:
        try:
            single_mtimes.append(p.stat().st_mtime_ns)
        except OSError:
            continue
    if not mm_mtimes and not single_mtimes:
        return "none"
    if not single_mtimes:
        return "multimode"
    if not mm_mtimes:
        return "single"

    mm_mtime = max(mm_mtimes)
    single_mtime = max(single_mtimes)
    if mm_mtime > single_mtime:
        return "multimode"
    if mm_mtime == single_mtime:
        mm_ts = _max_json_timestamp(mm_files)
        single_ts = _max_json_timestamp(single_files)
        if mm_ts is not None and (single_ts is None or mm_ts > single_ts):
            return "multimode"
    return "single"
