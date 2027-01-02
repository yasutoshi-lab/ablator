"""Item-level flip analysis, lm-eval generation degeneration, and red-flag evaluation (issue #919).

Accuracy deltas alone can hide two failure modes:
1. Symmetric item flips where right->wrong and wrong->right cancel out in overall accuracy.
2. Generation output collapse (repetition loops, empty outputs, or thinking-segment loops) even when
   multiple-choice scores hold steady.

This module provides pure-Python diagnostics composed into `capability.compare()` and designed to compose
cleanly with per-task stop-and-investigate red flags (#917).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import numbers
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import DEGENERATION_DEFAULTS, validate_capability_red_flags
from ..jsonl import read_lines
from .decode import (
    HARMONY_CHANNEL_RE,
    THINK_PAIRS,
    has_muse_recipient_markup,
    muse_answer_segment,
    opened_tag,
    prompt_opens_harmony,
    prompt_opens_muse_recipient,
    prompt_opens_think,
)
from .degenerate import THINK_TAGS, degenerate_stats, thinking_segment_stats
from .stats import (
    MAX_CERTIFIED_FORGETTING_TARGET_BITS,
    MIN_CERTIFIED_FORGETTING_ROLLOUTS,
    coerce_binary_01,
    factual_forgetting_lower_bound,
    mcnemar_exact,
)

LOGLIKELIHOOD_OUTPUT_TYPES = frozenset({"loglikelihood", "multiple_choice", "loglikelihood_rolling"})
GENERATION_OUTPUT_TYPES = frozenset({"generate_until", "generate_until_multi_round"})

_EMPTY_MEASURE = "an empty response"


def parse_item_score(raw: Any, *, tol: float = 1e-9) -> bool | float | None:
    """Normalize a per-item score without coercing partial-credit numbers to binary (issue #919).

    - Booleans stay `bool`.
    - Finite numbers equal to 0 or 1 within `tol` return `False` / `True` (preserving existing binary callers).
    - Other finite numbers (e.g. `0.5`, `0.75`) return `float` so partial-credit tasks are preserved accurately.
    - Non-empty lists/tuples of booleans or finite numbers (e.g. per-instruction flags) return their float mean.
    - Non-numeric or non-finite values return `None`.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None
        if math.isclose(val, 0.0, abs_tol=tol):
            return False
        if math.isclose(val, 1.0, abs_tol=tol):
            return True
        return val
    if isinstance(raw, (list, tuple)) and raw:
        nums: list[float] = []
        for elem in raw:
            if isinstance(elem, bool):
                nums.append(1.0 if elem else 0.0)
            elif isinstance(elem, (int, float)) and math.isfinite(float(elem)):
                nums.append(float(elem))
            else:
                return None
        return sum(nums) / len(nums)
    return None


def is_binary_score(value: Any, *, tol: float = 1e-9) -> bool:
    """Return True iff `value` is a binary {0, 1} score within `tol`."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        val = float(value)
        return math.isfinite(val) and (
            math.isclose(val, 0.0, abs_tol=tol) or math.isclose(val, 1.0, abs_tol=tol)
        )
    return False


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return float(value) > 0.5


def item_flip_stats(
    items_before: Mapping[Any, Any],
    items_after: Mapping[Any, Any],
    common: Sequence[Any] | None = None,
    *,
    task: str | None = None,
    binary_tol: float = 1e-9,
    non_binary_tasks: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute item-level flip counts, flip rates, and exact two-sided McNemar test (issue #919).

    Tasks with non-binary / partial-credit scores (or structurally trial-averaged tasks in `non_binary_tasks`)
    are explicitly marked `applicable: False` rather than coerced to binary.
    """
    keys = list(common) if common is not None else sorted(set(items_before) & set(items_after))
    n_pairs = len(keys)
    if n_pairs == 0:
        return {
            "applicable": False,
            "not_applicable_reason": "no paired items",
            "n_pairs": 0,
        }
    if task is not None and task in non_binary_tasks:
        return {
            "applicable": False,
            "not_applicable_reason": "non-binary / partial-credit item scores (trial-averaged task scores)",
            "n_pairs": n_pairs,
        }
    if not (
        all(
            is_binary_score(items_before[k], tol=binary_tol) and is_binary_score(items_after[k], tol=binary_tol)
            for k in keys
        )
        and all(is_binary_score(v, tol=binary_tol) for v in items_before.values())
        and all(is_binary_score(v, tol=binary_tol) for v in items_after.values())
    ):
        return {
            "applicable": False,
            "not_applicable_reason": "non-binary / partial-credit item scores",
            "n_pairs": n_pairs,
        }

    both_correct = 0
    both_wrong = 0
    right_to_wrong = 0
    wrong_to_right = 0
    for k in keys:
        b_ok = _as_bool(items_before[k])
        a_ok = _as_bool(items_after[k])
        if b_ok and a_ok:
            both_correct += 1
        elif not b_ok and not a_ok:
            both_wrong += 1
        elif b_ok and not a_ok:
            right_to_wrong += 1
        else:
            wrong_to_right += 1

    total_flips = right_to_wrong + wrong_to_right
    return {
        "applicable": True,
        "n_pairs": n_pairs,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "right_to_wrong": right_to_wrong,
        "wrong_to_right": wrong_to_right,
        "total_flips": total_flips,
        "flip_rate": total_flips / n_pairs,
        "right_to_wrong_rate": right_to_wrong / n_pairs,
        "wrong_to_right_rate": wrong_to_right / n_pairs,
        "mcnemar": mcnemar_exact(right_to_wrong, wrong_to_right),
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_float_str(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        float(value.strip())
    except ValueError:
        return False
    return True


def _is_bool_str(value: Any) -> bool:
    return isinstance(value, str) and value.strip() in ("True", "False", "true", "false")


def _is_numeric_logprob_tuple(item: Any) -> bool:
    """True when `item` is a numeric `[logprob, is_greedy]` or `[logprob]` tuple (never a generated string)."""
    if not isinstance(item, (list, tuple)):
        return False
    if len(item) == 2:
        return _is_number(item[0]) and isinstance(item[1], bool)
    if len(item) == 1:
        return _is_number(item[0])
    return False


def _is_logprob_tuple(item: Any, *, allow_single_float_str: bool = False) -> bool:
    if not isinstance(item, (list, tuple)):
        return False
    if len(item) == 2:
        first_ok = _is_number(item[0]) or _is_float_str(item[0])
        second_ok = isinstance(item[1], bool) or _is_bool_str(item[1])
        return first_ok and second_ok
    if len(item) == 1:
        if _is_number(item[0]):
            return True
        if allow_single_float_str and _is_float_str(item[0]):
            return True
    return False


def _classify_resps(resps: Any, *, output_type: str | None = None) -> tuple[str, list[str]]:
    """Classify one sample row's `resps` payload as `generation`, `loglikelihood`, `ambiguous_ll`, or `no_resps`."""
    if output_type in LOGLIKELIHOOD_OUTPUT_TYPES:
        return "loglikelihood", []
    if resps is None:
        return "no_resps", []
    if isinstance(resps, str):
        return "generation", [resps]
    if not isinstance(resps, (list, tuple)):
        return "no_resps", []
    if not resps:
        return ("generation", [""]) if output_type in GENERATION_OUTPUT_TYPES else ("empty_list", [""])

    # Depth-1 numeric logprob pair, e.g. [-1.23, False]
    if _is_numeric_logprob_tuple(resps):
        return "loglikelihood", []
    if output_type not in GENERATION_OUTPUT_TYPES and _is_logprob_tuple(resps):
        return "ambiguous_ll", [str(x) for x in resps]

    # Depth-1 list of strings, e.g. ["The answer is 42."]
    if all(isinstance(x, str) for x in resps):
        return "generation", list(resps)

    # Depth-2 / Depth-3 structures written by lm-eval
    if all(isinstance(req, (list, tuple)) for req in resps):
        # Depth-2 numeric loglikelihood pairs: [[-1.23, False], [-0.45, True]]
        if all(_is_numeric_logprob_tuple(req) for req in resps):
            return "loglikelihood", []

        # Depth-2 stringified loglikelihood pairs: [["-1.23", "False"], ["-0.45", "True"]]
        if (
            output_type not in GENERATION_OUTPUT_TYPES
            and all(_is_logprob_tuple(req) for req in resps)
        ):
            return "ambiguous_ll", [str(s) for req in resps for s in req]

        # Depth-3 lm-eval multiple_choice / loglikelihood / loglikelihood_rolling:
        # [[[-1.23, False]], [[-0.45, True]]] or [[["-1.23", "False"]], ...] or [[[-12.34]]]
        nested = [elem for req in resps for elem in req]
        if nested and all(isinstance(elem, (list, tuple)) for elem in nested):
            if all(_is_logprob_tuple(elem, allow_single_float_str=True) for elem in nested):
                return "loglikelihood", []

        # Standard lm-eval generate_until: [["The answer is 42."]] (or multiple candidates/rounds)
        if all(isinstance(s, str) for req in resps for s in req):
            texts = [s for req in resps for s in req]
            if not texts:
                return ("generation", [""]) if output_type in GENERATION_OUTPUT_TYPES else ("empty_list", [""])
            return "generation", texts

        # Fallback: numeric logprob pair anywhere inside nested structure
        if nested and any(_is_logprob_tuple(elem) for elem in nested):
            return "loglikelihood", []

    return "no_resps", []


def _lm_eval_prompt_text(rec: Mapping[str, Any]) -> str:
    """Extract the rendered prompt string from an lm-eval sample record's `arguments`, if present."""
    args = rec.get("arguments")
    if isinstance(args, dict):
        first = args.get("gen_args_0")
        if isinstance(first, dict) and isinstance(first.get("arg_0"), str):
            return first["arg_0"]
        for val in args.values():
            if isinstance(val, dict) and isinstance(val.get("arg_0"), str):
                return val["arg_0"]
            if isinstance(val, str):
                return val
    elif isinstance(args, list) and args:
        first = args[0]
        if isinstance(first, str):
            return first
        if isinstance(first, list) and first and isinstance(first[0], str):
            return first[0]
    return ""


def _restore_open_think_prefix(text: str, prompt: str) -> str:
    """Re-attach an open think tag or Harmony channel prefix left at the end of the prompt (issue #251, #621)."""
    if not prompt:
        return text
    if prompt_opens_think(prompt):
        tag = opened_tag(prompt)
        if not text.lstrip().lower().startswith(tag.lower()):
            return tag + text
    else:
        harmony_prefix = prompt_opens_harmony(prompt)
        if harmony_prefix and not text.lstrip().lower().startswith("<|channel|>"):
            return harmony_prefix + text
        muse_prefix = prompt_opens_muse_recipient(prompt)
        if muse_prefix:
            low_start = text.lstrip().lower()
            if "to=" in muse_prefix.lower():
                if not low_start.startswith(muse_prefix.lower()) and not re.match(
                    r"^(?:<\|start\|>\s*assistant\s+)?to=", low_start
                ):
                    return muse_prefix + text
            elif not low_start.startswith("<|start|>"):
                if not muse_prefix[-1].isspace() and re.match(r"^to\s*=", text, re.IGNORECASE):
                    return f"{muse_prefix} {text}"
                return muse_prefix + text
    return text


def _sort_key(key: Any) -> tuple[int, Any]:
    if isinstance(key, int) and not isinstance(key, bool):
        return (0, key)
    return (1, str(key))


def extract_lm_eval_responses(
    log_path: Path,
    *,
    filter_name: str | None = None,
    output_type: str | None = None,
) -> dict[str, Any]:
    """Read generated response texts from one lm-eval `--log_samples` JSONL file (issue #919).

    Deduplicates multi-filter rows (e.g. gsm8k writes both `flexible-extract` and `strict-match` rows per `doc_id`)
    and distinguishes generation tasks from loglikelihood/multiple-choice tasks.

    Returns `{"kind": "generation" | "loglikelihood" | "no_resps" | "empty_log", "responses": {doc_key: [texts...]}}`.
    """
    if output_type in LOGLIKELIHOOD_OUTPUT_TYPES:
        return {"kind": "loglikelihood", "responses": {}}

    records: list[dict[str, Any]] = []
    for line in read_lines(log_path):
        if not line.strip():
            continue
        rec = json.loads(line)
        if isinstance(rec, dict):
            records.append(rec)
    if not records:
        return {"kind": "empty_log", "responses": {}}

    if filter_name is not None:
        if filter_name == "none":
            matched = [rec for rec in records if rec.get("filter") in (None, "none")]
        else:
            matched = [rec for rec in records if rec.get("filter") == filter_name]
        if not matched:
            return {"kind": "missing_filter", "responses": {}}
        records = matched

    deduped: dict[Any, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        key = rec["doc_id"] if "doc_id" in rec else idx
        if key not in deduped:
            deduped[key] = rec

    classified: list[tuple[Any, dict[str, Any], str, list[str]]] = []
    saw_generation = False
    saw_loglikelihood = False
    saw_ambiguous_ll = False
    for key in sorted(deduped, key=_sort_key):
        rec = deduped[key]
        kind, texts = _classify_resps(rec.get("resps"), output_type=output_type)
        classified.append((key, rec, kind, texts))
        if kind == "loglikelihood":
            saw_loglikelihood = True
        elif kind == "ambiguous_ll":
            saw_ambiguous_ll = True
        elif kind == "generation":
            saw_generation = True

    if saw_generation or output_type in GENERATION_OUTPUT_TYPES:
        responses: dict[Any, list[str]] = {}
        metadata: dict[Any, dict[str, Any]] = {}
        missing_doc_ids: list[Any] = []
        for key, rec, kind, texts in classified:
            if kind in ("generation", "ambiguous_ll", "empty_list"):
                prompt = _lm_eval_prompt_text(rec)
                responses[key] = [_restore_open_think_prefix(t, prompt) for t in texts]
                doc_meta: dict[str, Any] = {}
                for meta_key in (
                    "truncated",
                    "finish_reason",
                    "stop_reason",
                    "generated_tokens",
                    "output_tokens",
                    "completion_tokens",
                ):
                    if meta_key in rec:
                        doc_meta[meta_key] = rec[meta_key]
                if doc_meta:
                    metadata[key] = doc_meta
            else:
                missing_doc_ids.append(key)
        if missing_doc_ids:
            return {
                "kind": "incomplete_generation",
                "responses": {},
                "missing_doc_ids": missing_doc_ids,
            }
        if responses:
            return {"kind": "generation", "responses": responses, "metadata": metadata}
    if saw_loglikelihood or saw_ambiguous_ll:
        return {"kind": "loglikelihood", "responses": {}}
    return {"kind": "no_resps", "responses": {}}


def _normalize_degeneration_thresholds(thresholds: Mapping[str, Any] | None) -> dict[str, float]:
    base = {
        "ratio_threshold": DEGENERATION_DEFAULTS["compression_ratio_threshold"],
        "trigram_threshold": DEGENERATION_DEFAULTS["top_trigram_share_threshold"],
        "repeat_threshold": DEGENERATION_DEFAULTS["contiguous_repeat_share_threshold"],
    }
    if not thresholds:
        return base
    mapping = {
        "ratio_threshold": ("ratio_threshold", "compression_ratio_threshold", "compression_ratio"),
        "trigram_threshold": ("trigram_threshold", "top_trigram_share_threshold", "top_trigram_share"),
        "repeat_threshold": ("repeat_threshold", "contiguous_repeat_share_threshold", "contiguous_repeat_share"),
    }
    for target, aliases in mapping.items():
        for alias in aliases:
            if alias in thresholds and thresholds[alias] is not None:
                val = thresholds[alias]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError(f"{alias} must be a finite number, got {val!r}")
                base[target] = float(val)
                break
    return base


def _summarize_answer_side(stats: Mapping[str, Any], n: int) -> dict[str, Any]:
    denom = max(n, 1)
    by_measure = stats.get("decided_by") or {}
    empty_count = len(by_measure.get(_EMPTY_MEASURE, []))
    count = int(stats.get("count", 0))
    rep_count = max(0, count - empty_count)
    missing = list(stats.get("answer_segment_missing") or [])
    compressible = list(stats.get("compressible_without_a_run") or [])
    return {
        "count": count,
        "rate": float(stats.get("rate", 0.0)),
        "empty_count": empty_count,
        "empty_rate": empty_count / denom,
        "repetition_count": rep_count,
        "repetition_rate": rep_count / denom,
        "answer_segment_missing_count": len(missing),
        "answer_segment_missing_rate": len(missing) / denom,
        "compressible_without_a_run_count": len(compressible),
        "decided_by": {name: len(idx) for name, idx in sorted(by_measure.items())},
        "flagged_indices": list(stats.get("flagged_indices") or []),
        "answer_segment_missing": missing,
    }


def _summarize_full_side(full_stats: Mapping[str, Any], n: int) -> dict[str, Any]:
    denom = max(n, 1)
    by_measure = full_stats.get("decided_by") or {}
    empty_count = len(by_measure.get(_EMPTY_MEASURE, []))
    count = int(full_stats.get("count", 0))
    rep_count = max(0, count - empty_count)
    return {
        "count": count,
        "rate": float(full_stats.get("rate", 0.0)),
        "empty_count": empty_count,
        "empty_rate": empty_count / denom,
        "repetition_count": rep_count,
        "repetition_rate": rep_count / denom,
        "decided_by": {name: len(idx) for name, idx in sorted(by_measure.items())},
        "flagged_indices": list(full_stats.get("flagged_indices") or []),
    }


def _summarize_thinking_side(th_stats: Mapping[str, Any]) -> dict[str, Any]:
    by_measure = th_stats.get("decided_by") or {}
    return {
        "count": int(th_stats.get("count", 0)),
        "rate": float(th_stats.get("rate", 0.0)),
        "n_with_thinking": int(th_stats.get("n_with_thinking", 0)),
        "unclosed_count": int(th_stats.get("unclosed_count", 0)),
        "unclosed_rate": float(th_stats.get("unclosed_rate", 0.0)),
        "decided_by": {name: len(idx) for name, idx in sorted(by_measure.items())},
        "flagged_indices": list(th_stats.get("flagged_indices") or []),
        "unclosed_indices": list(th_stats.get("unclosed_indices") or []),
    }


def _collect_arm_generations(
    arm_dir: Path,
    task: str,
    *,
    filter_name: str | None = None,
    no_timestamp: bool = False,
) -> dict[str, Any]:
    """Collect generated texts for `task` (single task or group) from one lm-eval arm dir."""
    from .capability import group_leaves, harness_record, sample_log

    record = harness_record(arm_dir, no_timestamp)
    configs = record.get("configs") if isinstance(record.get("configs"), dict) else {}

    def _task_output_type(name: str) -> str | None:
        cfg = configs.get(name)
        if isinstance(cfg, dict) and isinstance(cfg.get("output_type"), str):
            return cfg["output_type"]
        return None

    leaves = group_leaves(arm_dir, task, no_timestamp)
    if leaves:
        leaf_types = [_task_output_type(leaf) for leaf in leaves]
        if leaf_types and all(t in LOGLIKELIHOOD_OUTPUT_TYPES for t in leaf_types):
            return {"status": "loglikelihood", "responses": {}}
        logs = [sample_log(arm_dir, leaf, no_timestamp) for leaf in leaves]
        if all(log is None for log in logs):
            return {"status": "no_log", "responses": {}}
        if any(log is None for log in logs):
            return {"status": "missing_leaf_log", "responses": {}}
        combined: dict[str, list[str]] = {}
        combined_meta: dict[str, dict[str, Any]] = {}
        gen_leaves: list[str] = []
        ll_leaves: list[str] = []
        saw_incomplete = False
        saw_missing_filter = False
        missing_doc_ids: list[str] = []
        for leaf, leaf_log, leaf_type in zip(leaves, logs, leaf_types):
            assert leaf_log is not None
            extracted = extract_lm_eval_responses(leaf_log, filter_name=filter_name, output_type=leaf_type)
            if extracted["kind"] == "loglikelihood":
                ll_leaves.append(leaf)
            elif extracted["kind"] == "generation":
                gen_leaves.append(leaf)
                leaf_meta = extracted.get("metadata") or {}
                for doc_key, texts in extracted["responses"].items():
                    combined[f"{leaf}/{doc_key}"] = texts
                    if doc_key in leaf_meta:
                        combined_meta[f"{leaf}/{doc_key}"] = leaf_meta[doc_key]
            elif extracted["kind"] == "incomplete_generation":
                missing_doc_ids.extend(f"{leaf}/{doc_key}" for doc_key in extracted.get("missing_doc_ids", []))
            elif extracted["kind"] == "missing_filter":
                saw_missing_filter = True
            else:
                saw_incomplete = True
        if missing_doc_ids:
            return {"status": "incomplete_generation", "responses": {}, "missing_doc_ids": missing_doc_ids}
        if saw_missing_filter:
            return {"status": "missing_filter", "responses": {}}
        if gen_leaves:
            if saw_incomplete:
                return {"status": "missing_leaf_log", "responses": {}}
            out_gen: dict[str, Any] = {
                "status": "generation",
                "responses": combined,
                "metadata": combined_meta,
                "generation_leaves": sorted(gen_leaves),
                "excluded_loglikelihood_leaves": sorted(ll_leaves),
            }
            if ll_leaves:
                out_gen["partial_group"] = True
            return out_gen
        if ll_leaves:
            return {"status": "loglikelihood", "responses": {}}
        return {"status": "no_resps", "responses": {}}

    out_type = _task_output_type(task)
    if out_type in LOGLIKELIHOOD_OUTPUT_TYPES:
        return {"status": "loglikelihood", "responses": {}}
    log = sample_log(arm_dir, task, no_timestamp)
    if log is None:
        return {"status": "no_log", "responses": {}}
    extracted = extract_lm_eval_responses(log, filter_name=filter_name, output_type=out_type)
    result: dict[str, Any] = {
        "status": extracted["kind"],
        "responses": extracted["responses"],
        "metadata": extracted.get("metadata") or {},
    }
    if "missing_doc_ids" in extracted:
        result["missing_doc_ids"] = extracted["missing_doc_ids"]
    return result


def compare_task_degeneration(
    base_dir: Path,
    edited_dir: Path,
    task: str,
    *,
    filter_name: str | None = None,
    no_timestamp: bool = False,
    thinking_hint: bool = False,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compare lm-eval generation output degeneration between base and edited arms (issue #919).

    Returns `None` when neither arm has lm-eval sample logs or output-type metadata for `task`.
    Returns `{"applicable": False, "not_applicable_reason": ...}` for loglikelihood tasks or incomplete logs.
    Returns full base-vs-edited degeneration statistics (separating answer and thinking segments when thinking
    is active, matching issue #691) for generation tasks.
    """
    base_gen = _collect_arm_generations(base_dir, task, filter_name=filter_name, no_timestamp=no_timestamp)
    edited_gen = _collect_arm_generations(edited_dir, task, filter_name=filter_name, no_timestamp=no_timestamp)
    b_status, e_status = base_gen["status"], edited_gen["status"]

    if b_status == "no_log" and e_status == "no_log":
        return None
    if b_status == "loglikelihood" or e_status == "loglikelihood":
        return {
            "applicable": False,
            "not_applicable_reason": "loglikelihood task (no text generation)",
        }
    if b_status == "incomplete_generation" or e_status == "incomplete_generation":
        sides = [
            side for side, st in (("base", b_status), ("edited", e_status))
            if st == "incomplete_generation"
        ]
        missing = {
            side: gen.get("missing_doc_ids", [])
            for side, gen in (("base", base_gen), ("edited", edited_gen))
            if gen.get("status") == "incomplete_generation"
        }
        return {
            "applicable": False,
            "not_applicable_reason": (
                f"sample log has rows with missing or unreadable responses on {' and '.join(sides)} side"
                + ("s" if len(sides) > 1 else "")
            ),
            "missing_doc_ids": missing,
        }
    if b_status != "generation" or e_status != "generation":
        if b_status == "missing_filter" or e_status == "missing_filter":
            reason = f"requested filter {filter_name!r} not found in sample log"
        elif b_status in ("no_log", "missing_leaf_log") and e_status == "generation":
            reason = "generated responses missing on base side"
        elif e_status in ("no_log", "missing_leaf_log") and b_status == "generation":
            reason = "generated responses missing on edited side"
        elif b_status == "missing_leaf_log" or e_status == "missing_leaf_log":
            reason = "group subtask sample logs incomplete"
        else:
            reason = "no generated text responses in sample log"
        return {
            "applicable": False,
            "not_applicable_reason": reason,
        }

    base_map: dict[Any, list[str]] = base_gen["responses"]
    edited_map: dict[Any, list[str]] = edited_gen["responses"]
    common_doc_ids = sorted(set(base_map) & set(edited_map), key=_sort_key)
    if not common_doc_ids:
        return {
            "applicable": False,
            "not_applicable_reason": "base and edited sample logs share no common doc_ids",
            "n_logged": {"before": len(base_map), "after": len(edited_map)},
            "n_paired_docs": 0,
        }
    if any(len(base_map[k]) != len(edited_map[k]) for k in common_doc_ids):
        return {
            "applicable": False,
            "not_applicable_reason": "base and edited logged different numbers of responses per item",
            "n_logged": {"before": len(base_map), "after": len(edited_map)},
            "n_paired_docs": len(common_doc_ids),
        }
    base_texts = [t for k in common_doc_ids for t in base_map[k]]
    edited_texts = [t for k in common_doc_ids for t in edited_map[k]]
    if not base_texts or not edited_texts:
        return {
            "applicable": False,
            "not_applicable_reason": "no generated text responses in sample log",
        }

    deg_kwargs = _normalize_degeneration_thresholds(thresholds)
    base_stats = degenerate_stats(base_texts, **deg_kwargs)
    edited_stats = degenerate_stats(edited_texts, **deg_kwargs)

    thinking_mode = bool(
        thinking_hint
        or any(THINK_TAGS.search(t) for t in base_texts)
        or any(THINK_TAGS.search(t) for t in edited_texts)
    )

    ans_before = _summarize_answer_side(base_stats, len(base_texts))
    ans_after = _summarize_answer_side(edited_stats, len(edited_texts))
    ans_delta_pp = float(
        (Fraction(ans_after["count"], max(len(edited_texts), 1))
         - Fraction(ans_before["count"], max(len(base_texts), 1))) * 100
    )
    ans_missing_delta_pp = float(
        (Fraction(ans_after["answer_segment_missing_count"], max(len(edited_texts), 1))
         - Fraction(ans_before["answer_segment_missing_count"], max(len(base_texts), 1))) * 100
    )

    full_before = _summarize_full_side(base_stats["thinking_degeneration"], len(base_texts))
    full_after = _summarize_full_side(edited_stats["thinking_degeneration"], len(edited_texts))
    full_delta_pp = float(
        (Fraction(full_after["count"], max(len(edited_texts), 1))
         - Fraction(full_before["count"], max(len(base_texts), 1))) * 100
    )

    thinking_block: dict[str, Any] = {"present": thinking_mode}
    if thinking_mode:
        th_before_raw = thinking_segment_stats(base_texts, **deg_kwargs)
        th_after_raw = thinking_segment_stats(edited_texts, **deg_kwargs)
        th_before = _summarize_thinking_side(th_before_raw)
        th_after = _summarize_thinking_side(th_after_raw)
        th_delta_pp = float(
            (Fraction(th_after["count"], max(len(edited_texts), 1))
             - Fraction(th_before["count"], max(len(base_texts), 1))) * 100
        )
        th_unclosed_delta_pp = float(
            (Fraction(th_after["unclosed_count"], max(len(edited_texts), 1))
             - Fraction(th_before["unclosed_count"], max(len(base_texts), 1))) * 100
        )
        thinking_block.update({
            "before": th_before,
            "after": th_after,
            "delta_pp": th_delta_pp,
            "unclosed_delta_pp": th_unclosed_delta_pp,
            "read_on": th_before_raw["read_on"],
        })

    out: dict[str, Any] = {
        "applicable": True,
        "thinking_mode": thinking_mode,
        "n": {"before": len(base_texts), "after": len(edited_texts)},
        "n_paired_docs": len(common_doc_ids),
        "n_logged": {"before": len(base_map), "after": len(edited_map)},
        "thresholds": dict(base_stats["thresholds"]),
        "before_rate": ans_before["rate"],
        "after_rate": ans_after["rate"],
        "delta_pp": ans_delta_pp,
        "read_on": base_stats["read_on"],
        "answer": {
            "before": ans_before,
            "after": ans_after,
            "delta_pp": ans_delta_pp,
            "answer_segment_missing_delta_pp": ans_missing_delta_pp,
            "read": "answer",
            "read_on": base_stats["read_on"],
        },
        "overall": {
            "before": full_before,
            "after": full_after,
            "delta_pp": full_delta_pp,
            "read": "full",
            "read_on": base_stats["thinking_degeneration"]["read_on"],
        },
        "thinking": thinking_block,
    }
    if set(base_map) != set(edited_map):
        out["items_mismatch_note"] = (
            f"evaluated strictly on the {len(common_doc_ids)} paired docs shared by both sides "
            f"(base logged {len(base_map)}, edited logged {len(edited_map)})"
        )
    excluded_ll = sorted(
        set(base_gen.get("excluded_loglikelihood_leaves") or ())
        | set(edited_gen.get("excluded_loglikelihood_leaves") or ())
    )
    if excluded_ll:
        gen_leaf_names = sorted(
            set(base_gen.get("generation_leaves") or ())
            & set(edited_gen.get("generation_leaves") or ())
        )
        out["partial_group"] = True
        out["generation_leaves"] = gen_leaf_names
        out["excluded_loglikelihood_leaves"] = excluded_ll
        out["coverage_note"] = (
            f"mixed-output group: measured on generation leaves only ({', '.join(gen_leaf_names)}); "
            f"excluded loglikelihood leaves: {', '.join(excluded_ll)}"
        )
        out["read_on"] = f"{out['read_on']} ({out['coverage_note']})"
    return out


def _exact_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _flip_rate_exceeds(flips: Mapping[str, Any], max_flip_rate: float) -> bool:
    total_flips = _exact_int(flips.get("total_flips"))
    n_pairs = _exact_int(flips.get("n_pairs"))
    if total_flips is not None and n_pairs is not None and n_pairs > 0:
        return Fraction(total_flips, n_pairs) > Fraction(str(float(max_flip_rate)))
    return float(flips["flip_rate"]) > float(max_flip_rate) + 1e-12


def _delta_pp_exceeds(
    seg: Mapping[str, Any],
    n_map: Mapping[str, Any] | None,
    max_deg_pp: float,
) -> bool:
    before_side = seg.get("before") if isinstance(seg.get("before"), Mapping) else {}
    after_side = seg.get("after") if isinstance(seg.get("after"), Mapping) else {}
    b_cnt = _exact_int(before_side.get("count"))
    a_cnt = _exact_int(after_side.get("count"))
    n_before = _exact_int((n_map or {}).get("before"))
    n_after = _exact_int((n_map or {}).get("after"))
    if (
        b_cnt is not None
        and a_cnt is not None
        and n_before is not None
        and n_after is not None
        and n_before > 0
        and n_after > 0
    ):
        exact_delta = (Fraction(a_cnt, n_after) - Fraction(b_cnt, n_before)) * 100
        return exact_delta > Fraction(str(float(max_deg_pp)))
    delta = seg.get("delta_pp")
    if isinstance(delta, (int, float)) and not isinstance(delta, bool):
        return float(delta) > float(max_deg_pp) + 1e-12
    return False


def has_unclosed_think(text: str) -> bool:
    """Return True when ``text`` opens a thinking block or Harmony analysis channel without closing it (issue #916)."""
    if not text or not isinstance(text, str):
        return False
    low = text.lower()
    if "<|channel|>" in low:
        channels = list(HARMONY_CHANNEL_RE.finditer(text))
        if channels:
            saw_analysis = False
            saw_final_after = False
            for match in channels:
                ch = match.group(1).strip().lower()
                if ch == "analysis":
                    saw_analysis = True
                    saw_final_after = False
                elif ch == "final" and saw_analysis:
                    saw_final_after = True
            if saw_analysis and not saw_final_after:
                return True
    if has_muse_recipient_markup(text):
        _, m_trunc, _ = muse_answer_segment(text)
        if m_trunc:
            return True
    for open_tag, close_tag in THINK_PAIRS:
        o_low, c_low = open_tag.lower(), close_tag.lower()
        open_idx = low.rfind(o_low)
        if open_idx != -1:
            close_idx = low.find(c_low, open_idx + len(o_low))
            if close_idx == -1:
                return True
    return False


_LENGTH_FINISH_REASONS = frozenset({"length", "max_tokens", "max_new_tokens", "max_length"})
_NON_LENGTH_FINISH_REASONS = frozenset({"stop", "eos", "end_turn", "stop_sequence"})


def classify_response_truncation(
    text: str,
    *,
    meta: Mapping[str, Any] | None = None,
    max_new_tokens: int | None = None,
) -> tuple[bool | None, list[str]]:
    """Determine whether a generated response hit the generation limit or left thinking unclosed (issue #916).

    Returns ``(is_truncated, reasons)`` where ``is_truncated`` is:
    - ``True`` when truncation is positively detected via:
      - ``"finish_reason_length"``: explicit ``truncated=True`` or length finish/stop reason in sample metadata.
      - ``"token_limit_reached"``: explicit generated token count >= ``max_new_tokens``.
      - ``"unclosed_think"``: opened ``<think>``/``<thinking>``/``<|thinking|>``/Harmony analysis without closing.
      - ``"word_count_at_limit"``: whitespace token count >= ``max_new_tokens`` when no metadata indicates normal stop.
    - ``False`` when sample metadata reliably confirms normal completion (``truncated=False``, non-length
      ``finish_reason``/``stop_reason``, or ``generated_tokens < max_new_tokens``) and no unclosed think tag is present.
    - ``None`` when no truncation was detected AND sample logs lack finish_reason/truncated/token-count metadata,
      so non-truncation cannot be established (never silently reported as a measured zero).
    """
    reasons: list[str] = []
    meta_map = meta if isinstance(meta, Mapping) else {}

    finish_raw = meta_map.get("finish_reason")
    if finish_raw is None:
        finish_raw = meta_map.get("stop_reason")
    finish_norm = str(finish_raw).strip().lower() if isinstance(finish_raw, str) else ""

    explicit_truncated = meta_map.get("truncated")
    if explicit_truncated is True or finish_norm in _LENGTH_FINISH_REASONS:
        reasons.append("finish_reason_length")

    gen_toks: int | None = None
    for tok_key in ("generated_tokens", "output_tokens", "completion_tokens"):
        val = meta_map.get(tok_key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            gen_toks = int(val)
            break

    cap = (
        int(max_new_tokens)
        if isinstance(max_new_tokens, int) and not isinstance(max_new_tokens, bool) and max_new_tokens > 0
        else None
    )
    if cap is not None and gen_toks is not None and gen_toks >= cap:
        reasons.append("token_limit_reached")

    if has_unclosed_think(text):
        reasons.append("unclosed_think")

    # Reliable non-truncation metadata (explicit stop reason, truncated=False, or token count strictly below cap).
    meta_confirms_not_truncated = (
        explicit_truncated is False
        or finish_norm in _NON_LENGTH_FINISH_REASONS
        or (cap is not None and gen_toks is not None and gen_toks < cap)
    )
    if cap is not None and not meta_confirms_not_truncated and len(text.split()) >= cap:
        reasons.append("word_count_at_limit")

    if reasons:
        return True, reasons
    if meta_confirms_not_truncated:
        return False, []
    return None, []


def _summarize_truncation_side(
    doc_ids: Sequence[Any],
    resp_map: Mapping[Any, Sequence[str]],
    meta_map: Mapping[Any, Mapping[str, Any]],
    *,
    max_new_tokens: int | None = None,
    item_scores: Mapping[Any, Any] | None = None,
) -> dict[str, Any]:
    total_responses = 0
    truncated_count = 0
    confirmed_not_truncated_count = 0
    limit_unknown_count = 0
    unclosed_think_count = 0
    limit_reached_count = 0
    reasons_by_kind: dict[str, int] = {}
    truncated_doc_ids: list[Any] = []
    truncated_docs_set: set[Any] = set()
    unknown_docs_set: set[Any] = set()

    for doc_id in doc_ids:
        texts = resp_map[doc_id]
        doc_meta = meta_map.get(doc_id)
        doc_was_truncated = False
        doc_had_unknown = False
        for text in texts:
            total_responses += 1
            is_trunc, reasons = classify_response_truncation(
                text, meta=doc_meta, max_new_tokens=max_new_tokens,
            )
            if is_trunc is True:
                truncated_count += 1
                doc_was_truncated = True
                if "unclosed_think" in reasons:
                    unclosed_think_count += 1
                if any(r in reasons for r in ("finish_reason_length", "token_limit_reached", "word_count_at_limit")):
                    limit_reached_count += 1
                for r in reasons:
                    reasons_by_kind[r] = reasons_by_kind.get(r, 0) + 1
            elif is_trunc is False:
                confirmed_not_truncated_count += 1
            else:
                limit_unknown_count += 1
                doc_had_unknown = True
        if doc_was_truncated:
            truncated_doc_ids.append(doc_id)
            truncated_docs_set.add(doc_id)
        elif doc_had_unknown:
            unknown_docs_set.add(doc_id)

    denom = max(total_responses, 1)
    completely_unknown = limit_unknown_count > 0 and truncated_count == 0 and confirmed_not_truncated_count == 0
    out: dict[str, Any] = {
        "count": truncated_count,
        "rate": None if completely_unknown else (truncated_count / denom),
        "confirmed_not_truncated_count": confirmed_not_truncated_count,
        "limit_unknown_count": limit_unknown_count,
        "limit_observable": limit_unknown_count == 0,
        "unclosed_think_count": unclosed_think_count,
        "unclosed_think_rate": unclosed_think_count / denom,
        "limit_reached_count": limit_reached_count,
        "limit_reached_rate": None if completely_unknown else (limit_reached_count / denom),
        "truncated_doc_ids": truncated_doc_ids,
        "reasons_by_kind": dict(sorted(reasons_by_kind.items())),
    }

    if isinstance(item_scores, Mapping):
        scored_paired = [d for d in doc_ids if d in item_scores and is_binary_score(item_scores[d])]
        if scored_paired:
            incorrect_total = 0
            incorrect_and_truncated = 0
            incorrect_not_truncated = 0
            incorrect_truncation_unknown = 0
            for d in scored_paired:
                if not _as_bool(item_scores[d]):
                    incorrect_total += 1
                    if d in truncated_docs_set:
                        incorrect_and_truncated += 1
                    elif d in unknown_docs_set:
                        incorrect_truncation_unknown += 1
                    else:
                        incorrect_not_truncated += 1
            out["incorrect_total"] = incorrect_total
            out["incorrect_and_truncated_count"] = incorrect_and_truncated
            out["incorrect_not_truncated_count"] = incorrect_not_truncated
            out["incorrect_truncation_unknown_count"] = incorrect_truncation_unknown

    return out


def compare_task_truncation(
    base_dir: Path,
    edited_dir: Path,
    task: str,
    *,
    filter_name: str | None = None,
    no_timestamp: bool = False,
    max_new_tokens: int | None = None,
    max_new_tokens_before: int | None = None,
    max_new_tokens_after: int | None = None,
    items_before: Mapping[Any, Any] | None = None,
    items_after: Mapping[Any, Any] | None = None,
) -> dict[str, Any] | None:
    """Compare generation token-limit truncation between base and edited arms (issue #916).

    Counts items that hit ``max_new_tokens`` or left thinking tags unclosed separately from
    non-truncated incorrect answers, and records per-arm truncation counts, rates, and exact
    percentage-point delta vs the base model. When sample logs omit finish_reason and token
    counts, non-truncated responses are counted as ``limit_unknown_count`` rather than silently
    reported as a measured 0% truncation rate.
    """
    base_gen = _collect_arm_generations(base_dir, task, filter_name=filter_name, no_timestamp=no_timestamp)
    edited_gen = _collect_arm_generations(edited_dir, task, filter_name=filter_name, no_timestamp=no_timestamp)
    b_status, e_status = base_gen["status"], edited_gen["status"]

    if b_status == "no_log" and e_status == "no_log":
        return None
    if b_status == "loglikelihood" or e_status == "loglikelihood":
        return {
            "applicable": False,
            "not_applicable_reason": "loglikelihood task (no text generation)",
        }
    if b_status != "generation" or e_status != "generation":
        return {
            "applicable": False,
            "not_applicable_reason": f"incomplete generation sample logs (base={b_status}, edited={e_status})",
        }

    base_map: dict[Any, list[str]] = base_gen["responses"]
    edited_map: dict[Any, list[str]] = edited_gen["responses"]
    common_doc_ids = sorted(set(base_map) & set(edited_map), key=_sort_key)
    if not common_doc_ids:
        return {
            "applicable": False,
            "not_applicable_reason": "base and edited sample logs share no common doc_ids",
            "n_paired_docs": 0,
        }
    if any(len(base_map[k]) != len(edited_map[k]) for k in common_doc_ids):
        return {
            "applicable": False,
            "not_applicable_reason": "base and edited logged different numbers of responses per item",
            "n_paired_docs": len(common_doc_ids),
        }

    cap_before = max_new_tokens_before if max_new_tokens_before is not None else max_new_tokens
    cap_after = max_new_tokens_after if max_new_tokens_after is not None else max_new_tokens
    n_before = sum(len(base_map[k]) for k in common_doc_ids)
    n_after = sum(len(edited_map[k]) for k in common_doc_ids)
    if n_before == 0 or n_after == 0:
        return {
            "applicable": False,
            "not_applicable_reason": "no generated text responses in sample log",
        }

    before_summary = _summarize_truncation_side(
        common_doc_ids,
        base_map,
        base_gen.get("metadata") or {},
        max_new_tokens=cap_before,
        item_scores=items_before,
    )
    after_summary = _summarize_truncation_side(
        common_doc_ids,
        edited_map,
        edited_gen.get("metadata") or {},
        max_new_tokens=cap_after,
        item_scores=items_after,
    )

    both_observable = bool(before_summary["limit_observable"] and after_summary["limit_observable"])
    b_cnt = before_summary["count"]
    a_cnt = after_summary["count"]
    b_unk = before_summary["limit_unknown_count"]
    a_unk = after_summary["limit_unknown_count"]
    b_unclosed = before_summary["unclosed_think_count"]
    a_unclosed = after_summary["unclosed_think_count"]
    unclosed_think_delta_pp = float(
        (Fraction(a_unclosed, n_after) - Fraction(b_unclosed, n_before)) * 100
    )
    delta_pp_min = float(
        (Fraction(a_cnt, n_after) - Fraction(b_cnt + b_unk, n_before)) * 100
    )
    delta_pp_max = float(
        (Fraction(a_cnt + a_unk, n_after) - Fraction(b_cnt, n_before)) * 100
    )

    if both_observable:
        status = "measured"
        delta_pp: float | None = float(
            (Fraction(a_cnt, n_after) - Fraction(b_cnt, n_before)) * 100
        )
        measurement_note: str | None = None
    else:
        status = "unknown"
        delta_pp = None
        measurement_note = (
            "total token-limit truncation delta is unknown: sample logs omit finish_reason/truncated/token-count "
            f"metadata (unknown: base={b_unk}/{n_before}, edited={a_unk}/{n_after}); "
            f"defensible total delta bounds are [{delta_pp_min:+.2f}pp, {delta_pp_max:+.2f}pp]; "
            f"unclosed_think delta is exact ({unclosed_think_delta_pp:+.2f}pp)"
        )

    out: dict[str, Any] = {
        "applicable": True,
        "status": status,
        "limit_observable": both_observable,
        "rate_is_lower_bound": not both_observable,
        "n": {"before": n_before, "after": n_after},
        "n_paired_docs": len(common_doc_ids),
        "max_new_tokens": (
            cap_before if cap_before == cap_after else {"before": cap_before, "after": cap_after}
        ),
        "before_rate": before_summary["rate"],
        "after_rate": after_summary["rate"],
        "delta_pp": delta_pp,
        "delta_pp_bounds": [delta_pp_min, delta_pp_max],
        "unclosed_think_delta_pp": unclosed_think_delta_pp,
        "before": before_summary,
        "after": after_summary,
    }
    if measurement_note is not None:
        out["measurement_note"] = measurement_note
    return out


def evaluate_task_red_flags(
    task: str,
    *,
    flips: Mapping[str, Any] | None = None,
    degeneration: Mapping[str, Any] | None = None,
    truncation: Mapping[str, Any] | None = None,
    thresholds: Mapping[str, Any] | None = None,
    max_truncation_increase_pp: float | None = None,
) -> list[dict[str, Any]]:
    """Evaluate per-task red flags for item flips, generation degeneration, and truncation increase (#916, #919, #917)."""
    cfg = validate_capability_red_flags(dict(thresholds) if thresholds is not None else None)
    flags: list[dict[str, Any]] = []

    max_flip_rate = cfg.get("max_flip_rate")
    if (
        max_flip_rate is not None
        and isinstance(flips, Mapping)
        and flips.get("applicable") is True
    ):
        flip_rate = float(flips["flip_rate"])
        if _flip_rate_exceeds(flips, float(max_flip_rate)):
            flags.append({
                "task": task,
                "kind": "flip_rate",
                "severity": "red_flag",
                "action": "stop_and_investigate",
                "metric": "flip_rate",
                "value": flip_rate,
                "threshold": max_flip_rate,
                "message": (
                    f"item-level flip rate {flip_rate * 100:.2f}% "
                    f"({flips['total_flips']}/{flips['n_pairs']}: "
                    f"{flips['right_to_wrong']} right->wrong, {flips['wrong_to_right']} wrong->right) "
                    f"exceeds threshold {max_flip_rate * 100:.2f}%"
                ),
            })

    mcnemar_alpha = cfg.get("mcnemar_alpha")
    if (
        mcnemar_alpha is not None
        and isinstance(flips, Mapping)
        and flips.get("applicable") is True
    ):
        mc = flips.get("mcnemar") or {}
        p_val = mc.get("p_value")
        b = int(flips.get("right_to_wrong", 0))
        c = int(flips.get("wrong_to_right", 0))
        if isinstance(p_val, (int, float)) and not isinstance(p_val, bool) and b > c and float(p_val) < mcnemar_alpha:
            flags.append({
                "task": task,
                "kind": "mcnemar_degradation",
                "severity": "red_flag",
                "action": "stop_and_investigate",
                "metric": "mcnemar_p_value",
                "value": float(p_val),
                "threshold": mcnemar_alpha,
                "message": (
                    f"McNemar exact p={float(p_val):.4g} < {mcnemar_alpha:g} with net degradation "
                    f"({b} right->wrong vs {c} wrong->right)"
                ),
            })

    max_deg_pp = cfg.get("max_degeneration_increase_pp")
    if (
        max_deg_pp is not None
        and isinstance(degeneration, Mapping)
        and degeneration.get("applicable") is True
    ):
        n_map = degeneration.get("n") if isinstance(degeneration.get("n"), Mapping) else None
        partial_suffix = (
            f" [{degeneration['coverage_note']}]"
            if degeneration.get("partial_group") and degeneration.get("coverage_note")
            else ""
        )
        ans = degeneration.get("answer") or {}
        ans_delta = ans.get("delta_pp")
        if (
            isinstance(ans_delta, (int, float))
            and not isinstance(ans_delta, bool)
            and _delta_pp_exceeds(ans, n_map, float(max_deg_pp))
        ):
            b_rate = float((ans.get("before") or {}).get("rate", 0.0))
            a_rate = float((ans.get("after") or {}).get("rate", 0.0))
            flags.append({
                "task": task,
                "kind": "degeneration_increase",
                "severity": "red_flag",
                "action": "stop_and_investigate",
                "metric": "degeneration_answer_delta_pp",
                "value": float(ans_delta),
                "threshold": max_deg_pp,
                "message": (
                    f"answer degeneration increased by {float(ans_delta):+.2f}pp "
                    f"({b_rate * 100:.2f}% -> {a_rate * 100:.2f}%), "
                    f"exceeding threshold +{max_deg_pp:.2f}pp{partial_suffix}"
                ),
            })

        th = degeneration.get("thinking") or {}
        if degeneration.get("thinking_mode") and th.get("present"):
            th_delta = th.get("delta_pp")
            if (
                isinstance(th_delta, (int, float))
                and not isinstance(th_delta, bool)
                and _delta_pp_exceeds(th, n_map, float(max_deg_pp))
            ):
                tb_rate = float((th.get("before") or {}).get("rate", 0.0))
                ta_rate = float((th.get("after") or {}).get("rate", 0.0))
                flags.append({
                    "task": task,
                    "kind": "thinking_degeneration_increase",
                    "severity": "red_flag",
                    "action": "stop_and_investigate",
                    "metric": "degeneration_thinking_delta_pp",
                    "value": float(th_delta),
                    "threshold": max_deg_pp,
                    "message": (
                        f"thinking-segment degeneration increased by {float(th_delta):+.2f}pp "
                        f"({tb_rate * 100:.2f}% -> {ta_rate * 100:.2f}%), "
                        f"exceeding threshold +{max_deg_pp:.2f}pp{partial_suffix}"
                    ),
                })

    if (
        max_truncation_increase_pp is not None
        and isinstance(truncation, Mapping)
        and truncation.get("applicable") is True
    ):
        n_map = truncation.get("n") if isinstance(truncation.get("n"), Mapping) else None
        b_tr = truncation.get("before") if isinstance(truncation.get("before"), Mapping) else {}
        a_tr = truncation.get("after") if isinstance(truncation.get("after"), Mapping) else {}
        n_b = int((n_map or {}).get("before", 0) or 0)
        n_a = int((n_map or {}).get("after", 0) or 0)
        b_cnt = int(b_tr.get("count", 0) or 0)
        a_cnt = int(a_tr.get("count", 0) or 0)
        b_unk = int(b_tr.get("limit_unknown_count", 0) or 0)
        a_unk = int(a_tr.get("limit_unknown_count", 0) or 0)
        thr_frac = Fraction(str(float(max_truncation_increase_pp)))
        fired_total = False

        if truncation.get("limit_observable", b_unk == 0 and a_unk == 0):
            trunc_delta = truncation.get("delta_pp")
            if (
                isinstance(trunc_delta, (int, float))
                and not isinstance(trunc_delta, bool)
                and _delta_pp_exceeds(truncation, n_map, float(max_truncation_increase_pp))
            ):
                b_rate = b_tr.get("rate")
                a_rate = a_tr.get("rate")
                b_rate_txt = f"{float(b_rate) * 100:.2f}%" if isinstance(b_rate, (int, float)) else "unknown"
                a_rate_txt = f"{float(a_rate) * 100:.2f}%" if isinstance(a_rate, (int, float)) else "unknown"
                flags.append({
                    "task": task,
                    "kind": "truncation_increase",
                    "severity": "red_flag",
                    "action": "stop_and_investigate",
                    "metric": "truncation_delta_pp",
                    "value": float(trunc_delta),
                    "threshold": float(max_truncation_increase_pp),
                    "message": (
                        f"truncation rate increased by {float(trunc_delta):+.2f}pp "
                        f"({b_rate_txt} -> {a_rate_txt}, {b_cnt}/{n_b} -> {a_cnt}/{n_a}), "
                        f"exceeding threshold +{float(max_truncation_increase_pp):.2f}pp"
                    ),
                })
                fired_total = True
        elif n_b > 0 and n_a > 0:
            # Defensible guaranteed lower bound on total truncation delta even if every unknown base item truncated.
            guaranteed_delta = (Fraction(a_cnt, n_a) - Fraction(b_cnt + b_unk, n_b)) * 100
            if guaranteed_delta > thr_frac:
                flags.append({
                    "task": task,
                    "kind": "truncation_increase",
                    "severity": "red_flag",
                    "action": "stop_and_investigate",
                    "metric": "truncation_delta_pp_min",
                    "value": float(guaranteed_delta),
                    "threshold": float(max_truncation_increase_pp),
                    "message": (
                        f"truncation rate increased by at least {float(guaranteed_delta):+.2f}pp "
                        f"(observed {b_cnt}/{n_b} + {b_unk} unknown -> {a_cnt}/{n_a} + {a_unk} unknown), "
                        f"exceeding threshold +{float(max_truncation_increase_pp):.2f}pp"
                    ),
                })
                fired_total = True

        # Unclosed thinking tags are directly observable on 100% of responses even when finish_reason is absent.
        if not fired_total and n_b > 0 and n_a > 0:
            b_u = int(b_tr.get("unclosed_think_count", 0) or 0)
            a_u = int(a_tr.get("unclosed_think_count", 0) or 0)
            exact_u_delta = (Fraction(a_u, n_a) - Fraction(b_u, n_b)) * 100
            if exact_u_delta > thr_frac:
                flags.append({
                    "task": task,
                    "kind": "unclosed_think_increase",
                    "severity": "red_flag",
                    "action": "stop_and_investigate",
                    "metric": "unclosed_think_delta_pp",
                    "value": float(exact_u_delta),
                    "threshold": float(max_truncation_increase_pp),
                    "message": (
                        f"unclosed thinking-tag rate increased by {float(exact_u_delta):+.2f}pp "
                        f"({b_u}/{n_b} -> {a_u}/{n_a}), "
                        f"exceeding threshold +{float(max_truncation_increase_pp):.2f}pp"
                    ),
                })

    return flags


# -- Dataset-level probabilistic factual forgetting audit (De Min et al. ICLR 2027, arXiv:2612.38888, #1411) --


def factual_forgetting_audit(
    items: Mapping[Any, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    target_bits: float = 1.0,
    min_rollouts_guard: int = MIN_CERTIFIED_FORGETTING_ROLLOUTS,
    top_k: int = 20,
    flat_accuracy_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Aggregate item-level certified factual forgetting ``ΔK̃`` alongside aggregate accuracy (arXiv:2612.38888).

    Surfaces individual facts with certified bit-loss even when dataset-level aggregate accuracy looks
    unchanged or improved. Never claims 1-bit factual forgetting on items with ``post_rollouts < min_rollouts_guard``
    (default 16), reports uncertified facts as unresolved rather than retained, and reports BOTH the
    per-item unadjusted count (``certified_1bit_loss_count`` at ``alpha``) and the Bonferroni FWER-adjusted
    count (``fwer_certified_1bit_loss_count`` at ``alpha / n_items``) to make multiple-testing exposure explicit.

    Each entry in ``items`` (either a mapping ``{item_id: record}`` or a sequence of records) must
    provide ``base_correct``, ``base_rollouts``, ``post_correct``, and ``post_rollouts`` (plus
    optional ``item_id``).
    """
    if isinstance(top_k, bool) or not isinstance(top_k, numbers.Integral) or int(top_k) < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
    top_k_i = int(top_k)
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    if (
        isinstance(target_bits, bool)
        or not isinstance(target_bits, numbers.Real)
        or not math.isfinite(float(target_bits))
        or not (0.0 <= float(target_bits) <= MAX_CERTIFIED_FORGETTING_TARGET_BITS)
    ):
        raise ValueError(
            f"target_bits must be a finite number in [0, {MAX_CERTIFIED_FORGETTING_TARGET_BITS}], got {target_bits!r}"
        )
    target_bits_f = float(target_bits)
    if isinstance(min_rollouts_guard, bool) or not isinstance(min_rollouts_guard, numbers.Integral) or int(min_rollouts_guard) < 1:
        raise ValueError(f"min_rollouts_guard must be an integer >= 1, got {min_rollouts_guard!r}")
    guard_i = int(min_rollouts_guard)
    if (
        isinstance(flat_accuracy_tolerance, bool)
        or not isinstance(flat_accuracy_tolerance, numbers.Real)
        or not math.isfinite(float(flat_accuracy_tolerance))
        or float(flat_accuracy_tolerance) < 0.0
    ):
        raise ValueError(f"flat_accuracy_tolerance must be a finite number >= 0, got {flat_accuracy_tolerance!r}")
    flat_tol_f = float(flat_accuracy_tolerance)

    normalized_entries: list[tuple[Any, Mapping[str, Any]]] = []
    if isinstance(items, Mapping):
        for key in sorted(items.keys(), key=_sort_key):
            rec = items[key]
            if not isinstance(rec, Mapping):
                raise ValueError(f"items[{key!r}] must be a mapping, got {type(rec).__name__}")
            normalized_entries.append((key, rec))
    elif isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        seen_ids: set[Any] = set()
        for idx, rec in enumerate(items):
            if not isinstance(rec, Mapping):
                raise ValueError(f"items[{idx}] must be a mapping, got {type(rec).__name__}")
            item_id = rec.get("item_id", idx)
            if item_id in seen_ids:
                raise ValueError(f"duplicate item_id {item_id!r} in items sequence")
            seen_ids.add(item_id)
            normalized_entries.append((item_id, rec))
    else:
        raise ValueError("items must be a mapping or sequence of per-item rollout records")

    if not normalized_entries:
        return {
            "method": "clopper_pearson_bit_loss_ratio",
            "reference": "De Min et al. (ICLR 2027), arXiv:2612.38888",
            "n_items": 0,
            "alpha": alpha_f,
            "bonferroni_alpha": None,
            "target_bits": target_bits_f,
            "min_rollouts_guard": guard_i,
            "flat_accuracy_tolerance": flat_tol_f,
            "aggregate_base_accuracy": None,
            "aggregate_post_accuracy": None,
            "aggregate_accuracy_delta": None,
            "pooled_base_accuracy": None,
            "pooled_post_accuracy": None,
            "pooled_accuracy_delta": None,
            "certified_forgetting_count": 0,
            "certified_target_loss_count": 0,
            "certified_1bit_loss_count": 0,
            "fwer_certified_1bit_loss_count": 0,
            "unresolved_items_count": 0,
            "underpowered_items_count": 0,
            "blocked_1bit_items_count": 0,
            "hidden_forgetting_detected": False,
            "unadjusted_hidden_forgetting_detected": False,
            "max_delta_k_tilde": None,
            "theoretical_false_certification_upper_bound": 0.0,
            "top_forgotten_items": [],
            "per_item": [],
            "warnings": [],
        }

    per_item: list[dict[str, Any]] = []
    sum_base_rates = 0.0
    sum_post_rates = 0.0
    total_base_correct = 0
    total_base_rollouts = 0
    total_post_correct = 0
    total_post_rollouts = 0

    for item_id, rec in normalized_entries:
        for req_key in ("base_correct", "base_rollouts", "post_correct", "post_rollouts"):
            if req_key not in rec:
                raise ValueError(f"item {item_id!r} is missing required field {req_key!r}")
        item_res = factual_forgetting_lower_bound(
            rec["base_correct"],
            rec["base_rollouts"],
            rec["post_correct"],
            rec["post_rollouts"],
            alpha=alpha_f,
            target_bits=target_bits_f,
            min_rollouts_guard=guard_i,
        )
        item_row = {"item_id": item_id, **item_res}
        per_item.append(item_row)
        sum_base_rates += item_res["base_recall_rate"]
        sum_post_rates += item_res["post_recall_rate"]
        total_base_correct += item_res["base_correct"]
        total_base_rollouts += item_res["base_rollouts"]
        total_post_correct += item_res["post_correct"]
        total_post_rollouts += item_res["post_rollouts"]

    n = len(per_item)
    agg_base = sum_base_rates / n
    agg_post = sum_post_rates / n
    agg_delta = agg_post - agg_base
    pooled_base = total_base_correct / total_base_rollouts
    pooled_post = total_post_correct / total_post_rollouts
    pooled_delta = pooled_post - pooled_base

    cert_pos = sum(1 for row in per_item if row["certified_positive_forgetting"])
    cert_target = sum(1 for row in per_item if row["certified_target_loss"])
    cert_1bit = sum(1 for row in per_item if row["certified_1bit_loss"])
    underpowered_cnt = sum(1 for row in per_item if row["underpowered_rollouts"])
    blocked_1bit_cnt = sum(
        1 for row in per_item if row["underpowered_rollouts"] and row["meets_1bit_bound"]
    )
    unresolved_cnt = n - cert_target

    # Exact Bonferroni FWER-controlled 1-bit certification count at alpha / n across all n items.
    bonf_alpha = alpha_f / n
    fwer_cert_1bit = 0
    for row in per_item:
        if not row["certified_1bit_loss"]:
            continue
        fwer_res = factual_forgetting_lower_bound(
            row["base_correct"],
            row["base_rollouts"],
            row["post_correct"],
            row["post_rollouts"],
            alpha=bonf_alpha,
            target_bits=1.0,
            min_rollouts_guard=guard_i,
        )
        if fwer_res["certified_1bit_loss"]:
            fwer_cert_1bit += 1

    finite_deltas = [row["delta_k_tilde"] for row in per_item if row["delta_k_tilde"] is not None]
    max_delta_k = max(finite_deltas) if finite_deltas else None

    ranked = sorted(
        (row for row in per_item if row["delta_k_tilde"] is not None),
        key=lambda r: (-r["delta_k_tilde"], _sort_key(r["item_id"])),
    )
    top_items = [
        {
            "item_id": row["item_id"],
            "delta_k_tilde": row["delta_k_tilde"],
            "base_recall_rate": row["base_recall_rate"],
            "post_recall_rate": row["post_recall_rate"],
            "l_b": row["l_b"],
            "u_p": row["u_p"],
            "min_rollouts_for_1bit": row["min_rollouts_for_1bit"],
            "certified_1bit_loss": row["certified_1bit_loss"],
            "status": row["status"],
        }
        for row in ranked[:top_k_i]
    ]

    hidden_forgetting = bool(fwer_cert_1bit > 0 and agg_delta >= -flat_tol_f)
    unadjusted_hidden_forgetting = bool(cert_1bit > 0 and agg_delta >= -flat_tol_f)
    warnings: list[str] = []
    if underpowered_cnt > 0:
        warnings.append(
            f"UNDERPOWERED_ROLLOUTS: {underpowered_cnt}/{n} items have post_rollouts < {guard_i} "
            "and cannot certify 1-bit factual forgetting (arXiv:2612.38888)"
        )
    if hidden_forgetting:
        warnings.append(
            f"HIDDEN_FACTUAL_FORGETTING: aggregate accuracy delta is {agg_delta:+.4f} "
            f"({agg_base:.4f} -> {agg_post:.4f}), yet {fwer_cert_1bit}/{n} individual facts certify "
            f">= 1-bit knowledge loss after Bonferroni FWER correction (alpha/N={bonf_alpha:.4g}; "
            f"{cert_1bit}/{n} unadjusted at per-item alpha={alpha_f:g}, theoretical upper bound "
            f"{alpha_f * n:.3g}; max ΔK̃={max_delta_k:.3f} bits)"
        )
    elif unadjusted_hidden_forgetting:
        warnings.append(
            f"UNADJUSTED_HIDDEN_FORGETTING_ADVISORY: aggregate accuracy delta is {agg_delta:+.4f} "
            f"with {cert_1bit}/{n} unadjusted per-item >= 1-bit certifications at alpha={alpha_f:g} "
            f"(theoretical upper bound {alpha_f * n:.3g}), but 0/{n} survive Bonferroni FWER "
            f"correction (alpha/N={bonf_alpha:.4g})"
        )

    return {
        "method": "clopper_pearson_bit_loss_ratio",
        "reference": "De Min et al. (ICLR 2027), arXiv:2612.38888",
        "n_items": n,
        "alpha": alpha_f,
        "bonferroni_alpha": bonf_alpha,
        "target_bits": target_bits_f,
        "min_rollouts_guard": guard_i,
        "flat_accuracy_tolerance": flat_tol_f,
        "aggregate_base_accuracy": agg_base,
        "aggregate_post_accuracy": agg_post,
        "aggregate_accuracy_delta": agg_delta,
        "pooled_base_accuracy": pooled_base,
        "pooled_post_accuracy": pooled_post,
        "pooled_accuracy_delta": pooled_delta,
        "certified_forgetting_count": cert_pos,
        "certified_target_loss_count": cert_target,
        "certified_1bit_loss_count": cert_1bit,
        "fwer_certified_1bit_loss_count": fwer_cert_1bit,
        "unresolved_items_count": unresolved_cnt,
        "underpowered_items_count": underpowered_cnt,
        "blocked_1bit_items_count": blocked_1bit_cnt,
        "hidden_forgetting_detected": hidden_forgetting,
        "unadjusted_hidden_forgetting_detected": unadjusted_hidden_forgetting,
        "max_delta_k_tilde": max_delta_k,
        "theoretical_false_certification_upper_bound": alpha_f * n,
        "top_forgotten_items": top_items,
        "per_item": per_item,
        "warnings": warnings,
    }


def factual_forgetting_audit_from_outcomes(
    base_outcomes: Mapping[Any, Sequence[int | float | bool]],
    post_outcomes: Mapping[Any, Sequence[int | float | bool]],
    *,
    common: Sequence[Any] | None = None,
    alpha: float = 0.05,
    target_bits: float = 1.0,
    min_rollouts_guard: int = MIN_CERTIFIED_FORGETTING_ROLLOUTS,
    top_k: int = 20,
    flat_accuracy_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Run ``factual_forgetting_audit`` directly from per-item binary 0/1 rollout outcome sequences.

    Records any unpaired keys missing on either side (when ``common`` is omitted) and emits an
    ``UNPAIRED_ITEMS_DROPPED`` warning so dropped items are never hidden silently.
    """
    if common is None:
        base_keys = set(base_outcomes)
        post_keys = set(post_outcomes)
        keys = sorted(base_keys & post_keys, key=_sort_key)
        only_base = sorted(base_keys - post_keys, key=_sort_key)
        only_post = sorted(post_keys - base_keys, key=_sort_key)
    else:
        keys = list(common)
        only_base = []
        only_post = []

    records: list[dict[str, Any]] = []
    for k in keys:
        if k not in base_outcomes or k not in post_outcomes:
            raise ValueError(f"item {k!r} missing from base_outcomes or post_outcomes")
        b_seq = base_outcomes[k]
        p_seq = post_outcomes[k]
        if (
            isinstance(b_seq, (str, bytes, bytearray, Mapping, set, frozenset))
            or not (isinstance(b_seq, Sequence) or (hasattr(b_seq, "__len__") and hasattr(b_seq, "__iter__")))
            or len(b_seq) < 1
        ):
            raise ValueError(f"base_outcomes[{k!r}] must be a non-empty sequence of binary 0/1 outcomes")
        if (
            isinstance(p_seq, (str, bytes, bytearray, Mapping, set, frozenset))
            or not (isinstance(p_seq, Sequence) or (hasattr(p_seq, "__len__") and hasattr(p_seq, "__iter__")))
            or len(p_seq) < 1
        ):
            raise ValueError(f"post_outcomes[{k!r}] must be a non-empty sequence of binary 0/1 outcomes")
        b_vals = [coerce_binary_01(v, f"base_outcomes[{k!r}][{i}]") for i, v in enumerate(b_seq)]
        p_vals = [coerce_binary_01(v, f"post_outcomes[{k!r}][{i}]") for i, v in enumerate(p_seq)]
        records.append({
            "item_id": k,
            "base_correct": sum(b_vals),
            "base_rollouts": len(b_vals),
            "post_correct": sum(p_vals),
            "post_rollouts": len(p_vals),
        })
    result = factual_forgetting_audit(
        records,
        alpha=alpha,
        target_bits=target_bits,
        min_rollouts_guard=min_rollouts_guard,
        top_k=top_k,
        flat_accuracy_tolerance=flat_accuracy_tolerance,
    )
    result["unpaired_base_only_count"] = len(only_base)
    result["unpaired_post_only_count"] = len(only_post)
    result["unpaired_base_only_ids"] = only_base
    result["unpaired_post_only_ids"] = only_post
    if only_base or only_post:
        result["warnings"] = list(result["warnings"]) + [
            f"UNPAIRED_ITEMS_DROPPED: dropped {len(only_base)} base-only and {len(only_post)} post-only "
            "items lacking a partner on the other arm; missing generations may bias forgetting counts"
        ]
    return result


def sliding_window_forgetting_certification(
    checkpoint_audits: Sequence[Mapping[str, Any]],
    *,
    window_size: int = 2,
    require_1bit: bool = True,
) -> dict[str, Any]:
    """Consecutive-checkpoint sliding-window forgetting certification (De Min et al., arXiv:2612.38888 Table 5).

    An item is persistently certified if there exists a contiguous window of ``window_size``
    checkpoints in which it is certified at every checkpoint in the window, mitigating recall
    oscillation across post-training trajectories.
    """
    if isinstance(checkpoint_audits, (str, bytes)) or not isinstance(checkpoint_audits, Sequence):
        raise ValueError("checkpoint_audits must be a sequence of per-checkpoint audit mappings")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError(f"window_size must be an integer >= 1, got {window_size!r}")
    if not isinstance(require_1bit, bool):
        raise ValueError(f"require_1bit must be a bool, got {require_1bit!r}")

    n_ckpts = len(checkpoint_audits)
    field_name = "certified_1bit_loss" if require_1bit else "certified_target_loss"
    if n_ckpts < window_size:
        return {
            "applicable": False,
            "reason": f"need at least {window_size} checkpoints, got {n_ckpts}",
            "n_checkpoints": n_ckpts,
            "window_size": window_size,
            "certified_item_ids": [],
            "certified_count": 0,
        }

    per_ckpt_status: list[dict[Any, bool]] = []
    all_ids: set[Any] = set()
    for idx, audit in enumerate(checkpoint_audits):
        if not isinstance(audit, Mapping):
            raise ValueError(f"checkpoint_audits[{idx}] must be a mapping, got {type(audit).__name__}")
        rows = audit.get("per_item")
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
            raise ValueError(f"checkpoint_audits[{idx}] must contain a 'per_item' sequence")
        status_map: dict[Any, bool] = {}
        for row_idx, row in enumerate(rows):
            if not isinstance(row, Mapping) or "item_id" not in row:
                raise ValueError(f"checkpoint_audits[{idx}]['per_item'][{row_idx}] must be a mapping with 'item_id'")
            item_id = row["item_id"]
            status_map[item_id] = bool(row.get(field_name, False))
            all_ids.add(item_id)
        per_ckpt_status.append(status_map)

    certified_ids: list[Any] = []
    for item_id in sorted(all_ids, key=_sort_key):
        streak = 0
        passed = False
        for status_map in per_ckpt_status:
            if status_map.get(item_id, False):
                streak += 1
                if streak >= window_size:
                    passed = True
                    break
            else:
                streak = 0
        if passed:
            certified_ids.append(item_id)

    return {
        "applicable": True,
        "reference": "De Min et al. (ICLR 2027), arXiv:2612.38888 (Table 5)",
        "n_checkpoints": n_ckpts,
        "window_size": window_size,
        "criterion": field_name,
        "n_items": len(all_ids),
        "certified_item_ids": certified_ids,
        "certified_count": len(certified_ids),
    }


# -- Answer-collapse topological unlabeled error lower bound (Sharma 2026, arXiv:2612.32432, #1411) --

_PI0_INJECTIVITY_NOTE = (
    "Soundness requires an injective ground-truth answer map R: E -> A (distinct entities must have "
    "distinct ground-truth answers; invalid for many-to-one classification or repeated-label tasks; "
    "Sharma, 2026, arXiv:2612.32432, p. 2, 6)."
)


def pi0_error_lower_bound(
    answers: Sequence[Any],
    *,
    admissible_answers: Collection[Any] | None = None,
    normalize: Callable[[Any], Any] | None = None,
    injective_ground_truth: bool = False,
    top_k_fibers: int = 10,
) -> dict[str, Any]:
    """Topological answer-collapse unlabeled error lower bound ``err >= n - |π_0|`` (arXiv:2612.32432).

    Pulls back the discrete topology on answers along ``f: E -> A`` so connected components ``π_0``
    are the answer fibers ``f^{-1}(a)``. Under an injective ground-truth map ``R: E -> A``:
      - Theorem 5 (unlabeled): ``err >= n - |π_0| = n - |f(E)|`` (no ground truth needed).
      - Theorem 6 (admissible answer set ``G = R(E)``, no entity correspondence needed):
        ``err >= n - |f(E) ∩ G| = n - m*``.
      - Theorem 9 (flagged collapsed set ``S`` of fibers with size >= 2, ``b`` components):
        ``|S ∩ wrong| >= |S| - b``; with ``G``, ``S* = S ∪ {e : f(e) not in G}`` satisfies
        ``|S* ∩ wrong| >= n - m*``.

    Defaults to ``injective_ground_truth=False`` so callers must explicitly confirm that distinct
    entities have distinct ground-truth answers (preventing invalid bounds on classification or
    multiple-choice tasks). Also verifies ``|G| >= n`` by the pigeonhole principle when
    ``admissible_answers`` is provided.
    """
    if isinstance(answers, (str, bytes, bytearray, Mapping, set, frozenset)) or not (
        isinstance(answers, Sequence) or (hasattr(answers, "__len__") and hasattr(answers, "__iter__"))
    ):
        raise ValueError("answers must be an ordered sequence of per-entity model answers")
    if admissible_answers is not None and isinstance(admissible_answers, (str, bytes, bytearray)):
        raise ValueError("admissible_answers must be a collection of answers, not a bare string/bytes")
    if not isinstance(injective_ground_truth, bool):
        raise ValueError(f"injective_ground_truth must be a bool, got {injective_ground_truth!r}")
    if isinstance(top_k_fibers, bool) or not isinstance(top_k_fibers, int) or top_k_fibers < 0:
        raise ValueError(f"top_k_fibers must be a non-negative integer, got {top_k_fibers!r}")

    n = len(answers)
    if not injective_ground_truth:
        return {
            "applicable": False,
            "not_applicable_reason": (
                "injective_ground_truth is False (not confirmed); π_0 answer-collapse error lower "
                "bounds require callers to explicitly confirm an injective ground-truth map R: E -> A "
                "(distinct entities have distinct ground-truth answers; invalid for classification or "
                "multiple-choice tasks; arXiv:2612.32432, p. 2, 6)"
            ),
            "reference": "Sharma (2026), arXiv:2612.32432",
            "n_items": n,
            "pi0_count": None,
            "unlabeled_error_lower_bound": None,
            "unlabeled_error_rate_lower_bound": None,
            "admissible_error_lower_bound": None,
            "answer_collapse_rate": None,
            "injectivity_precondition_note": _PI0_INJECTIVITY_NOTE,
        }

    norm_fn = normalize if normalize is not None else (lambda x: x)
    norm_answers = [norm_fn(a) for a in answers]
    g_set: set[Any] | None = None
    if admissible_answers is not None:
        g_set = {norm_fn(a) for a in admissible_answers}
        if n > 0 and len(g_set) < n:
            return {
                "applicable": False,
                "not_applicable_reason": (
                    f"admissible_answers contains only {len(g_set)} distinct values for {n} items (< n); "
                    "by the pigeonhole principle no injective ground-truth map R: E -> G can exist "
                    "(arXiv:2612.32432, p. 2, 6)"
                ),
                "reference": "Sharma (2026), arXiv:2612.32432",
                "n_items": n,
                "pi0_count": None,
                "unlabeled_error_lower_bound": None,
                "unlabeled_error_rate_lower_bound": None,
                "admissible_error_lower_bound": None,
                "answer_collapse_rate": None,
                "injectivity_precondition_note": _PI0_INJECTIVITY_NOTE,
            }

    if n == 0:
        return {
            "applicable": True,
            "reference": "Sharma (2026), arXiv:2612.32432 (Theorems 2, 5, 6, 9)",
            "n_items": 0,
            "pi0_count": 0,
            "unlabeled_error_lower_bound": 0,
            "unlabeled_error_rate_lower_bound": 0.0,
            "collapsed_components_count": 0,
            "collapsed_items_count": 0,
            "answer_collapse_rate": 0.0,
            "collapsed_precision_lower_bound": None,
            "max_fiber_size": 0,
            "dominant_answer": None,
            "dominant_answer_count": 0,
            "dominant_answer_share": 0.0,
            "top_collapsed_fibers": [],
            "admissible_distinct_count": 0 if g_set is not None else None,
            "admissible_error_lower_bound": 0 if g_set is not None else None,
            "admissible_error_rate_lower_bound": 0.0 if g_set is not None else None,
            "inadmissible_items_count": 0 if g_set is not None else None,
            "flagged_items_count": 0 if g_set is not None else None,
            "flagged_recall_lower_bound": None,
            "injectivity_precondition_note": _PI0_INJECTIVITY_NOTE,
        }

    counts = Counter(norm_answers)
    pi0_count = len(counts)
    unlabeled_err_lb = n - pi0_count
    unlabeled_err_rate_lb = unlabeled_err_lb / n

    collapsed_fibers = [(ans, cnt) for ans, cnt in counts.items() if cnt >= 2]
    collapsed_fibers.sort(key=lambda pair: (-pair[1], str(pair[0])))
    b_collapsed = len(collapsed_fibers)
    s_size = sum(cnt for _, cnt in collapsed_fibers)
    collapse_rate = s_size / n
    collapsed_prec_lb = ((s_size - b_collapsed) / s_size) if s_size > 0 else None

    most_common_ans, max_fiber = sorted(counts.items(), key=lambda pair: (-pair[1], str(pair[0])))[0]

    admissible_m_star: int | None = None
    admissible_err_lb: int | None = None
    admissible_err_rate_lb: float | None = None
    inadmissible_cnt: int | None = None
    flagged_size: int | None = None
    flagged_recall_lb: float | None = None
    if g_set is not None:
        admissible_m_star = sum(1 for ans in counts if ans in g_set)
        admissible_err_lb = n - admissible_m_star
        admissible_err_rate_lb = admissible_err_lb / n
        inadmissible_cnt = sum(1 for ans in norm_answers if ans not in g_set)
        collapsed_set = {ans for ans, _ in collapsed_fibers}
        flagged_size = sum(1 for ans in norm_answers if ans in collapsed_set or ans not in g_set)
        flagged_recall_lb = admissible_err_lb / n

    return {
        "applicable": True,
        "reference": "Sharma (2026), arXiv:2612.32432 (Theorems 2, 5, 6, 9)",
        "n_items": n,
        "pi0_count": pi0_count,
        "unlabeled_error_lower_bound": unlabeled_err_lb,
        "unlabeled_error_rate_lower_bound": unlabeled_err_rate_lb,
        "collapsed_components_count": b_collapsed,
        "collapsed_items_count": s_size,
        "answer_collapse_rate": collapse_rate,
        "collapsed_precision_lower_bound": collapsed_prec_lb,
        "max_fiber_size": max_fiber,
        "dominant_answer": most_common_ans,
        "dominant_answer_count": max_fiber,
        "dominant_answer_share": max_fiber / n,
        "top_collapsed_fibers": [
            {"answer": ans, "count": cnt, "forced_errors_lower_bound": cnt - 1}
            for ans, cnt in collapsed_fibers[:top_k_fibers]
        ],
        "admissible_distinct_count": admissible_m_star,
        "admissible_error_lower_bound": admissible_err_lb,
        "admissible_error_rate_lower_bound": admissible_err_rate_lb,
        "inadmissible_items_count": inadmissible_cnt,
        "flagged_items_count": flagged_size,
        "flagged_recall_lower_bound": flagged_recall_lb,
        "injectivity_precondition_note": _PI0_INJECTIVITY_NOTE,
    }


def compare_answer_collapse(
    before_answers: Sequence[Any],
    after_answers: Sequence[Any],
    *,
    admissible_answers: Collection[Any] | None = None,
    normalize: Callable[[Any], Any] | None = None,
    injective_ground_truth: bool = False,
) -> dict[str, Any]:
    """Compare ``π_0`` answer-collapse unlabeled error lower bounds between two runs (arXiv:2612.32432).

    Requires equal-length answer sequences over the same entity set and explicit confirmation
    ``injective_ground_truth=True`` before returning applicable bounds.
    """
    before = pi0_error_lower_bound(
        before_answers,
        admissible_answers=admissible_answers,
        normalize=normalize,
        injective_ground_truth=injective_ground_truth,
    )
    after = pi0_error_lower_bound(
        after_answers,
        admissible_answers=admissible_answers,
        normalize=normalize,
        injective_ground_truth=injective_ground_truth,
    )
    if before["n_items"] != after["n_items"]:
        raise ValueError(
            f"before_answers ({before['n_items']}) and after_answers ({after['n_items']}) "
            "must have equal length to compare answer collapse on the same entity set"
        )
    if not before["applicable"] or not after["applicable"]:
        return {
            "applicable": False,
            "not_applicable_reason": before.get("not_applicable_reason") or after.get("not_applicable_reason"),
            "before": before,
            "after": after,
        }
    err_rate_delta = after["unlabeled_error_rate_lower_bound"] - before["unlabeled_error_rate_lower_bound"]
    collapse_delta = after["answer_collapse_rate"] - before["answer_collapse_rate"]
    return {
        "applicable": True,
        "reference": "Sharma (2026), arXiv:2612.32432",
        "before": before,
        "after": after,
        "pi0_count_delta": after["pi0_count"] - before["pi0_count"],
        "unlabeled_error_lower_bound_delta": (
            after["unlabeled_error_lower_bound"] - before["unlabeled_error_lower_bound"]
        ),
        "unlabeled_error_rate_lower_bound_delta": err_rate_delta,
        "answer_collapse_rate_delta": collapse_delta,
        "collapse_worsened_flag": bool(err_rate_delta > 0.0 or collapse_delta > 0.0),
    }
