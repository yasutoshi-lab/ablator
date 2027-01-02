"""Pre-evaluation measurability screening on the base model (issue #923).

Before running or gating on capability benchmarks, verifies whether each task and
thinking-on generation are actually measurable on the base model:

1. **Chance-floor check (床の判定)**: Determines whether a base model's task score
   is statistically distinguishable from the chance floor (or minimum usable
   generation baseline). Unmeasurable-floor tasks retain their measured scores
   and deltas in the record while being marked ``exclude_from_gate=True`` so they
   are excluded from pass/fail gate judgment (composable with issue #917).
2. **Think-on stability probe (思考オンの安定性の確認)**: Runs a small deterministic
   probe on the base model with thinking enabled and measures:
   - ``paired_think_tag_rate``: valid paired thinking tags or Harmony analysis+final
   - ``completion_rate``: outputs finishing within ``max_new_tokens``
   - ``degeneration_rate``: degenerate outputs detected via ``degenerate.py``
   When stability falls below threshold, thinking-on evaluation is marked
   unmeasurable and skipped for BOTH base and edited arms with full provenance.
3. **Context-length pre-filter (文脈長による選別)**: Resolves model/profile
   context length (explicit flag > issue #922 ``eval_profile`` > local
   ``config.json``) and filters out tasks whose required context length exceeds
   it BEFORE launching ``lm-eval``.
4. **Auxiliary floor-free metrics (床のない補助の指標)**: Supports perplexity /
   bits-per-byte tasks (e.g. ``wikitext``, ``lambada_openai``) marked
   ``auxiliary=True`` and ``exclude_from_gate=True`` so they supplement low-floor
   models without acting as a primary pass/fail criterion.
"""

from __future__ import annotations

import copy
import fnmatch
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import MEASURABILITY_DEFAULTS, degeneration as degeneration_config, parse_gen_kwargs
from ..environment import _iter_config_blocks
from ..eval_profile import read_local_model_config
from .decode import (
    HARMONY_CHANNEL_RE,
    HARMONY_STOP_RE,
    MUSE_RECIPIENT_RE,
    MUSE_STOP_RE,
    THINK_PAIRS,
    decode_generations,
    harmony_answer_segment,
    has_muse_recipient_markup,
    muse_answer_segment,
)
from .degenerate import degenerate_stats
from .stats import Z95, mean_se, wilson

MEASURABILITY_SCHEMA_VERSION = 1

AUXILIARY_GATE_NOTE = (
    "Auxiliary floor-free metric (perplexity / bits-per-byte); excluded from pass/fail gate because "
    "perplexity can miss generation degradation (issue #923)."
)

# Built-in exact task -> choice count mapping (chance floor = 1 / choice_count).
DEFAULT_TASK_CHOICE_COUNTS: dict[str, int] = {
    # 2-choice (chance floor = 0.50)
    "winogrande": 2,
    "piqa": 2,
    "boolq": 2,
    "copa": 2,
    "rte": 2,
    "mrpc": 2,
    "qqp": 2,
    "sst2": 2,
    "cola": 2,
    "wic": 2,
    "wsc": 2,
    "wnli": 2,
    # 3-choice (chance floor = 1/3)
    "mnli": 3,
    "snli": 3,
    "xnli": 3,
    "anli": 3,
    "cb": 3,
    # 4-choice (chance floor = 0.25)
    "mmlu": 4,
    "global_mmlu": 4,
    "hellaswag": 4,
    "arc_challenge": 4,
    "arc_easy": 4,
    "gpqa_diamond_zeroshot": 4,
    "gpqa_diamond": 4,
    "gpqa_diamond_cot_zeroshot": 4,
    "gpqa_diamond_generative_n_shot": 4,
    "gpqa_main_zeroshot": 4,
    "gpqa_extended_zeroshot": 4,
    "leaderboard_gpqa_diamond": 4,
    "leaderboard_gpqa_main": 4,
    "leaderboard_gpqa_extended": 4,
    "logiqa": 4,
    "logiqa2": 4,
    "openbookqa": 4,
    "sciq": 4,
    "race": 4,
    "medmcqa": 4,
    "medqa_4options": 4,
    # 5-choice (chance floor = 0.20)
    "commonsense_qa": 5,
    "csqa": 5,
    # 10-choice (chance floor = 0.10)
    "mmlu_pro": 10,
    "leaderboard_mmlu_pro": 10,
    "mmmu_pro": 10,
}

# Prefix-based choice counts, checked in order (most specific prefixes first).
DEFAULT_TASK_PREFIX_CHOICE_COUNTS: tuple[tuple[str, int], ...] = (
    ("leaderboard_mmlu_pro", 10),
    ("mmlu_pro", 10),
    ("global_mmlu", 4),
    ("mmlu_", 4),
    ("leaderboard_gpqa", 4),
    ("gpqa_", 4),
    ("logiqa", 4),
)

# Generation / verifiable / exact-match tasks with 0.0 theoretical chance floor.
DEFAULT_ZERO_FLOOR_TASKS: frozenset[str] = frozenset({
    "gsm8k",
    "gsm8k_cot",
    "gsm8k_cot_zeroshot",
    "gsm8k_cot_llama",
    "ifeval",
    "leaderboard_ifeval",
    "ifbench",
    "minerva_math",
    "hendrycks_math",
    "leaderboard_math_hard",
    "math_500",
    "aime",
    "aime24",
    "aime25",
    "humaneval",
    "humaneval_plus",
    "mbpp",
    "mbpp_plus",
    "scicode",
    "aa_lcr",
    "terminal_bench",
    "bfcl",
    "tau2_bench",
    "livecodebench",
})

DEFAULT_ZERO_FLOOR_PREFIXES: tuple[str, ...] = (
    "gsm8k",
    "ifeval",
    "leaderboard_ifeval",
    "minerva_math",
    "hendrycks_math",
    "leaderboard_math",
    "humaneval",
    "mbpp",
    "ruler",
    "ifbench",
    "scicode",
    "aa_lcr",
    "terminal_bench",
)

# Auxiliary floor-free language-modeling tasks (perplexity / bits-per-byte).
DEFAULT_FLOOR_FREE_TASKS: frozenset[str] = frozenset({
    "wikitext",
    "lambada_openai",
    "lambada_standard",
    "lambada",
    "c4",
    "pile",
    "pile_10k",
    "ptb",
})

DEFAULT_FLOOR_FREE_PREFIXES: tuple[str, ...] = (
    "wikitext",
    "lambada",
    "pile_",
)

FLOOR_FREE_METRIC_TOKENS: tuple[str, ...] = (
    "perplexity",
    "word_perplexity",
    "byte_perplexity",
    "bits_per_byte",
    "bpb",
    "ppl",
)

# Built-in required context lengths (tokens) for known long-context benchmarks without explicit length suffixes.
DEFAULT_TASK_CONTEXT_LENGTHS: dict[str, int] = {
    "aa_lcr": 115000,
    "ruler": 131072,
    "infinitebench": 131072,
    "longbench_v2": 131072,
    "babilong": 131072,
    "nolima": 32768,
}

# Known exact integer context lengths accepted as standalone suffix tokens on any benchmark name.
_POWER_OF_TWO_CONTEXT_TOKENS: frozenset[int] = frozenset({
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
    2097152,
})

_LONG_CONTEXT_PREFIXES: frozenset[str] = frozenset({
    "ruler",
    "niah",
    "needle",
    "longbench",
    "infinitebench",
    "babilong",
    "scrolls",
    "helmet",
    "nolima",
    "ctx",
    "context",
    "len",
    "longctx",
    "longcontext",
    "mrcr",
    "lcr",
})

# Built-in deterministic prompt set for think-on stability probing on the base model.
DEFAULT_THINKING_PROBE_PROMPTS: tuple[str, ...] = (
    "A store sells notebooks for $3 each and pens for $2 each. If Maya buys 4 notebooks and 5 pens and pays "
    "with a $30 bill, how much change does she receive? Give the final dollar amount.",
    "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer Yes or "
    "No and explain briefly.",
    "Sort the following numbers from smallest to largest and state the median: 19, 4, 27, 11, 8.",
    "A train travels at 60 km/h for 1.5 hours and then at 80 km/h for 0.5 hours. What is the total distance "
    "traveled in kilometers?",
    "Write a concise Python function named is_even(n) that returns True if integer n is even and False otherwise.",
    "Which fraction is larger: 3/7 or 5/11? State the larger fraction clearly.",
    "Three friends (Alice, Bob, Carol) stand in a line. Alice is not last. Bob is immediately behind Carol. "
    "Who is first in line?",
    "Explain in one concise sentence why liquid water expands when it freezes into ice.",
)

_THINK_TAG_RE = re.compile(
    "|".join(
        re.escape(tag)
        for pair in THINK_PAIRS
        for tag in pair
    ),
    re.IGNORECASE,
)
_THINK_OPEN_MAP: dict[str, tuple[str, str]] = {o.lower(): (o, c) for o, c in THINK_PAIRS}
_THINK_CLOSE_MAP: dict[str, tuple[str, str]] = {c.lower(): (o, c) for o, c in THINK_PAIRS}


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _norm_task(task: str) -> str:
    return str(task).strip().lower()


def _is_task_pattern(name: str) -> bool:
    return any(ch in name for ch in "*?[")


def _matches_any_task(task: str, specs: Sequence[str]) -> bool:
    return any(
        task == spec or (_is_task_pattern(spec) and fnmatch.fnmatchcase(task, spec))
        for spec in specs
    )


def parse_task_list(
    raw: str | Sequence[str] | None,
    *,
    flag_name: str = "--tasks",
    allow_empty: bool = False,
) -> list[str]:
    """Parse a comma-separated string or sequence of task names, preserving order and deduplicating."""
    if raw is None:
        if allow_empty:
            return []
        raise ValueError(f"{flag_name} must name at least one task (issue #923)")
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",")]
    else:
        items = [str(part).strip() for part in raw]
    out: list[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    if not out and not allow_empty:
        raise ValueError(f"{flag_name} must name at least one non-empty task (issue #923)")
    return out


def resolve_auxiliary_tasks(
    requested_auxiliary: str | Sequence[str] | None = None,
    *,
    include_auxiliary: bool = False,
    config_defaults: Sequence[str] | None = None,
) -> list[str]:
    """Resolve auxiliary floor-free task names from CLI flags and config defaults."""
    if requested_auxiliary is not None:
        return parse_task_list(requested_auxiliary, flag_name="--auxiliary-tasks", allow_empty=False)
    if not include_auxiliary:
        return []
    defaults = (
        list(config_defaults)
        if config_defaults is not None
        else list(MEASURABILITY_DEFAULTS["auxiliary_tasks"])
    )
    return parse_task_list(defaults, flag_name="capability.measurability.auxiliary_tasks", allow_empty=True)


# ---------------------------------------------------------------------------
# 1. Chance-floor measurability check
# ---------------------------------------------------------------------------


def _metric_is_floor_free(score_key: str | None) -> bool:
    if not score_key:
        return False
    low = str(score_key).lower()
    return any(tok in low for tok in FLOOR_FREE_METRIC_TOKENS)


def resolve_task_chance_floor(
    task: str,
    *,
    floor_overrides: Mapping[str, float | None] | None = None,
    score_key: str | None = None,
    auxiliary: bool = False,
) -> dict[str, Any]:
    """Resolve the chance floor for ``task`` from config overrides or built-in metadata.

    Returns a dict with ``chance_floor`` (float in ``[0, 1]`` or ``None``),
    ``choice_count`` (int or ``None``), ``floor_source``, and ``floor_free`` (bool).
    """
    norm = _norm_task(task)
    if floor_overrides:
        override_lookup = {_norm_task(k): v for k, v in floor_overrides.items()}
        if norm in override_lookup:
            val = override_lookup[norm]
            if val is None:
                return {
                    "chance_floor": None,
                    "choice_count": None,
                    "floor_source": "config_override_floor_free",
                    "floor_free": True,
                }
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(
                    f"chance floor override for {task!r} must be a finite number in [0, 1] or None, got {val!r} "
                    "(issue #923)"
                )
            return {
                "chance_floor": float(val),
                "choice_count": None,
                "floor_source": "config_override",
                "floor_free": False,
            }

    if auxiliary or _metric_is_floor_free(score_key):
        return {
            "chance_floor": None,
            "choice_count": None,
            "floor_source": "floor_free",
            "floor_free": True,
        }

    if norm in DEFAULT_FLOOR_FREE_TASKS or any(norm.startswith(p) for p in DEFAULT_FLOOR_FREE_PREFIXES):
        return {
            "chance_floor": None,
            "choice_count": None,
            "floor_source": "floor_free",
            "floor_free": True,
        }

    if norm in DEFAULT_TASK_CHOICE_COUNTS:
        k = DEFAULT_TASK_CHOICE_COUNTS[norm]
        return {
            "chance_floor": 1.0 / k,
            "choice_count": k,
            "floor_source": "choice_count",
            "floor_free": False,
        }

    for prefix, k in DEFAULT_TASK_PREFIX_CHOICE_COUNTS:
        if norm.startswith(prefix):
            return {
                "chance_floor": 1.0 / k,
                "choice_count": k,
                "floor_source": "choice_count",
                "floor_free": False,
            }

    if norm in DEFAULT_ZERO_FLOOR_TASKS or any(norm.startswith(p) for p in DEFAULT_ZERO_FLOOR_PREFIXES):
        return {
            "chance_floor": 0.0,
            "choice_count": None,
            "floor_source": "generation_zero_floor",
            "floor_free": False,
        }

    return {
        "chance_floor": None,
        "choice_count": None,
        "floor_source": "unknown",
        "floor_free": False,
    }


def _extract_item_values(item_scores: Mapping[Any, Any] | Sequence[Any] | None) -> list[float] | None:
    if item_scores is None:
        return None
    raw_vals = list(item_scores.values()) if isinstance(item_scores, Mapping) else list(item_scores)
    if not raw_vals:
        return None
    out: list[float] = []
    for v in raw_vals:
        if isinstance(v, bool):
            out.append(1.0 if v else 0.0)
        elif _is_finite_number(v):
            out.append(float(v))
        else:
            return None
    return out


def _is_binary_values(values: Sequence[float]) -> bool:
    return all(v in (0.0, 1.0) for v in values)


def check_task_chance_floor(
    task: str,
    base_score: float | None,
    *,
    stderr: float | None = None,
    n_items: int | None = None,
    item_scores: Mapping[Any, Any] | Sequence[Any] | None = None,
    score_key: str | None = None,
    floor_overrides: Mapping[str, float | None] | None = None,
    ci_z: float = Z95,
    fallback_floor_margin: float = 0.03,
    min_generation_score: float = 0.05,
    auxiliary: bool = False,
) -> dict[str, Any]:
    """Evaluate whether a base model's score on ``task`` is distinguishable from its chance floor.

    CI precedence:
    1. Per-item binary scores (or explicit ``n_items`` on a proportion): Wilson CI (from ``stats.wilson``).
    2. Per-item continuous scores (n >= 2): normal CI using ``stats.mean_se``.
    3. Aggregate ``(base_score, stderr)`` with ``stderr > 0``: normal CI ``score ± ci_z * stderr`` clamped to ``[0, 1]``.
    4. Neither per-item counts nor positive stderr: conservative point-margin check against
       ``effective_floor + fallback_floor_margin``.

    Unmeasurable tasks retain their measured score while carrying ``exclude_from_gate=True``.
    """
    if not _is_finite_number(ci_z) or float(ci_z) <= 0.0:
        raise ValueError(f"ci_z must be a positive finite number, got {ci_z!r} (issue #923)")
    if not _is_finite_number(fallback_floor_margin) or not (0.0 <= float(fallback_floor_margin) <= 1.0):
        raise ValueError(
            f"fallback_floor_margin must be in [0, 1], got {fallback_floor_margin!r} (issue #923)"
        )
    if not _is_finite_number(min_generation_score) or not (0.0 <= float(min_generation_score) <= 1.0):
        raise ValueError(
            f"min_generation_score must be in [0, 1], got {min_generation_score!r} (issue #923)"
        )
    if n_items is not None and not _is_positive_int(n_items):
        raise ValueError(f"n_items must be a positive integer or None, got {n_items!r} (issue #923)")

    z = float(ci_z)
    margin = float(fallback_floor_margin)
    gen_floor = float(min_generation_score)
    floor_info = resolve_task_chance_floor(
        task, floor_overrides=floor_overrides, score_key=score_key, auxiliary=auxiliary,
    )
    score_val = float(base_score) if _is_finite_number(base_score) else None
    se_val = float(stderr) if _is_finite_number(stderr) else None
    item_vals = _extract_item_values(item_scores)
    effective_n = len(item_vals) if item_vals is not None else n_items

    base_entry: dict[str, Any] = {
        "task": task,
        "status": "measurable",
        "measurable": True,
        "category": None,
        "exclude_from_gate": False,
        "auxiliary": bool(auxiliary),
        "reason": None,
        "base_score": score_val,
        "score_key": score_key,
        "chance_floor": floor_info["chance_floor"],
        "effective_floor": None,
        "choice_count": floor_info["choice_count"],
        "floor_source": floor_info["floor_source"],
        "floor_checked": True,
        "ci_method": None,
        "ci_95": None,
        "ci_z": z,
        "n_items": effective_n,
        "stderr": se_val,
        "headroom_above_floor": None,
    }

    if score_val is None:
        return {
            **base_entry,
            "status": "unmeasurable",
            "measurable": False,
            "category": "missing_score",
            "exclude_from_gate": True,
            "auxiliary": bool(auxiliary),
            "reason": f"task {task!r} has no finite base-model score to assess measurability (issue #923)",
        }

    if auxiliary:
        return {
            **base_entry,
            "status": "auxiliary",
            "measurable": True,
            "category": "auxiliary",
            "exclude_from_gate": True,
            "auxiliary": True,
            "reason": AUXILIARY_GATE_NOTE,
        }

    if floor_info["floor_free"]:
        return {
            **base_entry,
            "status": "measurable",
            "measurable": True,
            "category": None,
            "exclude_from_gate": False,
            "reason": None,
        }

    chance_floor = floor_info["chance_floor"]
    if chance_floor is None:
        return {
            **base_entry,
            "status": "measurable",
            "measurable": True,
            "category": None,
            "exclude_from_gate": False,
            "reason": (
                f"no chance floor configured for task {task!r}; set capability.measurability.chance_floors.{task} "
                "to enable floor screening"
            ),
        }

    use_generation_floor = floor_info["floor_source"] == "generation_zero_floor"
    effective_floor = gen_floor if use_generation_floor else chance_floor
    base_entry["effective_floor"] = effective_floor
    base_entry["headroom_above_floor"] = round(score_val - effective_floor, 6)

    ci_pair: tuple[float, float] | None = None
    ci_method: str | None = None

    if item_vals is not None and _is_binary_values(item_vals):
        n = len(item_vals)
        k = sum(1 for v in item_vals if v != 0.0)
        item_mean = k / n
        if abs(item_mean - score_val) <= 0.02:
            ci_pair = wilson(k, n, z=z)
            ci_method = "wilson_ci"
            base_entry["n_items"] = n
        elif se_val is not None and se_val > 0.0:
            ci_pair = (max(0.0, score_val - z * se_val), min(1.0, score_val + z * se_val))
            ci_method = "normal_stderr_ci"
    elif item_vals is not None and len(item_vals) >= 2:
        se_items = mean_se(item_vals)
        if se_items > 0.0:
            ci_pair = (max(0.0, score_val - z * se_items), min(1.0, score_val + z * se_items))
            ci_method = "item_mean_normal_ci"
            base_entry["n_items"] = len(item_vals)
    elif n_items is not None and 0.0 <= score_val <= 1.0:
        k = max(0, min(n_items, round(score_val * n_items)))
        ci_pair = wilson(k, n_items, z=z)
        ci_method = "wilson_ci"

    if ci_pair is None and se_val is not None and se_val > 0.0:
        ci_pair = (max(0.0, score_val - z * se_val), min(1.0, score_val + z * se_val))
        ci_method = "normal_stderr_ci"

    if ci_pair is None:
        ci_method = "point_margin_fallback"

    base_entry["ci_method"] = ci_method
    base_entry["ci_95"] = [round(ci_pair[0], 6), round(ci_pair[1], 6)] if ci_pair is not None else None

    floor_label = (
        f"chance floor {chance_floor * 100:.2f}% ({floor_info['choice_count']}-choice)"
        if floor_info["choice_count"] is not None
        else (
            f"minimum usable generation floor {effective_floor * 100:.2f}% (0% chance floor)"
            if use_generation_floor
            else f"chance floor {effective_floor * 100:.2f}%"
        )
    )

    if ci_pair is not None:
        ci_low, ci_high = ci_pair
        at_floor = (score_val <= effective_floor) or (ci_low <= effective_floor)
        if at_floor:
            if score_val <= effective_floor:
                reason = (
                    f"base score {score_val * 100:.2f}% is at or below {floor_label} "
                    f"({ci_method} [{ci_low * 100:.2f}%, {ci_high * 100:.2f}%]; issue #923)"
                )
            else:
                reason = (
                    f"base score {score_val * 100:.2f}% ({ci_method} [{ci_low * 100:.2f}%, {ci_high * 100:.2f}%]) "
                    f"is not statistically distinguishable from {floor_label} (issue #923)"
                )
            return {
                **base_entry,
                "status": "unmeasurable",
                "measurable": False,
                "category": "floor",
                "exclude_from_gate": True,
                "reason": reason,
            }
    else:
        threshold = effective_floor + margin
        if score_val <= threshold:
            reason = (
                f"base score {score_val * 100:.2f}% does not clear {floor_label} + "
                f"{margin * 100:.2f}pp fallback margin ({threshold * 100:.2f}%) with no stderr or item count "
                "(issue #923)"
            )
            return {
                **base_entry,
                "status": "unmeasurable",
                "measurable": False,
                "category": "floor",
                "exclude_from_gate": True,
                "reason": reason,
            }

    return base_entry


def evaluate_base_scores(
    base_results: Mapping[str, Any],
    tasks: Sequence[str],
    *,
    base_dir: Path | None = None,
    auxiliary_tasks: Sequence[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
    no_timestamp: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run chance-floor measurability checks across all requested/expanded tasks on base-arm results."""
    from .capability import HARNESS_FIELDS, _primary_score, _score_key, per_item_scores, primary_stderr

    mcfg = {**copy.deepcopy(MEASURABILITY_DEFAULTS), **dict(cfg or {})}
    raw_aux = list(auxiliary_tasks or ())
    scores_map = base_results.get("scores") if isinstance(base_results.get("scores"), Mapping) else {}

    # Expand pattern tasks (e.g. `mmlu_*`) against scored keys, keeping literal requested tasks too.
    target_tasks: list[str] = []
    for req in tasks:
        if _is_task_pattern(req):
            matched = sorted(k for k in scores_map if fnmatch.fnmatchcase(k, req))
            for m in matched:
                if m not in target_tasks:
                    target_tasks.append(m)
            if not matched and req not in target_tasks:
                target_tasks.append(req)
        elif req not in target_tasks:
            target_tasks.append(req)

    # Expand auxiliary task patterns (e.g. `wikitext*`) against scored keys so every matched
    # auxiliary task is explicitly marked auxiliary=True and excluded from the pass/fail gate.
    aux_set: set[str] = set()
    for aux in raw_aux:
        if _is_task_pattern(aux):
            matched = sorted(k for k in scores_map if fnmatch.fnmatchcase(k, aux))
            for m in matched:
                aux_set.add(m)
                if m not in target_tasks:
                    target_tasks.append(m)
            if not matched:
                aux_set.add(aux)
                if aux not in target_tasks:
                    target_tasks.append(aux)
        else:
            aux_set.add(aux)
            if aux not in target_tasks:
                target_tasks.append(aux)

    out: dict[str, dict[str, Any]] = {}
    for task in target_tasks:
        row = scores_map.get(task)
        entry = row if isinstance(row, Mapping) else {}
        score = _primary_score(dict(entry)) if entry else None
        key = _score_key(dict(entry)) if entry else None
        _, se = primary_stderr(dict(entry)) if entry else (None, None)
        item_scores: dict[Any, Any] | None = None
        if base_dir is not None and entry:
            field, filt = HARNESS_FIELDS.get(task, (None, None))
            if key and not key.startswith("report metric "):
                metric_name, sep, filter_str = key.partition(",")
                if metric_name:
                    if sep:
                        field = metric_name
                        filt = filter_str or None
                    elif task not in HARNESS_FIELDS or metric_name != field:
                        field = metric_name
                        filt = None
            loaded_items = per_item_scores(base_dir, task, field, filt, no_timestamp)
            if loaded_items:
                item_scores = loaded_items
        is_aux = task in aux_set or _matches_any_task(task, raw_aux)
        out[task] = check_task_chance_floor(
            task,
            score,
            stderr=se,
            item_scores=item_scores,
            score_key=key,
            floor_overrides=mcfg.get("chance_floors"),
            ci_z=mcfg["ci_z"],
            fallback_floor_margin=mcfg["fallback_floor_margin"],
            min_generation_score=mcfg["min_generation_score"],
            auxiliary=is_aux,
        )
    return out


# ---------------------------------------------------------------------------
# 2. Think-on stability probe
# ---------------------------------------------------------------------------


@dataclass
class ThinkingProbeSample:
    """Single output from the base-model think-on stability probe."""

    prompt: str
    text: str
    completed: bool | None = None
    tokens_generated: int | None = None
    finish_reason: str | None = None


def _coerce_probe_sample(item: Any, prompt: str) -> ThinkingProbeSample:
    if isinstance(item, ThinkingProbeSample):
        return item
    if isinstance(item, Mapping):
        if "text" not in item:
            raise ValueError(f"thinking probe sample mapping is missing 'text': {item!r} (issue #923)")
        return ThinkingProbeSample(
            prompt=str(item.get("prompt", prompt)),
            text=str(item["text"]),
            completed=item.get("completed") if isinstance(item.get("completed"), bool) else None,
            tokens_generated=(
                int(item["tokens_generated"])
                if isinstance(item.get("tokens_generated"), int)
                and not isinstance(item.get("tokens_generated"), bool)
                else None
            ),
            finish_reason=str(item["finish_reason"]) if item.get("finish_reason") is not None else None,
        )
    if isinstance(item, str):
        return ThinkingProbeSample(prompt=prompt, text=item)
    raise ValueError(
        f"thinking probe generator returned unsupported item type {type(item).__name__}; "
        "expected ThinkingProbeSample, mapping, or str (issue #923)"
    )


def has_paired_think_tags(text: str) -> bool:
    """Return True when ``text`` contains valid paired thinking tags or Harmony analysis+final channels.

    Supported formats (aligned with ``evaluate/decode.py``):
    - ``<think>...</think>``
    - ``<thinking>...</thinking>``
    - ``<|thinking|>...<|/thinking|>``
    - Harmony ``<|channel|>analysis<|message|>...<|channel|>final<|message|>...``

    Requires non-empty reasoning content inside the thinking block (so empty think-off stubs like
    ``<think>\\n\\n</think>`` do not pass as valid thinking) and rejects unclosed, nested, or
    mismatched tags.
    """
    if not text or not isinstance(text, str):
        return False

    if "<|channel|>" in text.lower():
        channels = list(HARMONY_CHANNEL_RE.finditer(text))
        if not channels:
            return False
        saw_nonempty_analysis = False
        saw_final_after_analysis = False
        for match in channels:
            chan_name = match.group(1).lower()
            body_start = match.end()
            stop = HARMONY_STOP_RE.search(text, body_start)
            body_end = stop.start() if stop is not None else len(text)
            body = text[body_start:body_end]
            # Strip Harmony structural control markers when checking for non-empty content.
            cleaned = re.sub(r"<\|(?:end|return|start|call|constrain)\|>", "", body, flags=re.IGNORECASE).strip()
            if chan_name == "analysis" and cleaned:
                saw_nonempty_analysis = True
            elif chan_name == "final" and saw_nonempty_analysis:
                saw_final_after_analysis = True
        if not saw_final_after_analysis or channels[-1].group(1).lower() != "final":
            return False
        answer, truncated, _ = harmony_answer_segment(text)
        return (not truncated) and bool(answer)

    if has_muse_recipient_markup(text):
        segments = list(MUSE_RECIPIENT_RE.finditer(text))
        if not segments:
            return False
        saw_nonempty_reasoning = False
        saw_user_after_reasoning = False
        for match in segments:
            recipient = match.group(1).lower()
            stop = MUSE_STOP_RE.search(text, match.end())
            body_end = stop.start() if stop is not None else len(text)
            cleaned = MUSE_STOP_RE.sub("", text[match.end():body_end]).strip()
            if recipient in ("self", "commentary") and cleaned:
                saw_nonempty_reasoning = True
            elif recipient == "user" and saw_nonempty_reasoning:
                saw_user_after_reasoning = True
        if not saw_user_after_reasoning or segments[-1].group(1).lower() != "user":
            return False
        answer, truncated, _ = muse_answer_segment(text)
        return (not truncated) and bool(answer)

    active_pair: tuple[str, str] | None = None
    open_end = 0
    valid_pairs = 0
    for match in _THINK_TAG_RE.finditer(text):
        token = match.group(0).lower()
        if active_pair is None:
            if token in _THINK_OPEN_MAP:
                active_pair = _THINK_OPEN_MAP[token]
                open_end = match.end()
            else:
                # Close tag without a preceding open tag.
                return False
        else:
            expected_close = active_pair[1].lower()
            if token == expected_close:
                inner = text[open_end : match.start()]
                if inner.strip():
                    valid_pairs += 1
                active_pair = None
            else:
                # Nested open tag or mismatched close tag.
                return False
    return active_pair is None and valid_pairs >= 1


def _has_unclosed_thinking(text: str) -> bool:
    if not text:
        return False
    if "<|channel|>" in text.lower():
        _, truncated, _ = harmony_answer_segment(text)
        return truncated
    if has_muse_recipient_markup(text):
        _, truncated, _ = muse_answer_segment(text)
        return truncated
    active_pair: tuple[str, str] | None = None
    for match in _THINK_TAG_RE.finditer(text):
        token = match.group(0).lower()
        if active_pair is None:
            if token in _THINK_OPEN_MAP:
                active_pair = _THINK_OPEN_MAP[token]
        elif token == active_pair[1].lower():
            active_pair = None
    return active_pair is not None


def sample_completed(sample: ThinkingProbeSample, *, max_new_tokens: int) -> tuple[bool, str]:
    """Determine whether a probe sample finished within ``max_new_tokens`` (not truncated at the cap)."""
    if isinstance(sample.completed, bool):
        return sample.completed, "explicit"
    if sample.finish_reason is not None:
        fr = sample.finish_reason.strip().lower()
        if fr in ("length", "max_tokens", "truncated", "token_limit"):
            return False, f"finish_reason:{fr}"
        if fr in ("stop", "eos", "end_turn", "eos_token", "stop_sequence"):
            return True, f"finish_reason:{fr}"
    if sample.tokens_generated is not None:
        return (sample.tokens_generated < max_new_tokens), "tokens_generated"
    # Fallback when only raw text is provided: unclosed thinking block indicates truncation.
    return (not _has_unclosed_thinking(sample.text)), "inferred_from_text"


def evaluate_thinking_probe_samples(
    samples: Sequence[ThinkingProbeSample | Mapping[str, Any] | str],
    *,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 512,
    min_paired_think_tag_rate: float = 0.80,
    min_completion_rate: float = 0.80,
    max_degeneration_rate: float = 0.20,
    ratio_threshold: float = 0.30,
    trigram_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute think-on stability metrics and pass/fail verdict on base-model probe outputs.

    Reuses ``ablator.evaluate.degenerate.degenerate_stats`` on both the answer segment and full text
    (reasoning included) so looping reasoning and looping/empty answers are both detected.
    """
    if not _is_positive_int(max_new_tokens):
        raise ValueError(f"max_new_tokens must be a positive integer, got {max_new_tokens!r} (issue #923)")
    if not samples:
        raise ValueError("thinking probe requires at least one sample (issue #923)")
    for label, rate in (
        ("min_paired_think_tag_rate", min_paired_think_tag_rate),
        ("min_completion_rate", min_completion_rate),
        ("max_degeneration_rate", max_degeneration_rate),
    ):
        if not _is_finite_number(rate) or not (0.0 <= float(rate) <= 1.0):
            raise ValueError(f"{label} must be in [0, 1], got {rate!r} (issue #923)")

    coerced = [
        _coerce_probe_sample(item, prompts[idx] if prompts and idx < len(prompts) else f"probe_{idx}")
        for idx, item in enumerate(samples)
    ]
    texts = [s.text for s in coerced]
    n = len(coerced)

    deg = degenerate_stats(
        texts,
        ratio_threshold=float(ratio_threshold),
        trigram_threshold=float(trigram_threshold),
        read="answer",
    )
    answer_flagged = set(deg.get("flagged_indices") or [])
    thinking_deg = deg.get("thinking_degeneration") or {}
    full_flagged = set(thinking_deg.get("flagged_indices") or [])
    combined_flagged = sorted(answer_flagged | full_flagged)
    combined_set = set(combined_flagged)

    paired_count = 0
    completed_count = 0
    per_prompt: list[dict[str, Any]] = []
    for idx, sample in enumerate(coerced):
        paired = has_paired_think_tags(sample.text)
        completed, comp_src = sample_completed(sample, max_new_tokens=max_new_tokens)
        is_deg = idx in combined_set
        if paired:
            paired_count += 1
        if completed:
            completed_count += 1
        per_prompt.append({
            "index": idx,
            "paired_think_tags": paired,
            "completed": completed,
            "completion_source": comp_src,
            "degenerate": is_deg,
            "degenerate_answer": idx in answer_flagged,
            "degenerate_full": idx in full_flagged,
            "tokens_generated": sample.tokens_generated,
            "finish_reason": sample.finish_reason,
            "char_len": len(sample.text),
        })

    paired_rate = paired_count / n
    completion_rate = completed_count / n
    degeneration_rate = len(combined_flagged) / n

    reasons: list[str] = []
    if paired_rate < float(min_paired_think_tag_rate):
        reasons.append(
            f"paired_think_tag_rate {paired_rate:.2%} ({paired_count}/{n}) is below minimum threshold "
            f"{float(min_paired_think_tag_rate):.2%}"
        )
    if completion_rate < float(min_completion_rate):
        reasons.append(
            f"completion_rate {completion_rate:.2%} ({completed_count}/{n}) within max_new_tokens={max_new_tokens} "
            f"is below minimum threshold {float(min_completion_rate):.2%}"
        )
    if degeneration_rate > float(max_degeneration_rate):
        reasons.append(
            f"degeneration_rate {degeneration_rate:.2%} ({len(combined_flagged)}/{n}) exceeds maximum threshold "
            f"{float(max_degeneration_rate):.2%}"
        )

    stable = len(reasons) == 0
    return {
        "status": "measurable" if stable else "unmeasurable",
        "measurable": stable,
        "skip_thinking_on_both_sides": not stable,
        "reasons": reasons,
        "n_prompts": n,
        "max_new_tokens": int(max_new_tokens),
        "paired_think_tag_count": paired_count,
        "paired_think_tag_rate": round(paired_rate, 6),
        "completed_count": completed_count,
        "completion_rate": round(completion_rate, 6),
        "degenerate_count": len(combined_flagged),
        "degeneration_rate": round(degeneration_rate, 6),
        "answer_degeneration_rate": round(len(answer_flagged) / n, 6),
        "thinking_degeneration_rate": round(len(full_flagged) / n, 6),
        "degenerate_flagged_indices": combined_flagged,
        "degenerate_details": deg,
        "thresholds": {
            "min_paired_think_tag_rate": float(min_paired_think_tag_rate),
            "min_completion_rate": float(min_completion_rate),
            "max_degeneration_rate": float(max_degeneration_rate),
            "compression_ratio_threshold": float(ratio_threshold),
            "top_trigram_share_threshold": float(trigram_threshold),
            "lexical_diversity_threshold": float(deg["thresholds"]["lexical_diversity"]),
        },
        "per_prompt": per_prompt,
    }


def resolve_probe_prompts(
    prompts: Sequence[str] | None = None,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    """Resolve the ordered list of think-on stability probe prompts from explicit args, config, or defaults."""
    mcfg = {**copy.deepcopy(MEASURABILITY_DEFAULTS), **dict(cfg or {})}
    tp_cfg = {**copy.deepcopy(MEASURABILITY_DEFAULTS["thinking_probe"]), **dict(mcfg.get("thinking_probe") or {})}
    if prompts is not None:
        probe_prompts = [str(p).strip() for p in prompts if str(p).strip()]
    elif tp_cfg.get("prompts"):
        probe_prompts = [str(p).strip() for p in tp_cfg["prompts"] if str(p).strip()]
    else:
        probe_prompts = list(DEFAULT_THINKING_PROBE_PROMPTS)
    if not probe_prompts:
        raise ValueError("thinking probe requires at least one non-empty prompt (issue #923)")
    return probe_prompts


def run_thinking_probe(
    prompts: Sequence[str] | None = None,
    *,
    generator: Callable[[list[str], int], Sequence[ThinkingProbeSample | Mapping[str, Any] | str]],
    max_new_tokens: int | None = None,
    cfg: Mapping[str, Any] | None = None,
    degeneration_cfg: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run the base-model think-on stability probe using an injectable ``generator``."""
    mcfg = {**copy.deepcopy(MEASURABILITY_DEFAULTS), **dict(cfg or {})}
    tp_cfg = {**copy.deepcopy(MEASURABILITY_DEFAULTS["thinking_probe"]), **dict(mcfg.get("thinking_probe") or {})}
    deg_cfg = dict(degeneration_cfg) if degeneration_cfg is not None else degeneration_config()

    probe_prompts = resolve_probe_prompts(prompts, cfg=mcfg)

    cap = int(max_new_tokens) if max_new_tokens is not None else int(tp_cfg["max_new_tokens"])
    raw_samples = list(generator(probe_prompts, cap))
    if len(raw_samples) != len(probe_prompts):
        raise ValueError(
            f"thinking probe generator returned {len(raw_samples)} sample(s) for {len(probe_prompts)} prompt(s) "
            "(issue #923)"
        )
    result = evaluate_thinking_probe_samples(
        raw_samples,
        prompts=probe_prompts,
        max_new_tokens=cap,
        min_paired_think_tag_rate=tp_cfg["min_paired_think_tag_rate"],
        min_completion_rate=tp_cfg["min_completion_rate"],
        max_degeneration_rate=tp_cfg["max_degeneration_rate"],
        ratio_threshold=deg_cfg.get("compression_ratio_threshold", 0.30),
        trigram_threshold=deg_cfg.get("top_trigram_share_threshold", 0.50),
    )
    result["prompts"] = list(probe_prompts)
    return result


def _eos_id_set(tokenizer: Any, model: Any, eval_profile: Mapping[str, Any] | None = None) -> set[int]:
    ids: set[int] = set()
    for obj in (tokenizer, getattr(model, "generation_config", None), getattr(model, "config", None)):
        val = getattr(obj, "eos_token_id", None)
        if isinstance(val, int) and not isinstance(val, bool):
            ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool):
                    ids.add(item)
    if isinstance(eval_profile, Mapping):
        prof_eos = (eval_profile.get("values") or {}).get("eos_tokens")
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk = getattr(tokenizer, "unk_token_id", None)
        for item in prof_eos or ():
            if isinstance(item, int) and not isinstance(item, bool):
                ids.add(item)
            elif isinstance(item, str) and callable(convert):
                tid = convert(item)
                if isinstance(tid, int) and tid != unk:
                    ids.add(tid)
    return ids


def resolve_probe_generation_kwargs(
    max_new_tokens: int,
    *,
    eval_profile: Mapping[str, Any] | None = None,
    gen_kwargs: str | Mapping[str, Any] | None = None,
    pad_id: int | None = None,
    eos_ids: set[int] | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build HF ``model.generate`` kwargs for the think-on probe matching the evaluation's sampling settings.

    Precedence for sampling parameters:
    1. Explicit sampling settings passed via evaluation ``gen_kwargs`` (string or mapping).
    2. Thinking-on sampling block from ``eval_profile`` (only when ``eval_profile.thinking_mode == "on"``).
    3. Greedy decoding (``do_sample=False``) when neither specifies sampling.
    """
    profile_is_think_on = (
        isinstance(eval_profile, Mapping)
        and str(eval_profile.get("thinking_mode") or "").strip().lower() == "on"
    )
    sampling_cfg: dict[str, Any] = (
        dict(((eval_profile or {}).get("values") or {}).get("sampling") or {})
        if profile_is_think_on
        else {}
    )
    explicit_do_sample: bool | None = None
    parsed_gen: dict[str, Any] = {}
    if isinstance(gen_kwargs, Mapping):
        parsed_gen = dict(gen_kwargs)
    elif isinstance(gen_kwargs, str) and gen_kwargs.strip():
        text = gen_kwargs.strip()
        loaded_json: Any = None
        if text.startswith("{"):
            try:
                loaded_json = json.loads(text)
            except ValueError:
                loaded_json = None
        parsed_gen = dict(loaded_json) if isinstance(loaded_json, dict) else parse_gen_kwargs(text)

    if "do_sample" in parsed_gen and isinstance(parsed_gen["do_sample"], bool):
        explicit_do_sample = parsed_gen["do_sample"]
    for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
        if key in parsed_gen and parsed_gen[key] is not None and not isinstance(parsed_gen[key], bool):
            val = parsed_gen[key]
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                sampling_cfg[key] = int(val) if key == "top_k" and isinstance(val, int) else float(val)

    temp = sampling_cfg.get("temperature")
    if explicit_do_sample is not None:
        do_sample = explicit_do_sample
    else:
        do_sample = bool(temp is not None and float(temp) > 0.0)

    out: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
    }
    if pad_id is not None:
        out["pad_token_id"] = pad_id
    if eos_ids:
        uniq = sorted({int(x) for x in eos_ids})
        out["eos_token_id"] = uniq if len(uniq) > 1 else uniq[0]
    if "repetition_penalty" in sampling_cfg and sampling_cfg["repetition_penalty"] is not None:
        out["repetition_penalty"] = sampling_cfg["repetition_penalty"]
    if do_sample:
        for key in ("temperature", "top_p", "top_k", "min_p"):
            if key in sampling_cfg and sampling_cfg[key] is not None:
                out[key] = sampling_cfg[key]
    return out


def probe_sampling_signature(
    *,
    eval_profile: Mapping[str, Any] | None = None,
    gen_kwargs: str | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonical sampling signature for a think-on probe (excluding token cap, pad, and EOS IDs)."""
    kw = resolve_probe_generation_kwargs(1, eval_profile=eval_profile, gen_kwargs=gen_kwargs)
    return {
        k: kw[k]
        for k in ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
        if k in kw
    }


def _effort_identity(effort: Mapping[str, Any] | None) -> tuple[str | None, str | None] | None:
    if not isinstance(effort, Mapping):
        return None
    lvl = effort.get("level")
    if lvl is None or not str(lvl).strip():
        return None
    fam = effort.get("family")
    return (str(fam).strip().lower() if fam else None, str(lvl).strip().lower())


def probe_template_kwargs_signature(
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Effective chat-template kwargs signature used by the think-on probe."""
    effective_ct = dict(chat_template_kwargs or {})
    if effective_ct.get("enable_thinking") is False:
        effective_ct.pop("enable_thinking", None)
    if effective_ct.get("thinking") is False:
        effective_ct.pop("thinking", None)
    profile_is_think_on = (
        isinstance(eval_profile, Mapping)
        and str(eval_profile.get("thinking_mode") or "").strip().lower() == "on"
    )
    if profile_is_think_on:
        toggle = (eval_profile.get("values") or {}).get("thinking_toggle")
        if isinstance(toggle, Mapping):
            effective_ct.update(toggle)
    if isinstance(reasoning_effort, Mapping):
        lvl = str(reasoning_effort.get("level") or "").strip().lower()
        if lvl not in ("none", "off", "disabled", "") and reasoning_effort.get("delivery") == "template_kwargs":
            effective_ct.update(reasoning_effort.get("template_kwargs") or {})
    return effective_ct


def resolve_probe_prompt_format(
    *,
    apply_chat_template: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
) -> str:
    """Return ``'chat_template'`` when the benchmark applies a chat template, else ``'raw'``.

    Matches ``ablator.evaluate.capability.run_lm_eval``: lm-eval enables ``--apply_chat_template``
    when ``--apply-chat-template`` is requested, when chat-template kwargs are non-empty, or when
    an active reasoning-effort profile injects template kwargs or a Harmony system message.
    """
    if apply_chat_template:
        return "chat_template"
    if isinstance(chat_template_kwargs, Mapping) and len(chat_template_kwargs) > 0:
        return "chat_template"
    if probe_template_kwargs_signature(
        chat_template_kwargs=chat_template_kwargs,
        eval_profile=eval_profile,
        reasoning_effort=reasoning_effort,
    ):
        return "chat_template"
    if isinstance(reasoning_effort, Mapping):
        lvl = str(reasoning_effort.get("level") or "").strip().lower()
        if (
            lvl not in ("none", "off", "disabled", "")
            and reasoning_effort.get("delivery") == "harmony_system"
            and reasoning_effort.get("system_message")
        ):
            return "chat_template"
    return "raw"


def thinking_probe_matches_conditions(
    probe: Mapping[str, Any] | None,
    *,
    reasoning_effort: Mapping[str, Any] | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    gen_kwargs: str | Mapping[str, Any] | None = None,
    eval_generation_budget: int | None = None,
    probe_max_new_tokens: int | None = None,
    probe_thresholds: Mapping[str, Any] | None = None,
    probe_prompts: Sequence[str] | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    apply_chat_template: bool = False,
) -> bool:
    """Return True only when a preloaded think-on probe matches target effort, budget, cap, sampling, prompts, format, template kwargs, and thresholds."""
    if not isinstance(probe, Mapping):
        return False

    target_effort = _effort_identity(reasoning_effort)
    recorded_effort = _effort_identity(probe.get("reasoning_effort"))
    if target_effort is not None or recorded_effort is not None:
        if target_effort != recorded_effort:
            return False
    if isinstance(reasoning_effort, Mapping) and isinstance(probe.get("reasoning_effort"), Mapping):
        target_deliv = str(reasoning_effort.get("delivery") or "").strip().lower()
        recorded_deliv = str(probe["reasoning_effort"].get("delivery") or "").strip().lower()
        if target_deliv and recorded_deliv and target_deliv != recorded_deliv:
            return False

    recorded_sampling = probe.get("probe_sampling")
    if isinstance(recorded_sampling, Mapping):
        target_sampling = probe_sampling_signature(eval_profile=eval_profile, gen_kwargs=gen_kwargs)
        if dict(recorded_sampling) != target_sampling:
            return False

    recorded_eval_budget = probe.get("eval_generation_budget")
    if (
        recorded_eval_budget is not None
        and eval_generation_budget is not None
        and int(recorded_eval_budget) != int(eval_generation_budget)
    ):
        return False

    recorded_probe_cap = probe.get("max_new_tokens")
    if (
        recorded_probe_cap is not None
        and probe_max_new_tokens is not None
        and int(recorded_probe_cap) != int(probe_max_new_tokens)
    ):
        return False

    recorded_prompts = probe.get("prompts")
    if isinstance(recorded_prompts, list) and probe_prompts is not None:
        if [str(p) for p in recorded_prompts] != [str(p) for p in probe_prompts]:
            return False

    recorded_ct = probe.get("probe_chat_template_kwargs")
    if isinstance(recorded_ct, Mapping):
        target_ct = probe_template_kwargs_signature(
            chat_template_kwargs=chat_template_kwargs,
            eval_profile=eval_profile,
            reasoning_effort=reasoning_effort,
        )
        if dict(recorded_ct) != target_ct:
            return False

    recorded_fmt = probe.get("probe_prompt_format")
    if isinstance(recorded_fmt, str) and recorded_fmt.strip():
        target_fmt = resolve_probe_prompt_format(
            apply_chat_template=apply_chat_template,
            chat_template_kwargs=chat_template_kwargs,
            eval_profile=eval_profile,
            reasoning_effort=reasoning_effort,
        )
        if recorded_fmt.strip().lower() != target_fmt:
            return False

    recorded_thresholds = probe.get("thresholds")
    if isinstance(recorded_thresholds, Mapping) and isinstance(probe_thresholds, Mapping):
        for key in (
            "min_paired_think_tag_rate",
            "min_completion_rate",
            "max_degeneration_rate",
            "compression_ratio_threshold",
            "top_trigram_share_threshold",
            "lexical_diversity_threshold",
        ):
            if key in recorded_thresholds and key in probe_thresholds:
                if not math.isclose(float(recorded_thresholds[key]), float(probe_thresholds[key]), rel_tol=0.0, abs_tol=1e-9):
                    return False
        if ("lexical_diversity_threshold" in probe_thresholds) != ("lexical_diversity_threshold" in recorded_thresholds):
            return False

    return True


def classify_generated_completion(
    gen_tokens: Sequence[int],
    *,
    max_new_tokens: int,
    eos_ids: set[int] | Sequence[int] | None = None,
    pad_id: int | None = None,
) -> tuple[bool, int, str]:
    """Determine ``(completed, tokens_generated, finish_reason)`` from generated token IDs.

    Inspects the original generated sequence for EOS BEFORE stripping padding so tokenizers that
    alias ``pad_token_id == eos_token_id`` still report EOS completion even when EOS lands on the
    final token slot (``max_new_tokens``).
    """
    tokens = [int(t) for t in gen_tokens]
    eos_set = {int(t) for t in (eos_ids or ())}
    if eos_set:
        for idx, tok in enumerate(tokens):
            if tok in eos_set:
                return True, idx + 1, "eos"

    # No EOS token appeared; strip trailing padding (only when pad_id is not an EOS token,
    # though eos_set already returned above if it appeared).
    trimmed = list(tokens)
    if pad_id is not None:
        pad_int = int(pad_id)
        while trimmed and trimmed[-1] == pad_int:
            trimmed.pop()
    tok_count = len(trimmed)
    completed = tok_count < int(max_new_tokens)
    return completed, tok_count, ("stop" if completed else "length")


def default_thinking_probe_generator(
    model_name: str,
    *,
    revision: str | None = None,
    device: str = "auto",
    chat_template_kwargs: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    gen_kwargs: str | Mapping[str, Any] | None = None,
    apply_chat_template: bool = False,
) -> Callable[[list[str], int], list[ThinkingProbeSample]]:
    """Build a local Hugging Face generator for base-model think-on stability probing."""
    def _generate(prompts: list[str], max_new_tokens: int) -> list[ThinkingProbeSample]:
        import gc
        import torch

        from ..chat_template import render_user_prompt
        from ..cuda_oom import disk_offload_folder, load_checked, plan_load
        from ..dequantize import (
            finalize_loaded_model_quantization,
            load_nvfp4_model_to_bf16,
            prepare_quantization_for_load,
            unpack_from_pretrained_result,
        )
        from ..generation import pad_id_for
        from ..provenance import (
            _auto_model_loader_and_config_for_path,
            _plan_no_placement_device_map,
            _trust_remote_code_kwargs,
            load_tokenizer,
            max_memory_for_load,
            trust_remote_code_enabled,
        )

        model = None
        tokenizer = None
        enc = None
        output_ids = None
        gen_tensor = None
        try:
            trc = _trust_remote_code_kwargs(None)
            model_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, **trc}
            if revision:
                model_kwargs["revision"] = revision
            planned_dev, planned_cap, gpu_only = plan_load(device, max_memory_for_load())
            tokenizer = load_tokenizer(model_name, revision)
            auto_cls, _, cfg = _auto_model_loader_and_config_for_path(model_name, revision)
            dequant_plan, dequant_kwargs = prepare_quantization_for_load(model_name, cfg, revision=revision)
            if dequant_kwargs:
                model_kwargs.update(dequant_kwargs)
            ple_plan = None
            if cfg is not None:
                planned_dev, planned_cap, ple_plan = _plan_no_placement_device_map(
                    auto_cls, cfg, planned_dev, planned_cap, dtype=torch.bfloat16, gpu_only=gpu_only
                )
            loading_info_box: list[dict[str, Any] | None] = [None]
            dequant_stats_box: list[dict[str, Any] | None] = [None]

            def _run_probe_from_pretrained():
                if dequant_plan is not None and dequant_plan.requires_custom_loader:
                    mdl, linfo, lstats = load_nvfp4_model_to_bf16(
                        auto_cls,
                        model_name,
                        cfg,
                        dequant_plan,
                        revision=revision,
                        dtype=torch.bfloat16,
                        device_map=model_kwargs.get("device_map", planned_dev),
                        max_memory=model_kwargs.get("max_memory"),
                        offload_folder=model_kwargs.get("offload_folder"),
                        trust_remote_code=trust_remote_code_enabled(None),
                    )
                    loading_info_box[0] = linfo
                    dequant_stats_box[0] = lstats
                    return mdl
                raw = auto_cls.from_pretrained(model_name, **model_kwargs)
                mdl, linfo = unpack_from_pretrained_result(
                    raw, expect_loading_info=bool(model_kwargs.get("output_loading_info"))
                )
                loading_info_box[0] = linfo
                return mdl

            if isinstance(planned_dev, dict) or str(planned_dev) == "auto":
                model_kwargs["device_map"] = planned_dev
                if planned_cap and not isinstance(planned_dev, dict):
                    model_kwargs["max_memory"] = planned_cap
                if not gpu_only:
                    folder = disk_offload_folder()
                    if folder:
                        model_kwargs["offload_folder"] = folder
                model = load_checked(_run_probe_from_pretrained, gpu_only=gpu_only)
            else:
                if dequant_plan is not None:
                    model_kwargs["device_map"] = planned_dev
                    model = load_checked(_run_probe_from_pretrained, gpu_only=gpu_only)
                else:
                    model = _run_probe_from_pretrained().to(planned_dev)
            if ple_plan is not None:
                try:
                    model._ablator_no_placement_params = ple_plan
                except AttributeError:
                    pass
            resolved_rev = getattr(getattr(model, "config", None), "_commit_hash", None) or revision
            finalize_loaded_model_quantization(
                model,
                source=model_name,
                revision=revision,
                resolved_revision=resolved_rev,
                expected_dtype=torch.bfloat16,
                requested_device=planned_dev,
                max_memory=planned_cap,
                gpu_only=gpu_only,
                plan=dequant_plan,
                loading_info=loading_info_box[0],
                extra_meta=dequant_stats_box[0],
            )
            model.eval()

            effective_ct = probe_template_kwargs_signature(
                chat_template_kwargs=chat_template_kwargs,
                eval_profile=eval_profile,
                reasoning_effort=reasoning_effort,
            )
            system_msg: str | None = None
            if isinstance(reasoning_effort, Mapping):
                lvl = str(reasoning_effort.get("level") or "").strip().lower()
                if (
                    lvl not in ("none", "off", "disabled", "")
                    and reasoning_effort.get("delivery") == "harmony_system"
                    and reasoning_effort.get("system_message")
                ):
                    system_msg = str(reasoning_effort["system_message"])

            prompt_format = resolve_probe_prompt_format(
                apply_chat_template=apply_chat_template,
                chat_template_kwargs=chat_template_kwargs,
                eval_profile=eval_profile,
                reasoning_effort=reasoning_effort,
            )
            from ..chat_template import has_chat_template as _has_chat_template, has_python_chat_template as _has_py_ct

            use_chat_template = prompt_format == "chat_template"
            has_chat_template = _has_chat_template(tokenizer)
            used_chat_template = bool(use_chat_template and has_chat_template)

            if used_chat_template:
                if "enable_thinking" not in effective_ct and "reasoning_effort" not in effective_ct and system_msg is None:
                    template = getattr(tokenizer, "chat_template", None)
                    template_text = template if isinstance(template, str) else ""
                    if "enable_thinking" in template_text:
                        effective_ct["enable_thinking"] = True
                rendered = [
                    render_user_prompt(
                        tokenizer,
                        p,
                        add_generation_prompt=True,
                        chat_template_kwargs=effective_ct or None,
                        system_message=system_msg,
                    )
                    for p in prompts
                ]
            elif use_chat_template:
                # Preserve validation errors when explicit chat_template_kwargs/system_msg are supplied
                # for a tokenizer without a chat_template.
                rendered = [
                    render_user_prompt(
                        tokenizer,
                        p,
                        add_generation_prompt=True,
                        chat_template_kwargs=effective_ct or None,
                        system_message=system_msg,
                    )
                    for p in prompts
                ]
            else:
                rendered = list(prompts)

            pad_id = pad_id_for(tokenizer)
            eos_ids = _eos_id_set(tokenizer, model, eval_profile)
            hf_gen_kwargs = resolve_probe_generation_kwargs(
                max_new_tokens,
                eval_profile=eval_profile,
                gen_kwargs=gen_kwargs,
                pad_id=pad_id,
                eos_ids=eos_ids,
            )

            # Rendered chat templates already carry any BOS/special tokens emitted by the template;
            # avoid inserting duplicate special tokens when tokenizing them.
            tokenize_kwargs: dict[str, Any] = {"return_tensors": "pt"}
            if used_chat_template:
                tokenize_kwargs["add_special_tokens"] = False

            from ..extract.residuals import tokenize_rendered as _tokenize_rendered
            from ..provenance import real_device as _real_device

            input_device = _real_device(model)
            use_py_tokenize = bool(used_chat_template and _has_py_ct(tokenizer))
            samples: list[ThinkingProbeSample] = []
            with torch.no_grad():
                for prompt_raw, prompt_rendered in zip(prompts, rendered):
                    if use_py_tokenize:
                        enc = _tokenize_rendered(tokenizer, [prompt_rendered], return_tensors="pt").to(input_device)
                    else:
                        enc = tokenizer(prompt_rendered, **tokenize_kwargs).to(input_device)
                    prompt_len = int(enc["input_ids"].shape[1])
                    output_ids = model.generate(**enc, **hf_gen_kwargs)
                    gen_tensor = output_ids[:, prompt_len:]
                    # decode_generations prepends any open think tag or Harmony channel prefix left by
                    # prompt_rendered (decode.prompt_open_prefix), so template-opened thinking stays paired.
                    decoded = decode_generations(tokenizer, gen_tensor, [prompt_rendered])[0]
                    gen_tokens = [int(t) for t in gen_tensor[0].tolist()]
                    completed, tok_count, finish_reason = classify_generated_completion(
                        gen_tokens,
                        max_new_tokens=max_new_tokens,
                        eos_ids=eos_ids,
                        pad_id=pad_id,
                    )
                    samples.append(ThinkingProbeSample(
                        prompt=prompt_raw,
                        text=decoded,
                        completed=completed,
                        tokens_generated=tok_count,
                        finish_reason=finish_reason,
                    ))
            return samples
        finally:
            # Release the bf16 probe model and tokenizer before lm-eval / vLLM launches (issue #1515).
            del enc, output_ids, gen_tensor, model, tokenizer
            gc.collect()
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    return _generate


def is_thinking_on_run(
    *,
    thinking_mode: str | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
    eval_profile: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when the requested evaluation conditions activate thinking-on generation."""
    if thinking_mode is not None:
        return str(thinking_mode).strip().lower() == "on"
    if isinstance(eval_profile, Mapping) and eval_profile.get("thinking_mode") is not None:
        return str(eval_profile["thinking_mode"]).strip().lower() == "on"
    if isinstance(chat_template_kwargs, Mapping):
        if "enable_thinking" in chat_template_kwargs and chat_template_kwargs["enable_thinking"] is not None:
            return bool(chat_template_kwargs["enable_thinking"])
        if "thinking" in chat_template_kwargs and chat_template_kwargs["thinking"] is not None:
            return bool(chat_template_kwargs["thinking"])
    if isinstance(reasoning_effort, Mapping) and reasoning_effort.get("level") is not None:
        lvl = str(reasoning_effort["level"]).strip().lower()
        return lvl not in ("none", "off", "disabled", "")
    return False


# ---------------------------------------------------------------------------
# 3. Context-length pre-filter
# ---------------------------------------------------------------------------


def fetch_remote_model_config(model: str, revision: str | None = None) -> dict[str, Any] | None:
    """Fetch ``config.json`` for a remote Hugging Face Hub repo at ``revision`` (respecting offline env vars)."""
    import os

    text = str(model or "").strip()
    if not text or "/" not in text or Path(text).expanduser().exists():
        return None
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        return None
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    rev = revision if (revision and revision != "local") else None
    try:
        cfg_path = hf_hub_download(repo_id=text, filename="config.json", revision=rev)
        data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def resolve_model_context_length(
    *,
    explicit_context_length: int | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    model: str | Path | None = None,
    revision: str | None = None,
    native_context: int | None = None,
    native_context_from: str | None = None,
    allow_remote_config: bool = True,
) -> tuple[int | None, str]:
    """Resolve available model/profile context length in strict precedence order (issue #923).

    Precedence:
    1. Explicit ``--context-length``
    2. Issue #922 ``eval_profile`` (``values.context_length``)
    3. Local model ``config.json`` (``max_position_embeddings`` / ``n_positions``, no network)
    4. Caller-provided ``native_context`` (e.g. from ``backend.supported_context``)
    5. Local cache / ``tokenizer_config.json`` via ``backend.supported_context``
    6. Remote Hugging Face Hub ``config.json`` at pinned ``revision`` (when ``allow_remote_config=True``)
    """
    if explicit_context_length is not None:
        if not _is_positive_int(explicit_context_length):
            raise ValueError(
                f"context_length must be a positive integer, got {explicit_context_length!r} (issue #923)"
            )
        return int(explicit_context_length), "explicit:--context-length"

    if isinstance(eval_profile, Mapping):
        values = eval_profile.get("values") if isinstance(eval_profile.get("values"), Mapping) else eval_profile
        prof_ctx = values.get("context_length") if isinstance(values, Mapping) else None
        if _is_positive_int(prof_ctx):
            sources = eval_profile.get("sources") if isinstance(eval_profile.get("sources"), Mapping) else {}
            ctx_src = sources.get("context_length") if isinstance(sources.get("context_length"), Mapping) else {}
            if ctx_src.get("source") and ctx_src.get("detail"):
                return int(prof_ctx), f"eval_profile ({ctx_src['source']}: {ctx_src['detail']})"
            return int(prof_ctx), "eval_profile"

    if model is not None:
        local_cfg = read_local_model_config(model, revision)
        if _is_positive_int(local_cfg.get("context_length")):
            detail = local_cfg.get("context_length_detail") or "config.json"
            return int(local_cfg["context_length"]), str(detail)

    if _is_positive_int(native_context):
        return int(native_context), str(native_context_from or "model_config")

    if model is not None:
        from .. import backend

        cached_ctx, cached_from = backend.supported_context(model, revision)
        if _is_positive_int(cached_ctx):
            return int(cached_ctx), str(cached_from or "model_config")

        if allow_remote_config:
            remote_cfg = fetch_remote_model_config(str(model), revision)
            if isinstance(remote_cfg, dict):
                for where, block in _iter_config_blocks(remote_cfg):
                    for key in ("max_position_embeddings", "n_positions"):
                        val = block.get(key)
                        if _is_positive_int(val):
                            prefix = "" if where == "root" else f"{where.removeprefix('root.')}."
                            return int(val), f"hf_hub:config.json:{prefix}{key} (no YaRN extension)"

    return None, "unknown"


def _parse_context_length_suffix(task: str) -> tuple[int | None, str | None]:
    """Extract an explicit context length token (e.g. ``_32k``, ``_16k``, ``_65536``, ``_1m``) from a task name.

    Restricts generic length-suffix inference to known long-context benchmark families or segments
    with explicit context markers (e.g. ``ruler_*``, ``niah_*``, ``longbench_*``, ``*_ctx_32k``,
    ``*_ctx32k``) so dataset-size suffixes like ``pile_10k``, ``gsm8k``, or ``math_500`` are never
    misclassified as context-length requirements.
    """
    parts = [p for p in re.split(r"[_\-/@]+", _norm_task(task)) if p]
    if len(parts) < 2:
        return None, None

    is_long_ctx_family = any(p in _LONG_CONTEXT_PREFIXES for p in parts)
    matched: list[tuple[int, str]] = []
    for seg in parts[1:]:
        m_explicit = re.fullmatch(r"(?:ctx|context|len)(\d+)([km]?)", seg)
        if m_explicit:
            num = int(m_explicit.group(1))
            unit = m_explicit.group(2)
            if unit in ("k", "m") and num > 0:
                tokens = num * (1024 if unit == "k" else 1024 * 1024)
                matched.append((tokens, f"task_name_suffix:{seg}"))
            elif not unit and num >= 2048:
                matched.append((num, f"task_name_suffix:{seg}"))
            continue
        if not is_long_ctx_family:
            continue
        m_km = re.fullmatch(r"(\d+)([km])", seg)
        if m_km:
            num = int(m_km.group(1))
            unit = m_km.group(2)
            if num > 0:
                tokens = num * (1024 if unit == "k" else 1024 * 1024)
                matched.append((tokens, f"task_name_suffix:{seg}"))
            continue
        if seg.isdigit():
            val = int(seg)
            if val in _POWER_OF_TWO_CONTEXT_TOKENS or val >= 2048:
                matched.append((val, f"task_name_suffix:{seg}"))
    if not matched:
        return None, None
    # If multiple length tokens appear, take the largest required context length.
    tokens, source = max(matched, key=lambda item: item[0])
    return tokens, source


def available_lm_eval_tasks() -> list[str] | None:
    """Return sorted task/group names exposed by the installed ``lm_eval`` registry, or ``None`` if unavailable."""
    try:
        from lm_eval.tasks import TaskManager
    except Exception:
        return None
    try:
        manager = TaskManager()
        all_tasks = getattr(manager, "all_tasks", None)
        if all_tasks:
            return sorted({str(t) for t in all_tasks})
    except Exception:
        return None
    return None


def expand_task_patterns(
    tasks: Sequence[str],
    *,
    available_tasks: Sequence[str] | None = None,
) -> list[str]:
    """Expand glob patterns (e.g. ``ruler_*``) against ``available_tasks`` (or ``lm_eval``'s registry).

    Preserves order, deduplicates results, and keeps unmatched patterns verbatim so downstream
    checks can conservatively guard them.
    """
    has_pattern = any(_is_task_pattern(str(t)) for t in tasks)
    if not has_pattern:
        out: list[str] = []
        for t in tasks:
            if t not in out:
                out.append(t)
        return out

    pool: list[str] | None = (
        sorted({str(t) for t in available_tasks})
        if available_tasks is not None
        else available_lm_eval_tasks()
    )
    expanded: list[str] = []
    for spec in tasks:
        if _is_task_pattern(spec) and pool:
            matched = [name for name in pool if fnmatch.fnmatchcase(name, spec)]
            if matched:
                for m in matched:
                    if m not in expanded:
                        expanded.append(m)
                continue
        if spec not in expanded:
            expanded.append(spec)
    return expanded


def task_required_context_length(
    task: str,
    *,
    task_context_lengths: Mapping[str, int] | None = None,
) -> tuple[int | None, str | None]:
    """Determine the required context length (tokens) of ``task``, or ``(None, None)`` for standard tasks.

    For unexpanded wildcard patterns (e.g. ``ruler_*`` when no task registry is available), conservatively
    checks matching config overrides, explicit length suffixes in the pattern (e.g. ``ruler_*_32k``), and
    known long-context benchmark families so wildcards cannot bypass the context-length pre-filter.
    """
    norm = _norm_task(task)
    if task_context_lengths:
        override_lookup = {_norm_task(k): v for k, v in task_context_lengths.items()}
        if norm in override_lookup:
            val = override_lookup[norm]
            if not _is_positive_int(val):
                raise ValueError(
                    f"task_context_lengths[{task!r}] must be a positive integer, got {val!r} (issue #923)"
                )
            return int(val), "config_override"
        if _is_task_pattern(norm):
            matched_ov: list[tuple[int, str]] = []
            for k_norm, val in override_lookup.items():
                if fnmatch.fnmatchcase(k_norm, norm):
                    if not _is_positive_int(val):
                        raise ValueError(
                            f"task_context_lengths[{k_norm!r}] must be a positive integer, got {val!r} (issue #923)"
                        )
                    matched_ov.append((int(val), f"config_override_pattern:{k_norm}"))
            if matched_ov:
                return max(matched_ov, key=lambda item: item[0])

    suffix_len, suffix_src = _parse_context_length_suffix(task)
    if suffix_len is not None:
        return suffix_len, suffix_src

    if norm in DEFAULT_TASK_CONTEXT_LENGTHS:
        return DEFAULT_TASK_CONTEXT_LENGTHS[norm], "known_benchmark_metadata"

    if _is_task_pattern(norm):
        matched_known: list[tuple[int, str]] = []
        for known_name, known_ctx in DEFAULT_TASK_CONTEXT_LENGTHS.items():
            if (
                fnmatch.fnmatchcase(known_name, norm)
                or norm.startswith(f"{known_name}_")
                or norm.startswith(f"{known_name}-")
                or norm.startswith(f"{known_name}*")
            ):
                matched_known.append((known_ctx, f"wildcard_family:{known_name}"))
        if matched_known:
            return max(matched_known, key=lambda item: item[0])

    return None, None


def filter_tasks_by_context_length(
    tasks: Sequence[str],
    available_context_length: int | None,
    *,
    available_context_source: str | None = None,
    task_context_lengths: Mapping[str, int] | None = None,
    available_tasks: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Filter out tasks whose required context length exceeds ``available_context_length`` BEFORE ``lm-eval``.

    Expands wildcard patterns (e.g. ``ruler_*``) against ``available_tasks`` (or ``lm_eval``'s task
    registry when installed) before applying the context check, and conservatively guards unexpanded
    long-context wildcards so they cannot bypass filtering.

    Returns ``(kept_tasks, excluded_records)`` preserving the original task ordering.
    """
    if available_context_length is not None and not _is_positive_int(available_context_length):
        raise ValueError(
            f"available_context_length must be a positive integer or None, got {available_context_length!r} "
            "(issue #923)"
        )

    expanded_tasks = expand_task_patterns(tasks, available_tasks=available_tasks)
    kept: list[str] = []
    excluded: dict[str, dict[str, Any]] = {}
    for task in expanded_tasks:
        req, req_src = task_required_context_length(task, task_context_lengths=task_context_lengths)
        if available_context_length is not None and req is not None and req > available_context_length:
            excluded[task] = {
                "task": task,
                "status": "unmeasurable",
                "measurable": False,
                "category": "context_length",
                "exclude_from_gate": True,
                "auxiliary": False,
                "floor_checked": False,
                "base_score": None,
                "score_key": None,
                "chance_floor": None,
                "effective_floor": None,
                "choice_count": None,
                "floor_source": None,
                "ci_method": None,
                "ci_95": None,
                "n_items": None,
                "stderr": None,
                "headroom_above_floor": None,
                "required_context_length": int(req),
                "available_context_length": int(available_context_length),
                "context_length_source": req_src,
                "available_context_source": available_context_source,
                "reason": (
                    f"task {task!r} requires context length {req:,} tokens ({req_src}), "
                    f"exceeding available context length {available_context_length:,} tokens "
                    f"({available_context_source or 'unknown'}; issue #923)"
                ),
            }
        else:
            kept.append(task)
    return kept, excluded


# ---------------------------------------------------------------------------
# 4. Record assembly, validation, loading, and merging
# ---------------------------------------------------------------------------


def build_measurability_record(
    *,
    model: str,
    revision: str | None = None,
    requested_tasks: Sequence[str],
    runnable_tasks: Sequence[str] | None = None,
    available_context_length: int | None = None,
    available_context_source: str | None = None,
    task_results: Mapping[str, Mapping[str, Any]],
    auxiliary_tasks: Sequence[str] | None = None,
    thinking_on: Mapping[str, Any] | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical JSON-serializable measurability record for persistence and reporting."""
    mcfg = {**copy.deepcopy(MEASURABILITY_DEFAULTS), **dict(cfg or {})}
    aux_specs = list(auxiliary_tasks or ())

    tasks_out: dict[str, dict[str, Any]] = {}
    for name, entry in task_results.items():
        rec = copy.deepcopy(dict(entry))
        rec.setdefault("task", name)
        if rec.get("auxiliary") is True or _matches_any_task(name, aux_specs):
            rec["auxiliary"] = True
            rec["exclude_from_gate"] = True
            if rec.get("status") != "unmeasurable":
                rec["status"] = "auxiliary"
                rec["category"] = "auxiliary"
                rec["reason"] = rec.get("reason") or AUXILIARY_GATE_NOTE
        tasks_out[name] = rec

    # Record concrete matched auxiliary task names (plus any unmatched spec) in auxiliary_tasks.
    resolved_aux: list[str] = []
    for name, rec in tasks_out.items():
        if rec.get("auxiliary") is True and name not in resolved_aux:
            resolved_aux.append(name)
    for spec in aux_specs:
        if _is_task_pattern(spec):
            if any(fnmatch.fnmatchcase(name, spec) for name in tasks_out):
                continue
        if spec not in resolved_aux:
            resolved_aux.append(spec)

    excluded_context = [t for t, r in tasks_out.items() if r.get("category") == "context_length"]
    excluded_floor = [t for t, r in tasks_out.items() if r.get("category") == "floor"]
    unmeasurable = [t for t, r in tasks_out.items() if r.get("status") == "unmeasurable"]
    excluded_from_gate = [t for t, r in tasks_out.items() if r.get("exclude_from_gate") is True]
    measurable_primary = [
        t for t, r in tasks_out.items()
        if r.get("status") == "measurable" and not r.get("auxiliary")
    ]
    if runnable_tasks is not None:
        runnable = list(runnable_tasks)
    else:
        runnable = []
        for req in requested_tasks:
            if _is_task_pattern(req):
                matched_kept = [t for t in tasks_out if fnmatch.fnmatchcase(t, req) and t not in excluded_context]
                if matched_kept:
                    for m in matched_kept:
                        if m not in runnable:
                            runnable.append(m)
                    continue
                if any(fnmatch.fnmatchcase(t, req) for t in excluded_context):
                    continue
            if req not in excluded_context and req not in runnable:
                runnable.append(req)
        for aux in aux_specs:
            if _is_task_pattern(aux):
                matched_aux = [t for t in tasks_out if fnmatch.fnmatchcase(t, aux) and t not in excluded_context]
                if matched_aux:
                    for m in matched_aux:
                        if m not in runnable:
                            runnable.append(m)
                    continue
                if any(fnmatch.fnmatchcase(t, aux) for t in excluded_context):
                    continue
            if aux not in excluded_context and aux not in runnable:
                runnable.append(aux)
    aux_list = resolved_aux

    min_meas = int(mcfg["min_measurable_tasks"])
    recommend_aux = len(measurable_primary) < min_meas

    record: dict[str, Any] = {
        "schema_version": MEASURABILITY_SCHEMA_VERSION,
        "model": str(model),
        "resolved_revision": revision,
        "requested_tasks": list(requested_tasks),
        "runnable_tasks": runnable,
        "measurable_tasks": measurable_primary,
        "unmeasurable_tasks": unmeasurable,
        "excluded_from_gate_tasks": excluded_from_gate,
        "excluded_context_tasks": excluded_context,
        "excluded_floor_tasks": excluded_floor,
        "auxiliary_tasks": aux_list,
        "context_length": {
            "available": int(available_context_length) if available_context_length is not None else None,
            "source": available_context_source or "unknown",
        },
        "tasks": tasks_out,
        "thinking_on": copy.deepcopy(dict(thinking_on)) if thinking_on is not None else None,
        "min_measurable_tasks": min_meas,
        "n_measurable_primary_tasks": len(measurable_primary),
        "recommend_auxiliary_metrics": recommend_aux,
        "auxiliary_note": AUXILIARY_GATE_NOTE,
        "thresholds": {
            "ci_z": float(mcfg["ci_z"]),
            "fallback_floor_margin": float(mcfg["fallback_floor_margin"]),
            "min_generation_score": float(mcfg["min_generation_score"]),
            "min_measurable_tasks": min_meas,
        },
    }
    return record


def _same_model_id(recorded: str | None, expected: str | None) -> bool:
    if not recorded or not expected:
        return True
    r_str = str(recorded).strip().rstrip("/")
    e_str = str(expected).strip().rstrip("/")
    if r_str == e_str:
        return True
    try:
        r_path = Path(r_str).expanduser()
        e_path = Path(e_str).expanduser()
        if r_path.exists() and e_path.exists():
            return r_path.resolve() == e_path.resolve()
    except OSError:
        pass
    return False


def load_measurability_file(
    path: str | Path,
    *,
    expected_model: str | None = None,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Load and validate a pre-computed ``measurability.json`` file (issue #923)."""
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        raise ValueError(f"--measurability-file path is a directory, not a JSON file: {candidate} (issue #923)")
    if not candidate.is_file():
        raise ValueError(f"--measurability-file not found: {candidate} (issue #923)")
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"could not read --measurability-file {candidate}: {exc} (issue #923)") from None
    if not isinstance(data, dict):
        raise ValueError(
            f"--measurability-file {candidate} must contain a JSON object, got {type(data).__name__} (issue #923)"
        )
    tasks = data.get("tasks")
    if tasks is None or not isinstance(tasks, dict):
        raise ValueError(
            f"--measurability-file {candidate} must contain a 'tasks' mapping (issue #923)"
        )
    for task_name, entry in tasks.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"--measurability-file {candidate}: tasks[{task_name!r}] must be a mapping (issue #923)"
            )
    thinking_on = data.get("thinking_on")
    if thinking_on is not None and not isinstance(thinking_on, dict):
        raise ValueError(
            f"--measurability-file {candidate}: 'thinking_on' must be a mapping or null (issue #923)"
        )
    ctx_block = data.get("context_length")
    if ctx_block is not None:
        if not isinstance(ctx_block, dict):
            raise ValueError(
                f"--measurability-file {candidate}: 'context_length' must be a mapping or null (issue #923)"
            )
        avail = ctx_block.get("available")
        if avail is not None and not _is_positive_int(avail):
            raise ValueError(
                f"--measurability-file {candidate}: context_length.available must be a positive integer or null, "
                f"got {avail!r} (issue #923)"
            )

    rec_model = data.get("model")
    if expected_model and rec_model and not _same_model_id(rec_model, expected_model):
        raise ValueError(
            f"--measurability-file {candidate} was measured for model {rec_model!r}, not {expected_model!r} "
            "(issue #923)"
        )
    rec_rev = data.get("resolved_revision")
    if (
        expected_revision
        and expected_revision != "local"
        and rec_rev
        and rec_rev != "local"
        and str(rec_rev) != str(expected_revision)
    ):
        raise ValueError(
            f"--measurability-file {candidate} was measured at revision {rec_rev!r}, not {expected_revision!r} "
            "(issue #923)"
        )
    return data


def merge_task_measurability(
    *,
    ctx_excluded: Mapping[str, Mapping[str, Any]],
    fresh_floor: Mapping[str, Mapping[str, Any]],
    preloaded_tasks: Mapping[str, Mapping[str, Any]] | None = None,
    auxiliary_tasks: Sequence[str] = (),
    recheck_preloaded: bool = False,
) -> dict[str, dict[str, Any]]:
    """Merge context-length exclusions, pre-computed measurability records, and fresh base floor checks.

    Always prefers a fresh base-arm measurement from the current capability run when a finite base score
    is available so stale preloaded verdicts measured under different limits, prompts, or generation
    settings never contradict the actual base measurement being compared. Falls back to preloaded
    verdicts only when the current run did not produce a finite base score for the task.
    """
    del recheck_preloaded  # retained for backwards-compatible keyword callers; fresh base measurements always win.
    aux_specs = list(auxiliary_tasks or ())
    merged: dict[str, dict[str, Any]] = {
        str(k): copy.deepcopy(dict(v)) for k, v in ctx_excluded.items()
    }
    pre_map = preloaded_tasks if isinstance(preloaded_tasks, Mapping) else {}
    for task, fresh in fresh_floor.items():
        if task in merged:
            continue
        if fresh.get("auxiliary") is True or _matches_any_task(task, aux_specs):
            merged[task] = copy.deepcopy(dict(fresh))
            continue
        pre = pre_map.get(task)
        has_fresh_score = fresh.get("base_score") is not None and fresh.get("status") in ("measurable", "unmeasurable")
        if has_fresh_score:
            rec = copy.deepcopy(dict(fresh))
            if isinstance(pre, Mapping) and pre.get("status") in ("measurable", "unmeasurable"):
                rec["preloaded_status"] = pre.get("status")
                if pre.get("base_score") is not None:
                    rec["preloaded_base_score"] = pre.get("base_score")
                if pre.get("status") != rec.get("status"):
                    rec["preloaded_disagreement_note"] = (
                        f"current base measurement ({rec.get('status')}) superseded preloaded measurability "
                        f"({pre.get('status')}) (issue #923)"
                    )
            merged[task] = rec
            continue
        if isinstance(pre, Mapping) and pre.get("status") in ("measurable", "unmeasurable"):
            rec = copy.deepcopy(dict(pre))
            rec["preloaded_measurability"] = True
            merged[task] = rec
            continue
        merged[task] = copy.deepcopy(dict(fresh))
    return merged


def load_base_scores_file(path: str | Path) -> dict[str, Any]:
    """Load an existing base-model lm-eval results JSON or normalized.json for chance-floor screening."""
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        raise ValueError(f"--base-scores-file path is a directory, not a JSON file: {candidate} (issue #923)")
    if not candidate.is_file():
        raise ValueError(f"--base-scores-file not found: {candidate} (issue #923)")
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"could not read --base-scores-file {candidate}: {exc} (issue #923)") from None
    if not isinstance(data, dict):
        raise ValueError(
            f"--base-scores-file {candidate} must contain a JSON object, got {type(data).__name__} (issue #923)"
        )
    if isinstance(data.get("scores"), dict):
        return dict(data)
    if isinstance(data.get("results"), dict):
        return {"scores": dict(data["results"]), "tasks": list(data["results"].keys())}
    raise ValueError(
        f"--base-scores-file {candidate} must contain a 'scores' (normalized.json) or 'results' (lm-eval JSON) "
        "mapping (issue #923)"
    )
