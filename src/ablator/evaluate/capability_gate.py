"""Three-tier capability pass/fail gate: overall mean, per-category mean, and per-task red flags (issue #917).

Evaluates edited-vs-base capability deltas across three tiers:
1. Overall equal-weight mean delta across all eligible (measurable) judged tasks (default >= -2.0 pp).
   Equal weighting prevents high-item-count benchmarks like MMLU (~14k items) from dominating the overall verdict.
2. Per-category equal-weight mean delta across eligible tasks in each category (default >= -3.0 pp, with optional
   per-category and item-count-based overrides). Even when the overall tier passes, any failing category fails the gate.
   When every task in a category is marked unmeasurable by issue #923, that category is recorded as ``unmeasurable``
   rather than passing or failing.
3. Per-task delta red flag (default >= -5.0 pp) composed with issue #919 per-task red flags (item flip rate and
   generation degeneration increase) as a ``stop_and_investigate`` signal.

Tasks excluded by issue #923 measurability screening (chance floor, context length, or auxiliary floor-free metrics)
are never included in any of the three tiers while retaining their measured scores and deltas in the evaluation record.
"""

from __future__ import annotations

import fnmatch
import math
from typing import Any, Mapping, Sequence

from ..config import (
    CAPABILITY_GATE_DEFAULTS,
    DEFAULT_CAPABILITY_TASK_CATEGORIES,
    validate_capability_gate,
)

_BOUNDARY_EPS = 1e-9

# Lower-is-better / non-percentage metrics (e.g. perplexity, bits-per-byte, loss, error rates)
# that must never be treated as higher-is-better percentage-point accuracy deltas.
_NON_PERCENTAGE_LOWER_IS_BETTER_EXACT: frozenset[str] = frozenset({
    "perplexity",
    "word_perplexity",
    "byte_perplexity",
    "bits_per_byte",
    "bpb",
    "ppl",
    "nll",
    "loss",
    "cross_entropy",
    "wer",
    "cer",
    "ter",
})


def _non_percentage_metric_reason(task: str, entry: Mapping[str, Any]) -> str | None:
    """Return an exclusion reason if *entry* uses a lower-is-better / non-percentage metric."""
    raw_keys: list[str] = []
    score_key = entry.get("score_key")
    if isinstance(score_key, Mapping):
        for side in ("before", "after"):
            v = score_key.get(side)
            if isinstance(v, str) and v.strip():
                raw_keys.append(v.strip())
    elif isinstance(score_key, str) and score_key.strip():
        raw_keys.append(score_key.strip())
    metric_val = entry.get("metric")
    if isinstance(metric_val, str) and metric_val.strip():
        raw_keys.append(metric_val.strip())

    for raw in raw_keys:
        cleaned = raw.strip().lower()
        if cleaned.startswith("report metric "):
            cleaned = cleaned[len("report metric "):].strip()
        base = cleaned.split(",", 1)[0].strip()
        if (
            base in _NON_PERCENTAGE_LOWER_IS_BETTER_EXACT
            or "perplexity" in base
            or "bits_per_byte" in base
        ):
            return (
                f"metric {raw!r} on {task!r} is lower-is-better / non-percentage and is excluded "
                "from percentage-point capability gating (issues #917, #923)"
            )
    if not raw_keys and task.strip().lower().startswith("wikitext"):
        return (
            f"task {task!r} reports lower-is-better language-modeling perplexity and is excluded "
            "from percentage-point capability gating (issues #917, #923)"
        )
    return None


def _norm(name: str) -> str:
    return str(name or "").strip().lower()


def _is_pattern(text: str) -> bool:
    return any(ch in text for ch in ("*", "?", "["))


def resolve_task_category(
    task: str,
    task_categories: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Resolve ``task`` to a capability category name using exact matches then fnmatch patterns (issue #917)."""
    mapping = task_categories if task_categories is not None else DEFAULT_CAPABILITY_TASK_CATEGORIES
    norm_task = _norm(task)
    if not norm_task:
        return "uncategorized"

    # 1. Exact matches first (case-insensitive)
    for category, members in mapping.items():
        for pat in members or ():
            if not _is_pattern(str(pat)) and _norm(str(pat)) == norm_task:
                return str(category)

    # 2. Pattern matches in category order (user-configured categories placed first take precedence)
    for category, members in mapping.items():
        for pat in members or ():
            pat_norm = _norm(str(pat))
            if _is_pattern(pat_norm) and fnmatch.fnmatchcase(norm_task, pat_norm):
                return str(category)

    return "uncategorized"


def _extract_item_count(delta: Mapping[str, Any]) -> int | None:
    """Extract evaluated item count for a task delta entry, or None when unknown."""
    n_pairs = delta.get("n_pairs")
    if isinstance(n_pairs, int) and not isinstance(n_pairs, bool) and n_pairs > 0:
        return n_pairs
    flips = delta.get("flips")
    if isinstance(flips, Mapping):
        fp = flips.get("n_pairs")
        if isinstance(fp, int) and not isinstance(fp, bool) and fp > 0:
            return fp
    n_items = delta.get("n_items")
    if isinstance(n_items, int) and not isinstance(n_items, bool) and n_items > 0:
        return n_items
    if isinstance(n_items, Mapping):
        vals = [
            v for v in (n_items.get("before"), n_items.get("after"))
            if isinstance(v, int) and not isinstance(v, bool) and v > 0
        ]
        if vals:
            return min(vals)
    return None


def resolve_category_threshold(
    category: str,
    n_items: int | None,
    gate_cfg: Mapping[str, Any],
) -> tuple[float | None, str]:
    """Resolve the minimum delta (pp) threshold for ``category`` and name its source (issue #917).

    Priority:
    1. Explicit ``category_thresholds[category]`` override.
    2. Tightest matching ``category_thresholds_by_items`` rule (smallest ``max_items >= n_items``) when
       ``n_items`` is known and positive.
    3. Default ``category_min_delta_pp``.
    """
    overrides = gate_cfg.get("category_thresholds") or {}
    if category in overrides:
        val = overrides[category]
        return (None if val is None else float(val)), f"category_override:{category}"

    by_items = gate_cfg.get("category_thresholds_by_items") or []
    if isinstance(n_items, int) and n_items > 0 and by_items:
        candidates = [
            rule for rule in by_items
            if isinstance(rule, Mapping)
            and isinstance(rule.get("max_items"), int)
            and n_items <= int(rule["max_items"])
        ]
        if candidates:
            chosen = min(candidates, key=lambda r: int(r["max_items"]))
            val = chosen.get("min_delta_pp")
            return (None if val is None else float(val)), f"by_items<= {int(chosen['max_items'])}"

    default_thr = gate_cfg.get("category_min_delta_pp")
    return (None if default_thr is None else float(default_thr)), "default"


def _measurability_excluded_tasks(
    measurability: Mapping[str, Any] | None,
    deltas: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Collect tasks excluded from gating by issue #923 measurability screening."""
    excluded: dict[str, dict[str, Any]] = {}

    if isinstance(measurability, Mapping):
        raw_tasks = measurability.get("tasks")
        tasks_map = (
            raw_tasks
            if isinstance(raw_tasks, Mapping)
            else {str(k): v for k, v in measurability.items() if isinstance(v, Mapping)}
        )
        for task, entry in tasks_map.items():
            if isinstance(entry, Mapping) and entry.get("exclude_from_gate"):
                excluded[str(task)] = {
                    "task": str(task),
                    "status": str(entry.get("status") or "unmeasurable"),
                    "category": str(entry.get("category") or ("auxiliary" if entry.get("auxiliary") else "unmeasurable")),
                    "auxiliary": bool(entry.get("auxiliary", False)),
                    "reason": str(entry.get("reason") or "excluded by measurability screening (#923)"),
                }

    for task, delta in deltas.items():
        if task in excluded or not isinstance(delta, Mapping):
            continue
        meas_entry = delta.get("measurability")
        is_aux = bool(delta.get("auxiliary")) or (isinstance(meas_entry, Mapping) and bool(meas_entry.get("auxiliary")))
        is_excl = is_aux or (isinstance(meas_entry, Mapping) and bool(meas_entry.get("exclude_from_gate")))
        if is_excl:
            excluded[str(task)] = {
                "task": str(task),
                "status": str((meas_entry or {}).get("status") if isinstance(meas_entry, Mapping) else "unmeasurable"),
                "category": str(
                    (meas_entry or {}).get("category")
                    if isinstance(meas_entry, Mapping) and (meas_entry or {}).get("category")
                    else ("auxiliary" if is_aux else "unmeasurable")
                ),
                "auxiliary": is_aux,
                "reason": str(
                    (meas_entry or {}).get("reason")
                    if isinstance(meas_entry, Mapping) and (meas_entry or {}).get("reason")
                    else "excluded by measurability screening (#923)"
                ),
            }

    return excluded


def evaluate_capability_gate(
    deltas: Mapping[str, Mapping[str, Any]],
    *,
    judged_tasks: Sequence[str] | None = None,
    measurability: Mapping[str, Any] | None = None,
    gate_thresholds: Mapping[str, Any] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Evaluate the 3-tier capability pass/fail gate on ``deltas`` (issue #917).

    Parameters
    ----------
    deltas:
        Mapping of ``task -> delta_entry`` (as produced by ``capability.compare()``).
    judged_tasks:
        Optional explicit list of tasks the run asked to judge (prevents unrequested group subtasks
        from skewing overall/category averages). Defaults to all keys in ``deltas``.
    measurability:
        Optional issue #923 measurability record. Tasks with ``exclude_from_gate=True`` are excluded
        from overall, category, and per-task tiers while remaining in ``deltas``.
    gate_thresholds:
        Optional threshold overrides merged with ``CAPABILITY_GATE_DEFAULTS``.
    task_categories:
        Optional category-to-tasks mapping; defaults to ``DEFAULT_CAPABILITY_TASK_CATEGORIES``.
    mode:
        Optional thinking mode label (e.g. ``"on"`` / ``"off"`` for issue #916).
    """
    cfg = validate_capability_gate(dict(gate_thresholds) if gate_thresholds is not None else None)
    cat_map = task_categories if task_categories is not None else DEFAULT_CAPABILITY_TASK_CATEGORIES
    excluded_map = _measurability_excluded_tasks(measurability, deltas)

    # Determine candidate primary tasks in deterministic order.
    if judged_tasks is not None:
        ordered_candidates = list(dict.fromkeys(str(t) for t in judged_tasks))
    else:
        ordered_candidates = list(deltas.keys())
    # Also include any non-auxiliary measurability-excluded tasks (e.g. filtered by context_length
    # before lm-eval ran) so a category whose tasks were all filtered out is still reported as
    # `unmeasurable` (issue #917 comment + issue #923).
    for task, ex in excluded_map.items():
        if not ex.get("auxiliary") and task not in ordered_candidates:
            ordered_candidates.append(task)

    eligible_tasks: list[str] = []
    unmeasured_tasks: dict[str, str] = {}
    excluded_primary: dict[str, dict[str, Any]] = {}
    excluded_auxiliary: dict[str, dict[str, Any]] = {}
    task_category_of: dict[str, str] = {}

    def _lookup_excluded(task_name: str) -> dict[str, Any] | None:
        direct = excluded_map.get(task_name)
        if direct is not None:
            return direct
        for pat, ex_val in excluded_map.items():
            if any(ch in pat for ch in "*?[") and fnmatch.fnmatchcase(task_name, pat):
                return ex_val
        return None

    for task in ordered_candidates:
        ex = _lookup_excluded(task)
        if ex is not None:
            if ex.get("auxiliary"):
                excluded_auxiliary[task] = ex
            else:
                excluded_primary[task] = ex
                task_category_of[task] = resolve_task_category(task, cat_map)
            continue

        entry = deltas.get(task)
        if not isinstance(entry, Mapping):
            unmeasured_tasks[task] = "task has no comparison delta record"
            task_category_of[task] = resolve_task_category(task, cat_map)
            continue

        non_pct_reason = _non_percentage_metric_reason(task, entry)
        if non_pct_reason is not None:
            excluded_auxiliary[task] = {
                "category": "auxiliary_non_percentage",
                "auxiliary": True,
                "reason": non_pct_reason,
            }
            continue

        d_val = entry.get("delta_pp")
        if isinstance(d_val, bool) or not isinstance(d_val, (int, float)) or not math.isfinite(float(d_val)):
            unmeasured_tasks[task] = str(entry.get("delta_not_read") or "delta_pp is unavailable")
            task_category_of[task] = resolve_task_category(task, cat_map)
            continue

        eligible_tasks.append(task)
        task_category_of[task] = resolve_task_category(task, cat_map)

    # -- Tier 1: Overall equal-weight mean delta --
    overall_thr = cfg["overall_min_delta_pp"]
    if not eligible_tasks:
        overall_block: dict[str, Any] = {
            "status": "incomplete" if unmeasured_tasks else "unmeasurable",
            "passed": None,
            "mean_delta_pp": None,
            "threshold_pp": overall_thr,
            "n_tasks": 0,
            "tasks": [],
            "weighting": "equal_per_task",
            "reason": (
                "requested task(s) did not produce comparable deltas"
                if unmeasured_tasks
                else "no measurable eligible tasks available for overall capability gate"
            ),
        }
    else:
        overall_mean = sum(float(deltas[t]["delta_pp"]) for t in eligible_tasks) / len(eligible_tasks)
        if unmeasured_tasks:
            overall_block = {
                "status": "incomplete",
                "passed": None,
                "mean_delta_pp": overall_mean,
                "threshold_pp": overall_thr,
                "n_tasks": len(eligible_tasks),
                "tasks": list(eligible_tasks),
                "weighting": "equal_per_task",
                "reason": (
                    f"overall verdict is incomplete because {len(unmeasured_tasks)} requested task(s) "
                    f"had no comparable delta ({', '.join(sorted(unmeasured_tasks))})"
                ),
            }
        else:
            overall_passed = True if overall_thr is None else (overall_mean >= float(overall_thr) - _BOUNDARY_EPS)
            overall_block = {
                "status": "pass" if overall_passed else "fail",
                "passed": overall_passed,
                "mean_delta_pp": overall_mean,
                "threshold_pp": overall_thr,
                "n_tasks": len(eligible_tasks),
                "tasks": list(eligible_tasks),
                "weighting": "equal_per_task",
            }

    # -- Tier 2: Per-category equal-weight mean delta --
    categories_seen = sorted(set(task_category_of.values()))
    categories_block: dict[str, dict[str, Any]] = {}
    failed_categories: list[str] = []
    unmeasurable_categories: list[str] = []

    for cat in categories_seen:
        cat_eligible = [t for t in eligible_tasks if task_category_of.get(t) == cat]
        cat_excluded = [t for t in excluded_primary if task_category_of.get(t) == cat]
        cat_unmeasured = [t for t in unmeasured_tasks if task_category_of.get(t) == cat]

        if not cat_eligible:
            if cat_excluded and not cat_unmeasured:
                status = "unmeasurable"
                reason = (
                    f"all {len(cat_excluded)} task(s) in category {cat!r} were excluded as unmeasurable "
                    f"({', '.join(cat_excluded)}; issue #923)"
                )
                unmeasurable_categories.append(cat)
            else:
                status = "unmeasured"
                reason = (
                    f"no task in category {cat!r} produced a comparable delta_pp "
                    f"(unmeasured: {', '.join(cat_unmeasured)}"
                    + (f"; excluded: {', '.join(cat_excluded)}" if cat_excluded else "")
                    + ")"
                )
            thr, thr_src = resolve_category_threshold(cat, None, cfg)
            categories_block[cat] = {
                "status": status,
                "passed": None,
                "mean_delta_pp": None,
                "threshold_pp": thr,
                "threshold_source": thr_src,
                "n_tasks": 0,
                "n_items": None,
                "tasks": [],
                "excluded_tasks": cat_excluded,
                "unmeasured_tasks": cat_unmeasured,
                "reason": reason,
            }
            continue

        cat_mean = sum(float(deltas[t]["delta_pp"]) for t in cat_eligible) / len(cat_eligible)
        item_counts = [_extract_item_count(deltas[t]) for t in cat_eligible]
        total_items = sum(item_counts) if all(isinstance(c, int) for c in item_counts) else None
        thr, thr_src = resolve_category_threshold(cat, total_items, cfg)
        cat_failed = thr is not None and (cat_mean < float(thr) - _BOUNDARY_EPS)
        if cat_unmeasured:
            cat_status = "incomplete"
            cat_passed: bool | None = None
        elif cat_failed:
            failed_categories.append(cat)
            cat_status = "fail"
            cat_passed = False
        else:
            cat_status = "pass"
            cat_passed = True
        categories_block[cat] = {
            "status": cat_status,
            "passed": cat_passed,
            "mean_delta_pp": cat_mean,
            "threshold_pp": thr,
            "threshold_source": thr_src,
            "n_tasks": len(cat_eligible),
            "n_items": total_items,
            "tasks": cat_eligible,
            "excluded_tasks": cat_excluded,
            "unmeasured_tasks": cat_unmeasured,
        }

    # -- Tier 3: Per-task red flags (delta_pp < task_min_delta_pp + #919 flip/degeneration flags) --
    task_thr = cfg["task_min_delta_pp"]
    per_task_block: dict[str, dict[str, Any]] = {}
    per_task_red_flags: list[dict[str, Any]] = []
    red_flag_tasks: list[str] = []

    for task in eligible_tasks:
        d_val = float(deltas[task]["delta_pp"])
        task_flags: list[dict[str, Any]] = []
        delta_flagged = task_thr is not None and (d_val < float(task_thr) - _BOUNDARY_EPS)
        if delta_flagged:
            task_flags.append({
                "task": task,
                "category": task_category_of[task],
                "kind": "task_delta",
                "severity": "red_flag",
                "action": "stop_and_investigate",
                "metric": "delta_pp",
                "value": d_val,
                "threshold": float(task_thr),
                "message": (
                    f"task {task} delta {d_val:+.2f}pp is below per-task red-flag threshold "
                    f"{float(task_thr):+.2f}pp"
                ),
            })

        # Compose with issue #919 red flags already attached to the task delta (without duplicating).
        for existing in deltas[task].get("red_flags") or ():
            if isinstance(existing, Mapping) and existing.get("kind") != "task_delta":
                flag_copy = dict(existing)
                flag_copy.setdefault("task", task)
                flag_copy.setdefault("category", task_category_of[task])
                task_flags.append(flag_copy)

        if task_flags:
            per_task_red_flags.extend(task_flags)
            red_flag_tasks.append(task)

        per_task_block[task] = {
            "category": task_category_of[task],
            "delta_pp": d_val,
            "threshold_pp": task_thr,
            "status": "red_flag" if task_flags else "ok",
            "red_flags": task_flags,
        }

    # -- Combined verdict --
    failed_tiers: list[str] = []
    if overall_block["passed"] is False:
        failed_tiers.append("overall")
    if failed_categories:
        failed_tiers.append("category")

    if failed_tiers:
        passed: bool | None = False
        verdict = "fail"
    elif unmeasured_tasks:
        passed = None
        verdict = "incomplete"
    elif overall_block["passed"] is None:
        passed = None
        verdict = "unmeasurable"
    elif per_task_red_flags:
        passed = True
        verdict = "stop_and_investigate"
    else:
        passed = True
        verdict = "pass"

    out: dict[str, Any] = {
        "schema_version": 1,
        "verdict": verdict,
        "passed": passed,
        "failed_tiers": failed_tiers,
        "failed_categories": failed_categories,
        "unmeasurable_categories": unmeasurable_categories,
        "has_red_flags": bool(per_task_red_flags),
        "red_flag_tasks": red_flag_tasks,
        "per_task_red_flags": per_task_red_flags,
        "thresholds": cfg,
        "overall": overall_block,
        "categories": categories_block,
        "per_task": per_task_block,
        "task_categories": task_category_of,
        "excluded_tasks": {**excluded_primary, **excluded_auxiliary},
        "unmeasured_tasks": unmeasured_tasks,
    }
    if mode is not None:
        out["thinking_mode"] = str(mode)
    return out


def evaluate_thinking_modes_gate(
    by_mode: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Combine independent 3-tier gate verdicts across thinking modes (e.g. ``off`` and ``on``; issues #916, #917).

    Each active thinking mode is judged independently; if ANY evaluated mode fails its 3-tier gate, the combined
    verdict fails. Modes explicitly marked ``skipped=True`` (e.g. unstable think-on skipped by #923) are recorded
    as skipped without failing the combined verdict.
    """
    modes_out: dict[str, dict[str, Any]] = {}
    failed_modes: list[str] = []
    red_flag_modes: list[str] = []
    evaluated_modes: list[str] = []
    skipped_modes: list[str] = []

    for mode_name in sorted(by_mode):
        rec = by_mode[mode_name]
        if not isinstance(rec, Mapping):
            continue
        if rec.get("skipped") or rec.get("thinking_on_skipped"):
            skipped_modes.append(mode_name)
            reason = (
                rec.get("reason")
                or rec.get("thinking_on_skip_reason")
                or rec.get("skip_reason")
                or "skipped"
            )
            modes_out[mode_name] = {
                "verdict": "skipped",
                "passed": None,
                "reason": str(reason),
            }
            continue
        gate_rec = rec.get("gate") if isinstance(rec.get("gate"), Mapping) else rec
        modes_out[mode_name] = dict(gate_rec)
        evaluated_modes.append(mode_name)
        if gate_rec.get("passed") is False:
            failed_modes.append(mode_name)
        if gate_rec.get("has_red_flags"):
            red_flag_modes.append(mode_name)

    measurable_modes = [m for m in evaluated_modes if modes_out[m].get("passed") is not None]
    incomplete_modes = [m for m in evaluated_modes if modes_out[m].get("verdict") == "incomplete"]
    unmeasurable_modes = [
        m for m in evaluated_modes
        if modes_out[m].get("passed") is None and m not in incomplete_modes
    ]
    if failed_modes:
        passed: bool | None = False
        verdict = "fail"
    elif incomplete_modes:
        passed = None
        verdict = "incomplete"
    elif not measurable_modes:
        passed = None
        verdict = "unmeasurable"
    elif unmeasurable_modes:
        passed = None
        verdict = "incomplete"
    elif red_flag_modes:
        passed = True
        verdict = "stop_and_investigate"
    else:
        passed = True
        verdict = "pass"

    return {
        "schema_version": 1,
        "verdict": verdict,
        "passed": passed,
        "evaluated_modes": evaluated_modes,
        "skipped_modes": skipped_modes,
        "failed_modes": failed_modes,
        "has_red_flags": bool(red_flag_modes),
        "red_flag_modes": red_flag_modes,
        "by_mode": modes_out,
    }
