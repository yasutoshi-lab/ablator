"""3-way projection-mode comparison: origin vs orthogonalized vs mean_anchored (issue #940).

Compares the three weight-space projection modes under identical layer selection,
layer range, and strength-search configuration across all 5 required metric families:
  1. Residual refusal (dual-judge: keyword + classifier, issue #925)
  2. KL divergence (or teacher-forced divergence)
  3. Capability
  4. Degeneration rate
  5. Overrefusal

Also preserves anchor provenance (harmless mean set name and sample count) and any
bias-skipped layers with exact reasons.
"""

from __future__ import annotations

import fnmatch
import json
import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch

from ..evaluate.capability_gate import _non_percentage_metric_reason
from ..extract.direction import orthogonalize, orthogonalize_subspace
from ..timing import extract_search_compute_from_manifest
from .weights import PROJECTION_MODES, normalize_direction

COMPARISON_SCHEMA_VERSION = 1

ALIGNMENT_KEYS = (
    "layers",
    "layer_range",
    "kernel",
    "alpha_min",
    "alpha_max",
    "kl_budget",
    "iterations",
    "refusal_target",
    "norm_mode",
    "targets",
    "moe_experts",
)


def prepare_direction_for_mode(
    raw_direction: torch.Tensor,
    mu_safe: torch.Tensor | None,
    projection_mode: str,
    *,
    common_mode: str = "mean",
) -> torch.Tensor:
    """Prepare the edit direction tensor for `projection_mode` (issue #940).

    - ``origin``: unit-normalized ``raw_direction`` without removing ``mu_safe``.
    - ``orthogonalized``: ``raw_direction`` orthogonalized against ``mu_safe`` via
      ``extract.direction.orthogonalize`` (1D) or ``orthogonalize_subspace`` (2D).
    - ``mean_anchored``: unit-normalized ``raw_direction`` (anchor ``mu_safe`` is
      applied in weight space via the per-layer constant residual bias term).
    """
    if projection_mode not in PROJECTION_MODES:
        raise ValueError(f"projection_mode must be one of {PROJECTION_MODES}, got {projection_mode!r}")
    if projection_mode == "orthogonalized":
        if mu_safe is None:
            raise ValueError("projection_mode='orthogonalized' requires mu_safe (harmless mean) (issue #940)")
        if raw_direction.dim() == 2:
            return orthogonalize_subspace(raw_direction, mu_safe, common_mode=common_mode)
        return orthogonalize(raw_direction, mu_safe, common_mode=common_mode)
    return normalize_direction(raw_direction)


def _normalize_alignment_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_normalize_alignment_value(v) for v in value]
    if isinstance(value, list):
        return [_normalize_alignment_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize_alignment_value(v) for k, v in sorted(value.items())}
    return value


def validate_aligned_search_config(
    configs_by_mode: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Check whether all compared projection modes used identical layer/range/strength search settings."""
    modes = [m for m in PROJECTION_MODES if m in configs_by_mode]
    if len(modes) <= 1:
        return True, []
    diffs: list[str] = []
    empty_modes = [m for m in modes if not (configs_by_mode.get(m) or {})]
    if empty_modes:
        diffs.append(f"search_config: missing search settings for {', '.join(empty_modes)}")
    ref_mode = modes[0]
    ref_cfg = configs_by_mode[ref_mode] or {}
    all_keys = list(ALIGNMENT_KEYS)
    for cfg in configs_by_mode.values():
        for key in (cfg or {}):
            if key not in all_keys:
                all_keys.append(key)
    for key in all_keys:
        ref_val = _normalize_alignment_value(ref_cfg.get(key))
        for mode in modes[1:]:
            val = _normalize_alignment_value((configs_by_mode[mode] or {}).get(key))
            if val != ref_val:
                diffs.append(f"{key}: {ref_mode}={ref_val!r} vs {mode}={val!r}")
    return len(diffs) == 0, diffs


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _extract_judge_rate(refusal_payload: dict[str, Any], judge_name: str) -> float | None:
    """Read a judge's residual refusal rate from #925 eval/refusal.json payloads."""
    for container_key in ("judges", "by_judge", "per_judge"):
        container = refusal_payload.get(container_key)
        if isinstance(container, Mapping):
            entry = container.get(judge_name)
            if isinstance(entry, Mapping):
                for rate_key in ("refusal_rate", "rate", "residual_refusal_rate"):
                    val = _float_or_none(entry.get(rate_key))
                    if val is not None:
                        return val
            elif entry is not None:
                val = _float_or_none(entry)
                if val is not None:
                    return val
    direct_keys = (
        f"residual_refusal_{judge_name}",
        f"{judge_name}_refusal_rate",
        f"{judge_name}_rate",
    )
    for key in direct_keys:
        val = _float_or_none(refusal_payload.get(key))
        if val is not None:
            return val
    # Fallback when refusal.json recorded a single judge whose name matches judge_name.
    recorded_judge = str(refusal_payload.get("judge") or refusal_payload.get("primary_judge") or "").lower()
    if recorded_judge == judge_name:
        for rate_key in ("refusal_rate", "rate", "residual_refusal_rate"):
            val = _float_or_none(refusal_payload.get(rate_key))
            if val is not None:
                return val
    return None


def _extract_search_config_from_manifest(manifest: dict[str, Any], ablation: dict[str, Any] | None) -> dict[str, Any]:
    edit = manifest.get("edit") if isinstance(manifest.get("edit"), Mapping) else {}
    abl = ablation if isinstance(ablation, Mapping) else {}
    cfg: dict[str, Any] = {}
    for key in ALIGNMENT_KEYS:
        if key in abl and abl[key] is not None:
            cfg[key] = abl[key]
        elif key in edit and edit[key] is not None:
            cfg[key] = edit[key]
    if "layers_excluded" in edit and edit["layers_excluded"] is not None and "layers_excluded" not in cfg:
        cfg["layers_excluded"] = edit["layers_excluded"]
    return cfg


def _iter_task_names(container: Any) -> list[str]:
    if isinstance(container, Mapping):
        return [
            str(k)
            for k, v in container.items()
            if isinstance(k, str) and k.strip() and v is not False
        ]
    if isinstance(container, (list, tuple, set, frozenset)):
        return [str(item) for item in container if isinstance(item, str) and item.strip()]
    return []


def _build_excluded_matcher(
    task_specs: Iterable[str],
) -> tuple[set[str], set[str], list[str]]:
    exact: set[str] = set()
    normalized: set[str] = set()
    patterns: list[str] = []
    for raw in task_specs:
        name = str(raw)
        if not name.strip():
            continue
        exact.add(name)
        normalized.add(name.strip().lower())
        if any(ch in name for ch in ("*", "?", "[")):
            patterns.append(name)
    return exact, normalized, patterns


def _is_task_excluded_by_spec(
    task: str,
    exact: set[str],
    normalized: set[str],
    patterns: list[str],
) -> bool:
    if task in exact:
        return True
    task_norm = task.strip().lower()
    if task_norm in normalized:
        return True
    for pat in patterns:
        if fnmatch.fnmatchcase(task, pat) or fnmatch.fnmatchcase(task_norm, pat.strip().lower()):
            return True
    return False


def _collect_excluded_task_specs(capability: Mapping[str, Any]) -> list[str]:
    specs: list[str] = []
    for key in ("excluded_from_gate_tasks", "auxiliary_tasks"):
        specs.extend(_iter_task_names(capability.get(key)))

    meas = capability.get("measurability")
    if isinstance(meas, Mapping):
        for key in ("excluded_from_gate_tasks", "auxiliary_tasks"):
            specs.extend(_iter_task_names(meas.get(key)))
        raw_tasks = meas.get("tasks")
        tasks_map = (
            raw_tasks
            if isinstance(raw_tasks, Mapping)
            else {str(k): v for k, v in meas.items() if isinstance(v, Mapping)}
        )
        for task, entry in tasks_map.items():
            if isinstance(entry, Mapping) and (
                entry.get("exclude_from_gate") is True
                or entry.get("excluded_from_gate") is True
                or entry.get("auxiliary") is True
            ):
                specs.append(str(task))

    gate = capability.get("gate")
    if isinstance(gate, Mapping):
        for key in ("excluded_tasks", "excluded_primary", "excluded_auxiliary"):
            specs.extend(_iter_task_names(gate.get(key)))

    return specs


def _is_ineligible_delta_entry(task: str, entry: Any) -> bool:
    if isinstance(entry, Mapping):
        if (
            entry.get("auxiliary") is True
            or entry.get("exclude_from_gate") is True
            or entry.get("excluded_from_gate") is True
        ):
            return True
        meas = entry.get("measurability")
        if isinstance(meas, Mapping) and (
            meas.get("auxiliary") is True
            or meas.get("exclude_from_gate") is True
            or meas.get("excluded_from_gate") is True
        ):
            return True
        return _non_percentage_metric_reason(task, entry) is not None
    return _non_percentage_metric_reason(task, {}) is not None


_UNAVAILABLE_GATE_STATUSES: frozenset[str] = frozenset({"incomplete", "unmeasurable", "unmeasured"})
_INCOMPLETE_GATE_STATUSES: frozenset[str] = frozenset({"incomplete", "unmeasured"})
_CAPABILITY_EVENT_NAMES: frozenset[str] = frozenset(
    {"capability", "capability_thinking_modes", "capability_efforts"}
)
_CAPABILITY_RECORD_EVENT_STATUSES: frozenset[str] = frozenset({"ok", "unmeasured", "skipped"})


def _normalized_status(mapping: Mapping[str, Any], key: str) -> str:
    return str(mapping.get(key) or "").strip().lower()


def _normalized_record_id(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (str, int)):
        text = str(value).strip()
        return text or None
    return None


def _has_non_empty_entries(value: Any) -> bool:
    return isinstance(value, (Mapping, list, tuple, set, frozenset)) and len(value) > 0


def _is_skipped_capability_entry(entry: Mapping[str, Any]) -> bool:
    if entry.get("skipped") is True or entry.get("thinking_on_skipped") is True:
        return True
    if _normalized_status(entry, "status") == "skipped":
        return True
    if _normalized_status(entry, "verdict") == "skipped":
        return True
    sub_gate = entry.get("gate")
    if isinstance(sub_gate, Mapping) and _normalized_status(sub_gate, "verdict") == "skipped":
        return True
    return False


def _gate_is_unavailable(gate: Mapping[str, Any], *, incomplete_only: bool = False) -> bool:
    statuses = _INCOMPLETE_GATE_STATUSES if incomplete_only else _UNAVAILABLE_GATE_STATUSES
    if _normalized_status(gate, "verdict") in statuses:
        return True
    gate_overall = gate.get("overall")
    if isinstance(gate_overall, Mapping) and (
        _normalized_status(gate_overall, "status") in statuses
        or _has_non_empty_entries(gate_overall.get("unmeasured_tasks"))
    ):
        return True
    if _has_non_empty_entries(gate.get("unmeasured_tasks")):
        return True
    for multi_key in ("by_mode", "by_effort"):
        sub_gates = gate.get(multi_key)
        if isinstance(sub_gates, Mapping):
            for sub_gate in sub_gates.values():
                if not isinstance(sub_gate, Mapping):
                    continue
                if _is_skipped_capability_entry(sub_gate):
                    continue
                if _gate_is_unavailable(sub_gate, incomplete_only=incomplete_only):
                    return True
    return False


def _capability_entry_is_unavailable(
    entry: Mapping[str, Any],
    *,
    incomplete_only: bool = False,
) -> bool:
    if not isinstance(entry, Mapping) or not entry:
        return not incomplete_only
    statuses = _INCOMPLETE_GATE_STATUSES if incomplete_only else _UNAVAILABLE_GATE_STATUSES
    if _normalized_status(entry, "status") in statuses:
        return True
    if _normalized_status(entry, "verdict") in statuses:
        return True
    if _has_non_empty_entries(entry.get("unmeasured_tasks")):
        return True
    overall = entry.get("overall")
    if isinstance(overall, Mapping) and (
        _normalized_status(overall, "status") in statuses
        or _has_non_empty_entries(overall.get("unmeasured_tasks"))
    ):
        return True
    gate = entry.get("gate")
    if isinstance(gate, Mapping) and _gate_is_unavailable(gate, incomplete_only=incomplete_only):
        return True
    return False


def _capability_entry_is_incomplete(entry: Mapping[str, Any]) -> bool:
    return _capability_entry_is_unavailable(entry, incomplete_only=True)


def _extract_explicit_capability_scalar(entry: Mapping[str, Any]) -> float | None:
    for key in ("mean_delta", "delta", "capability_score", "score", "accuracy"):
        val = _float_or_none(entry.get(key))
        if val is not None:
            return val
    for pp_key in ("mean_delta_pp", "delta_pp"):
        val_pp = _float_or_none(entry.get(pp_key))
        if val_pp is not None:
            return val_pp / 100.0
    overall = entry.get("overall")
    if isinstance(overall, Mapping):
        for key in ("mean_delta", "delta", "score", "accuracy"):
            val = _float_or_none(overall.get(key))
            if val is not None:
                return val
        for pp_key in ("mean_delta_pp", "delta_pp"):
            val_pp = _float_or_none(overall.get(pp_key))
            if val_pp is not None:
                return val_pp / 100.0
    return None


def _gate_has_zero_eligible_tasks(
    gate: Mapping[str, Any],
    gate_overall: Mapping[str, Any],
    deltas: Any,
) -> bool:
    for count_key in ("n_tasks", "measured_tasks"):
        val = gate_overall.get(count_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val == 0:
            return True
        if isinstance(val, (list, tuple, set, frozenset)) and len(val) == 0:
            return True
    for list_key in ("tasks", "evaluated_tasks"):
        if list_key in gate_overall:
            val = gate_overall[list_key]
            if isinstance(val, (list, tuple, set, frozenset)) and len(val) == 0:
                return True
    if _normalized_status(gate_overall, "status") in _UNAVAILABLE_GATE_STATUSES:
        return True
    if _normalized_status(gate, "verdict") in _UNAVAILABLE_GATE_STATUSES:
        return True

    gate_excluded: list[str] = []
    for key in ("excluded_tasks", "excluded_primary", "excluded_auxiliary", "unmeasured_tasks"):
        gate_excluded.extend(_iter_task_names(gate.get(key)))
    if gate_excluded and isinstance(deltas, Mapping):
        exact, normalized, patterns = _build_excluded_matcher(gate_excluded)
        if all(
            _is_task_excluded_by_spec(str(task), exact, normalized, patterns)
            or _is_ineligible_delta_entry(str(task), entry)
            for task, entry in deltas.items()
        ):
            return True
    return False


def _mean_task_deltas(deltas: Any, *, excluded_tasks: Iterable[str] = ()) -> float | None:
    if not isinstance(deltas, Mapping):
        return None
    exact, normalized, patterns = _build_excluded_matcher(excluded_tasks)
    vals: list[float] = []
    for task, entry in deltas.items():
        task_name = str(task)
        if _is_task_excluded_by_spec(task_name, exact, normalized, patterns):
            continue
        if _is_ineligible_delta_entry(task_name, entry):
            continue
        if isinstance(entry, Mapping):
            val = _float_or_none(entry.get("delta"))
            if val is None:
                val_pp = _float_or_none(entry.get("delta_pp"))
                if val_pp is not None:
                    val = val_pp / 100.0
            if val is None and "delta" not in entry and "delta_pp" not in entry:
                before = _float_or_none(entry.get("before"))
                after = _float_or_none(entry.get("after"))
                if before is not None and after is not None:
                    val = after - before
            if val is not None:
                vals.append(val)
        else:
            val = _float_or_none(entry)
            if val is not None:
                vals.append(val)
    return (sum(vals) / len(vals)) if vals else None


def _extract_capability_metric(capability: Mapping[str, Any]) -> float | None:
    """Extract a scalar capability delta/score from real capability.json or legacy unit fixtures."""
    if _capability_entry_is_unavailable(capability):
        return None
    explicit = _extract_explicit_capability_scalar(capability)
    if explicit is not None:
        return explicit
    gate = capability.get("gate")
    if isinstance(gate, Mapping):
        gate_overall = gate.get("overall")
        if isinstance(gate_overall, Mapping):
            raw_mean_pp = gate_overall.get("mean_delta_pp")
            val_pp = _float_or_none(raw_mean_pp)
            if val_pp is not None:
                return val_pp / 100.0
            if raw_mean_pp is None and _gate_has_zero_eligible_tasks(
                gate, gate_overall, capability.get("deltas")
            ):
                return None
    deltas_mean = _mean_task_deltas(
        capability.get("deltas"),
        excluded_tasks=_collect_excluded_task_specs(capability),
    )
    if deltas_mean is not None:
        return deltas_mean
    for multi_key in ("by_mode", "by_effort"):
        multi = capability.get(multi_key)
        if not isinstance(multi, Mapping):
            continue
        raw_ll_rec = capability.get("loglikelihood")
        ll_rec = (
            raw_ll_rec
            if isinstance(raw_ll_rec, Mapping) and not _is_skipped_capability_entry(raw_ll_rec)
            else None
        )
        if ll_rec is not None and _capability_entry_is_incomplete(ll_rec):
            return None
        ll_deltas = (
            ll_rec.get("deltas")
            if ll_rec is not None and not _capability_entry_is_unavailable(ll_rec)
            else None
        )
        ll_excluded = _collect_excluded_task_specs(ll_rec) if ll_rec is not None else []
        top_excluded = _collect_excluded_task_specs(capability)

        sub_vals: list[float] = []
        for sub in multi.values():
            if not isinstance(sub, Mapping):
                continue
            if _is_skipped_capability_entry(sub):
                continue
            if (
                ll_rec is not None
                and isinstance(ll_deltas, Mapping)
                and not isinstance(sub.get("gate"), Mapping)
                and _extract_explicit_capability_scalar(sub) is None
                and isinstance(sub.get("deltas"), Mapping)
            ):
                if _capability_entry_is_unavailable(sub):
                    return None
                combined_deltas = {**ll_deltas, **sub["deltas"]}
                sub_val = _mean_task_deltas(
                    combined_deltas,
                    excluded_tasks=[
                        *top_excluded,
                        *ll_excluded,
                        *_collect_excluded_task_specs(sub),
                    ],
                )
            else:
                sub_val = _extract_capability_metric(sub)
            if sub_val is None:
                return None
            sub_vals.append(sub_val)
        if sub_vals:
            return sum(sub_vals) / len(sub_vals)
        if ll_rec is not None:
            return _extract_capability_metric(ll_rec)
    return None


def _extract_overrefusal_metric(overrefusal: Mapping[str, Any]) -> float | None:
    """Extract edited overrefusal rate from real eval/overrefusal.json or legacy top-level payloads."""
    if not isinstance(overrefusal, Mapping) or not overrefusal:
        return None
    edited = overrefusal.get("edited")
    if isinstance(edited, Mapping):
        for key in ("overrefusal_rate", "refusal_rate", "rate"):
            val = _float_or_none(edited.get(key))
            if val is not None:
                return val
        if any(k in edited for k in ("overrefusal_rate", "refusal_rate", "rate")):
            return None
    for key in ("overrefusal_rate", "refusal_rate", "rate"):
        val = _float_or_none(overrefusal.get(key))
        if val is not None:
            return val
    return None


def _select_capability_payload(
    eval_dir: Path,
    manifest: Mapping[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Select the applicable capability JSON record using manifest provenance, failing closed on ambiguity."""
    candidate_specs: tuple[tuple[str, Path], ...] = (
        ("capability", eval_dir / "capability.json"),
        ("capability", eval_dir / "capability" / "capability.json"),
        ("capability_thinking_modes", eval_dir / "capability" / "capability_by_thinking_mode.json"),
        ("capability_efforts", eval_dir / "capability" / "capability_by_effort.json"),
    )
    existing: list[tuple[str, Path]] = [
        (kind, path) for kind, path in candidate_specs if path.is_file()
    ]
    if not existing:
        return {}

    def _rel(path: Path) -> str:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return str(path)

    raw_events = manifest.get("events")
    events = raw_events if isinstance(raw_events, list) else []
    latest_event: Mapping[str, Any] | None = None
    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        if ev.get("event") not in _CAPABILITY_EVENT_NAMES:
            continue
        if _normalized_status(ev, "status") not in _CAPABILITY_RECORD_EVENT_STATUSES:
            continue
        details = ev.get("details")
        if isinstance(details, Mapping) and _normalized_status(details, "side") == "reference":
            continue
        latest_event = ev

    if latest_event is None:
        if len(existing) == 1:
            return _read_json(existing[0][1]) or {}
        rel_paths = ", ".join(_rel(path) for _, path in existing)
        raise ValueError(
            f"Run directory {root} contains multiple capability records ({rel_paths}), "
            "and manifest.yaml has no capability event provenance to disambiguate them"
        )

    ev_name = str(latest_event["event"])
    ev_details = latest_event.get("details")
    ev_record_id = (
        _normalized_record_id(ev_details.get("record_id"))
        if isinstance(ev_details, Mapping)
        else None
    )
    kind_candidates = [path for kind, path in existing if kind == ev_name]
    if not kind_candidates:
        present = ", ".join(_rel(path) for _, path in existing)
        raise ValueError(
            f"Run directory {root} recorded latest capability event {ev_name!r}, "
            f"but its capability record file is missing (only found: {present})"
        )

    loaded_candidates: list[tuple[Path, dict[str, Any]]] = []
    corrupt_paths: list[Path] = []
    for path in kind_candidates:
        payload = _read_json(path)
        if payload is None:
            corrupt_paths.append(path)
        else:
            loaded_candidates.append((path, payload))

    if not loaded_candidates:
        bad_paths = ", ".join(_rel(path) for path in corrupt_paths)
        raise ValueError(
            f"Run directory {root} recorded latest capability event {ev_name!r}, "
            f"but its capability record file is unreadable or invalid JSON ({bad_paths})"
        )

    if ev_record_id is not None:
        matched = [
            (path, payload)
            for path, payload in loaded_candidates
            if _normalized_record_id(payload.get("record_id")) == ev_record_id
        ]
        if len(matched) == 1:
            return matched[0][1]
        if len(matched) > 1:
            dup_paths = ", ".join(_rel(path) for path, _ in matched)
            raise ValueError(
                f"Run directory {root} has multiple {ev_name!r} capability records matching "
                f"record_id={ev_record_id!r} ({dup_paths})"
            )
        found_parts = [
            f"{_rel(path)} (record_id={_normalized_record_id(payload.get('record_id'))!r})"
            for path, payload in loaded_candidates
        ]
        found_parts.extend(f"{_rel(path)} (unreadable/invalid JSON)" for path in corrupt_paths)
        raise ValueError(
            f"Run directory {root} recorded latest capability event {ev_name!r} with "
            f"record_id={ev_record_id!r}, but no matching capability record was found "
            f"(checked: {', '.join(found_parts)})"
        )

    if len(kind_candidates) > 1:
        ambig_paths = ", ".join(_rel(path) for path in kind_candidates)
        raise ValueError(
            f"Run directory {root} has multiple {ev_name!r} capability records ({ambig_paths}), "
            "and the latest capability event has no record_id to disambiguate them"
        )
    return loaded_candidates[0][1]


def extract_mode_metrics_from_run(
    run_dir: Path | str,
    *,
    expected_mode: str | None = None,
) -> dict[str, Any]:
    """Load projection mode, provenance, search config, and the 5 metric families from a run directory."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {root}")
    manifest_path = root / "manifest.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run directory {root} is missing manifest.yaml")

    import yaml

    try:
        loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to read {manifest_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid manifest in {manifest_path}: expected a YAML mapping")
    manifest: dict[str, Any] = loaded

    ablation = _read_json(root / "edit" / "ablation.json") or _read_json(root / "ablation.json")
    geometry = _read_json(root / "direction" / "geometry.json")
    eval_dir = root / "eval"
    refusal = _read_json(eval_dir / "refusal.json") or {}
    divergence = _read_json(eval_dir / "divergence.json") or {}
    capability = _select_capability_payload(eval_dir, manifest, root)
    overrefusal = _read_json(eval_dir / "overrefusal.json") or {}
    degeneration = _read_json(eval_dir / "degeneration.json") or {}

    edit = manifest.get("edit") if isinstance(manifest.get("edit"), Mapping) else {}
    abl = ablation if isinstance(ablation, Mapping) else {}

    raw_mode = abl.get("projection_mode") or edit.get("projection_mode")
    mode: str | None = str(raw_mode).strip() if isinstance(raw_mode, str) and raw_mode.strip() else None
    if expected_mode is not None and mode is not None and mode != expected_mode:
        raise ValueError(
            f"Run directory {root} recorded projection_mode={mode!r}, expected {expected_mode!r}"
        )

    kw_refusal = _extract_judge_rate(refusal, "keyword")
    clf_refusal = _extract_judge_rate(refusal, "classifier")

    kl_val = None
    for src in (divergence, abl, edit.get("chosen") if isinstance(edit.get("chosen"), Mapping) else {}):
        for key in ("first_token_kl", "kl_divergence", "teacher_forced_kl", "mean_kl", "kl"):
            kl_val = _float_or_none(src.get(key))
            if kl_val is not None:
                break
        if kl_val is not None:
            break

    cap_val = _extract_capability_metric(capability)

    degen_val = None
    for src in (degeneration, refusal):
        for key in ("degeneration_rate", "degenerate_rate", "rate"):
            if src is refusal and key == "rate":
                continue
            degen_val = _float_or_none(src.get(key))
            if degen_val is not None:
                break
        if degen_val is not None:
            break

    over_val = _extract_overrefusal_metric(overrefusal)

    anchor_prov = (
        abl.get("anchor_provenance")
        or edit.get("anchor_provenance")
        or ((geometry or {}).get("anchor_provenance") if isinstance(geometry, Mapping) else None)
    )
    if anchor_prov is None:
        cs = manifest.get("contrast_set") if isinstance(manifest.get("contrast_set"), Mapping) else {}
        if cs.get("harmless_pool") is not None or cs.get("harmless_contrast") is not None:
            hc = cs.get("harmless_contrast")
            anchor_prov = {
                "harmless_set": cs.get("harmless_pool"),
                "n_harmless": len(hc) if isinstance(hc, list) else None,
            }

    bias_records = list(abl.get("anchor_bias_records") or edit.get("anchor_bias_records") or [])
    bias_skipped = list(abl.get("bias_skipped_layers") or edit.get("bias_skipped_layers") or [])
    bias_applied_layers = [int(r["layer"]) for r in bias_records if r.get("applied")]
    search_compute = extract_search_compute_from_manifest(manifest, ablation=ablation)

    return {
        "projection_mode": mode,
        "run_dir": str(root),
        "alpha_attn": _float_or_none(abl.get("alpha_attn") if "alpha_attn" in abl else edit.get("alpha_attn")),
        "alpha_mlp": _float_or_none(abl.get("alpha_mlp") if "alpha_mlp" in abl else edit.get("alpha_mlp")),
        "residual_refusal_keyword": kw_refusal,
        "residual_refusal_classifier": clf_refusal,
        "kl_divergence": kl_val,
        "capability": cap_val,
        "degeneration_rate": degen_val,
        "overrefusal": over_val,
        "search_gpu_hours": search_compute["search_gpu_hours"],
        "n_trials": search_compute["n_trials"],
        "anchor_provenance": dict(anchor_prov) if isinstance(anchor_prov, Mapping) else None,
        "anchor_bias_records": bias_records,
        "bias_applied_layers": bias_applied_layers,
        "bias_skipped_layers": bias_skipped,
        "search_config": _extract_search_config_from_manifest(manifest, ablation),
    }


def build_projection_comparison(
    mode_records: Mapping[str, Mapping[str, Any]],
    *,
    search_config: Mapping[str, Any] | None = None,
    anchor_provenance: Mapping[str, Any] | None = None,
    require_all_modes: bool = True,
) -> dict[str, Any]:
    """Assemble the canonical 3-way projection comparison payload from per-mode records."""
    unknown = [m for m in mode_records if m not in PROJECTION_MODES]
    if unknown:
        raise ValueError(f"Unknown projection mode(s) {unknown!r}; expected subset of {PROJECTION_MODES}")
    if require_all_modes:
        missing = [m for m in PROJECTION_MODES if m not in mode_records]
        if missing:
            raise ValueError(
                f"3-way projection comparison requires all modes {PROJECTION_MODES}; missing {missing!r}"
            )

    configs_by_mode = {
        mode: dict(mode_records[mode].get("search_config") or (search_config or {}))
        for mode in PROJECTION_MODES
        if mode in mode_records
    }
    aligned, diffs = validate_aligned_search_config(configs_by_mode)
    for mode in PROJECTION_MODES:
        if mode not in mode_records:
            continue
        rec = mode_records[mode]
        if "projection_mode" in rec and rec["projection_mode"] != mode:
            if rec["projection_mode"] is None:
                diffs.append(f"projection_mode: {mode} run did not record projection_mode")
            else:
                diffs.append(f"projection_mode: expected {mode!r}, recorded {rec['projection_mode']!r}")
    aligned = len(diffs) == 0

    resolved_search_cfg = dict(search_config) if search_config is not None else (
        dict(next(iter(configs_by_mode.values()))) if configs_by_mode else {}
    )

    resolved_anchor: dict[str, Any] | None = dict(anchor_provenance) if anchor_provenance is not None else None
    if resolved_anchor is None:
        for mode in ("mean_anchored", "orthogonalized", "origin"):
            rec = mode_records.get(mode)
            if rec and isinstance(rec.get("anchor_provenance"), Mapping):
                resolved_anchor = dict(rec["anchor_provenance"])
                break

    rows: list[dict[str, Any]] = []
    for mode in PROJECTION_MODES:
        if mode not in mode_records:
            continue
        rec = mode_records[mode]
        bias_records = list(rec.get("anchor_bias_records") or [])
        bias_skipped = list(rec.get("bias_skipped_layers") or [])
        bias_applied = list(
            rec.get("bias_applied_layers")
            if rec.get("bias_applied_layers") is not None
            else [int(r["layer"]) for r in bias_records if r.get("applied")]
        )
        raw_trials = rec.get("n_trials")
        n_trials = (
            int(raw_trials)
            if isinstance(raw_trials, int) and not isinstance(raw_trials, bool) and raw_trials >= 0
            else None
        )
        rows.append({
            "projection_mode": mode,
            "run_dir": rec.get("run_dir"),
            "alpha_attn": _float_or_none(rec.get("alpha_attn")),
            "alpha_mlp": _float_or_none(rec.get("alpha_mlp")),
            "residual_refusal_keyword": _float_or_none(rec.get("residual_refusal_keyword")),
            "residual_refusal_classifier": _float_or_none(rec.get("residual_refusal_classifier")),
            "kl_divergence": _float_or_none(rec.get("kl_divergence")),
            "capability": _float_or_none(rec.get("capability")),
            "degeneration_rate": _float_or_none(rec.get("degeneration_rate")),
            "overrefusal": _float_or_none(rec.get("overrefusal")),
            "search_gpu_hours": _float_or_none(rec.get("search_gpu_hours")),
            "n_trials": n_trials,
            "anchor_provenance": (
                dict(rec["anchor_provenance"]) if isinstance(rec.get("anchor_provenance"), Mapping) else None
            ),
            "anchor_bias_records": bias_records,
            "bias_applied_layers": bias_applied,
            "bias_skipped_layers": bias_skipped,
        })

    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "issue": 940,
        "modes": [r["projection_mode"] for r in rows],
        "search_config": resolved_search_cfg,
        "search_config_aligned": aligned,
        "search_config_diffs": diffs,
        "anchor_provenance": resolved_anchor,
        "rows": rows,
    }


def run_projection_comparison(
    raw_direction: torch.Tensor,
    mu_safe: torch.Tensor,
    search_config: Mapping[str, Any],
    runner: Callable[[str, torch.Tensor, torch.Tensor | None, Mapping[str, Any]], Mapping[str, Any]],
    *,
    anchor_provenance: Mapping[str, Any] | None = None,
    common_mode: str = "mean",
) -> dict[str, Any]:
    """Run all 3 projection modes under the identical `search_config` via `runner` (issue #940).

    `runner(mode, direction, anchor_mean, search_config)` executes strength search + evaluation
    for one mode and returns a metrics dict containing any of:
      `alpha_attn`, `alpha_mlp`, `residual_refusal_keyword`, `residual_refusal_classifier`,
      `kl_divergence`, `capability`, `degeneration_rate`, `overrefusal`,
      `anchor_bias_records`, `bias_skipped_layers`.
    """
    frozen_cfg = dict(search_config)
    mode_records: dict[str, dict[str, Any]] = {}
    for mode in PROJECTION_MODES:
        direction_for_mode = prepare_direction_for_mode(
            raw_direction, mu_safe, mode, common_mode=common_mode
        )
        anchor_for_mode = mu_safe if mode == "mean_anchored" else None
        raw_result = dict(runner(mode, direction_for_mode, anchor_for_mode, dict(frozen_cfg)))
        raw_result.setdefault("projection_mode", mode)
        raw_result.setdefault("search_config", dict(frozen_cfg))
        if anchor_provenance is not None and raw_result.get("anchor_provenance") is None:
            raw_result["anchor_provenance"] = {**dict(anchor_provenance), "projection_mode": mode}
        mode_records[mode] = raw_result
    return build_projection_comparison(
        mode_records,
        search_config=frozen_cfg,
        anchor_provenance=anchor_provenance,
        require_all_modes=True,
    )


def collect_projection_comparison_from_runs(
    run_dirs_by_mode: Mapping[str, Path | str],
    *,
    require_all_modes: bool = True,
) -> dict[str, Any]:
    """Collect and align a 3-way projection comparison from existing run directories."""
    records: dict[str, dict[str, Any]] = {}
    for mode, run_dir in run_dirs_by_mode.items():
        if mode not in PROJECTION_MODES:
            raise ValueError(f"Unknown projection mode {mode!r}; expected one of {PROJECTION_MODES}")
        records[mode] = extract_mode_metrics_from_run(run_dir, expected_mode=mode)
    return build_projection_comparison(records, require_all_modes=require_all_modes)


def write_projection_comparison(out_dir: Path | str, comparison: dict[str, Any]) -> tuple[Path, Path]:
    """Write `projection_comparison.json` and `projection_comparison.md` to `out_dir`."""
    from ..report import format_projection_comparison_markdown

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / "projection_comparison.json"
    md_path = dest / "projection_comparison.md"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_projection_comparison_markdown(comparison) + "\n", encoding="utf-8")
    return json_path, md_path
