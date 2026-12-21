"""Two-stage capability screening and candidate ranking for heavy-eval handoff (issue #915).

Filters edited-model candidates before expensive multi-day evaluations (e.g. Terminal-Bench 2.1 via
Harbor, SciCode / AA-LCR / IFBench via EvalScope):
1. Stage 1 (likelihood suite): runs on ALL candidates, reusing the base capability cache (#918) and
   3-tier pass/fail gate (#917).
2. Stage 2 (short-generation suite): runs ONLY on candidates that pass Stage 1, supporting dual
   thinking-mode evaluation (#916), explicit unsafe code-execution confirmation + location logging
   for ``humaneval`` / ``mbpp``, and optional ``bfcl`` hook via ``ablator agentic --runner bfcl``.
3. Ranking & anti-selection-bias guard: ranks candidates that pass BOTH Stage 1 and Stage 2 by
   residual refusal rate (lower is better) and capability overall delta vs base (higher is better),
   selecting the top ``k`` (default 2) for heavy evaluation. Every screening record carries
   ``screening_only=True`` and ``not_for_final_reporting=True`` so scores used to select winners are
   never reported directly as final benchmark numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import yaml

from ..config import CODE_EXECUTION_TASKS, VALID_CODE_EXECUTION_LOCATIONS

VALID_EVAL_PURPOSES: tuple[str, ...] = ("screening", "final_report")
HEAVY_EVAL_HARNESSES: tuple[str, ...] = ("evalscope", "harbor")

SELECTION_BIAS_WARNING = (
    "Screening-only measurement used to filter/rank edited candidates (and/or evaluated with --limit). "
    "DO NOT report these scores directly as final benchmark numbers due to selection bias and "
    "subsampling variance; re-evaluate selected candidates on full benchmarks without --limit and "
    "proceed to heavy evaluation (evalscope / harbor) (issue #915)."
)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def build_limit_provenance(
    *,
    purpose: str,
    limit: int | None = None,
    task_limits: Mapping[str, int] | None = None,
    task_limit_groups: Sequence[Mapping[str, Any]] | None = None,
    suite_name: str | None = None,
) -> dict[str, Any]:
    """Build explicit provenance distinguishing screening-limited runs from final-report runs (issue #915)."""
    norm_purpose = str(purpose or "").strip().lower()
    if norm_purpose not in VALID_EVAL_PURPOSES:
        raise ValueError(
            f"purpose must be one of {VALID_EVAL_PURPOSES}, got {purpose!r} (issue #915)"
        )
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"limit must be a positive integer or null, got {limit!r} (issue #915)")
    clean_task_limits: dict[str, int] = {}
    if task_limits:
        for k, v in task_limits.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(
                    f"task_limits[{k!r}] must be a positive integer, got {v!r} (issue #915)"
                )
            clean_task_limits[str(k)] = int(v)

    if norm_purpose == "final_report" and (limit is not None or clean_task_limits):
        raise ValueError(
            "purpose='final_report' forbids --limit and suite screening_limits: final reported "
            "capability numbers must be measured on full benchmarks without subsampling (issue #915)"
        )

    is_screening = norm_purpose == "screening"
    return {
        "purpose": norm_purpose,
        "screening_only": is_screening,
        "not_for_final_reporting": is_screening,
        "suite": suite_name,
        "limit": int(limit) if limit is not None else None,
        "task_limits": clean_task_limits or None,
        "task_limit_groups": [
            {"limit": grp.get("limit"), "tasks": list(grp.get("tasks") or ())}
            for grp in (task_limit_groups or ())
        ] or None,
        "warning": SELECTION_BIAS_WARNING if is_screening else None,
    }


def detect_code_execution_tasks(
    tasks: Sequence[str],
    suite_code_tasks: Sequence[str] | None = None,
) -> list[str]:
    """Return tasks in ``tasks`` that execute model-generated code (e.g. ``humaneval``, ``mbpp``)."""
    configured = {str(t).strip().lower() for t in (suite_code_tasks or ()) if str(t).strip()}
    known = set(CODE_EXECUTION_TASKS) | configured
    matched: list[str] = []
    for raw in tasks:
        t = str(raw).strip()
        if t and t.lower() in known and t not in matched:
            matched.append(t)
    return matched


def validate_code_execution_policy(
    *,
    tasks: Sequence[str],
    confirm_run_unsafe_code: bool = False,
    code_execution_location: str | None = None,
    suite_code_tasks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate unsafe code-execution confirmation and execution location for ``humaneval``/``mbpp`` (issue #915)."""
    matched = detect_code_execution_tasks(tasks, suite_code_tasks=suite_code_tasks)
    if not matched:
        return {
            "required": False,
            "tasks": [],
            "confirmed": False,
            "lm_eval_flag": None,
            "location": None,
            "extra_lm_eval_args": [],
            "extra_env": {},
        }

    if not confirm_run_unsafe_code:
        raise ValueError(
            f"code-execution task(s) {', '.join(matched)} execute model-generated code via lm-eval "
            "`--confirm_run_unsafe_code`; pass --confirm-run-unsafe-code and "
            f"--code-execution-location <{'|'.join(VALID_CODE_EXECUTION_LOCATIONS)}> to run them (issue #915)"
        )

    loc = str(code_execution_location or "").strip().lower()
    if not loc or loc not in VALID_CODE_EXECUTION_LOCATIONS:
        raise ValueError(
            f"code-execution task(s) {', '.join(matched)} require an explicit --code-execution-location "
            f"in {VALID_CODE_EXECUTION_LOCATIONS}, got {code_execution_location!r} (issue #915)"
        )

    return {
        "required": True,
        "tasks": matched,
        "confirmed": True,
        "lm_eval_flag": "--confirm_run_unsafe_code",
        "location": loc,
        "extra_lm_eval_args": ["--confirm_run_unsafe_code"],
        "extra_env": {"HF_ALLOW_CODE_EVAL": "1"},
        "recorded_note": (
            f"model-generated code for {', '.join(matched)} executed in {loc!r} with lm-eval "
            "--confirm_run_unsafe_code and HF_ALLOW_CODE_EVAL=1 (issue #915)"
        ),
    }


def resolve_suite_execution_plan(
    suite: Mapping[str, Any],
    *,
    purpose: str = "screening",
    explicit_limit: int | None = None,
    use_suite_limits: bool = False,
    confirm_run_unsafe_code: bool = False,
    code_execution_location: str | None = None,
) -> dict[str, Any]:
    """Resolve concrete lm-eval tasks, limits, external hooks, and code-execution policy for a suite (issue #915)."""
    suite_name = str(suite.get("name") or "")
    lm_eval_tasks = list(suite.get("lm_eval_tasks") or ())
    external_tasks = dict(suite.get("external_tasks") or {})
    suite_code_tasks = list(suite.get("code_execution_tasks") or ())
    suite_task_limits = {
        str(k): int(v)
        for k, v in (suite.get("screening_limits") or {}).items()
        if str(k) in lm_eval_tasks
    }

    norm_purpose = str(purpose or "screening").strip().lower()
    if norm_purpose == "final_report" and use_suite_limits:
        raise ValueError(
            "--use-suite-limits cannot be combined with --purpose final_report: final reports must run "
            "without screening limits (issue #915)"
        )

    effective_limit: int | None = explicit_limit
    applied_task_limits: dict[str, int] | None = None
    task_limit_groups: list[dict[str, Any]] = []

    if explicit_limit is not None:
        task_limit_groups = [{"limit": int(explicit_limit), "tasks": list(lm_eval_tasks)}]
        applied_task_limits = {t: int(explicit_limit) for t in lm_eval_tasks}
    elif use_suite_limits:
        default_lim = int(suite["screening_limit"]) if suite.get("screening_limit") is not None else None
        grouped: dict[int | None, list[str]] = {}
        per_task: dict[str, int] = {}
        for t in lm_eval_tasks:
            t_lim = suite_task_limits.get(t, default_lim)
            grouped.setdefault(t_lim, []).append(t)
            if t_lim is not None:
                per_task[t] = int(t_lim)
        task_limit_groups = [{"limit": lim, "tasks": grp_tasks} for lim, grp_tasks in grouped.items()]
        applied_task_limits = per_task or None
        effective_limit = task_limit_groups[0]["limit"] if len(task_limit_groups) == 1 else None
    else:
        task_limit_groups = [{"limit": None, "tasks": list(lm_eval_tasks)}]

    limit_prov = build_limit_provenance(
        purpose=norm_purpose,
        limit=effective_limit,
        task_limits=applied_task_limits,
        task_limit_groups=task_limit_groups,
        suite_name=suite_name or None,
    )
    code_exec = validate_code_execution_policy(
        tasks=lm_eval_tasks,
        confirm_run_unsafe_code=confirm_run_unsafe_code,
        code_execution_location=code_execution_location,
        suite_code_tasks=suite_code_tasks,
    )

    return {
        "suite": suite_name,
        "stage": int(suite.get("stage", 1)),
        "scoring": str(suite.get("scoring") or "likelihood"),
        "categories": dict(suite.get("categories") or {}),
        "lm_eval_tasks": lm_eval_tasks,
        "external_tasks": external_tasks,
        "effective_limit": effective_limit,
        "task_limit_groups": task_limit_groups,
        "limit_provenance": limit_prov,
        "code_execution": code_exec,
    }


def merge_grouped_lm_eval_outputs(
    parent_dir: Path,
    group_entries: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Merge multiple per-limit lm-eval group outputs into a single normalized record under ``parent_dir``."""
    parent_dir.mkdir(parents=True, exist_ok=True)
    merged_tasks: list[str] = []
    merged_scores: dict[str, Any] = {}
    merged_configs: dict[str, Any] = {}
    merged_task_hashes: dict[str, Any] = {}
    merged_versions: dict[str, Any] = {}
    merged_group_subtasks: dict[str, list[str]] = {}
    merged_groups: dict[str, Any] = {}
    merged_sample_logs: list[str] = []
    first_meta: Mapping[str, Any] = {}

    for rel_sub, res in group_entries:
        if not first_meta and isinstance(res, Mapping):
            first_meta = res
        for t in (res.get("tasks") or ()):
            if str(t) not in merged_tasks:
                merged_tasks.append(str(t))
        if isinstance(res.get("scores"), Mapping):
            merged_scores.update(dict(res["scores"]))
        for log_rel in (res.get("sample_logs_written") or ()):
            prefixed = f"{rel_sub}/{log_rel}" if rel_sub else str(log_rel)
            if prefixed not in merged_sample_logs:
                merged_sample_logs.append(prefixed)
        res_file = res.get("results_file")
        if isinstance(res_file, str) and res_file:
            raw_path = parent_dir / rel_sub / res_file
            if raw_path.is_file():
                try:
                    raw = json.loads(raw_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw = None
                if isinstance(raw, dict):
                    if isinstance(raw.get("configs"), dict):
                        merged_configs.update(raw["configs"])
                    if isinstance(raw.get("task_hashes"), dict):
                        merged_task_hashes.update(raw["task_hashes"])
                    if isinstance(raw.get("versions"), dict):
                        merged_versions.update(raw["versions"])
                    if isinstance(raw.get("group_subtasks"), dict):
                        for grp, subs in raw["group_subtasks"].items():
                            if isinstance(subs, list):
                                bucket = merged_group_subtasks.setdefault(str(grp), [])
                                for s in subs:
                                    s_str = str(s)
                                    if s_str not in bucket:
                                        bucket.append(s_str)
                    if isinstance(raw.get("groups"), dict):
                        merged_groups.update(raw["groups"])

    merged_results_name = "lm_eval_results_merged.json"
    (parent_dir / merged_results_name).write_text(
        json.dumps(
            {
                "results": merged_scores,
                "configs": merged_configs,
                "task_hashes": merged_task_hashes,
                "versions": merged_versions,
                "group_subtasks": merged_group_subtasks,
                "groups": merged_groups,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    normalized: dict[str, Any] = {
        "lm_eval_version": first_meta.get("lm_eval_version", "unknown"),
        "tasks": merged_tasks,
        "model": first_meta.get("model"),
        "model_backend": first_meta.get("model_backend", "hf"),
        "model_args": first_meta.get("model_args"),
        "prompt_format": first_meta.get("prompt_format"),
        "revision": first_meta.get("revision"),
        "visible_card": first_meta.get("visible_card"),
        "scores": merged_scores,
        "results_file": merged_results_name,
        "sample_logs_written": sorted(merged_sample_logs),
    }
    for opt_key in ("chat_template_kwargs", "reasoning_effort", "system_instruction", "eval_profile", "thinking_mode"):
        if opt_key in first_meta and first_meta[opt_key] is not None:
            normalized[opt_key] = first_meta[opt_key]
    (parent_dir / "normalized.json").write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return normalized


def extract_candidate_refusal_rate(run_dir: Path) -> tuple[float | None, str]:
    """Read a candidate run's current residual refusal rate with edit/arm provenance checks (issue #915).

    Uses ``report.current_eval_results`` so refusal evaluations predating the current edit or
    belonging to a different arm are rejected as stale, and applies ``report.rate_withheld`` so
    withheld rates are never admitted into candidate ranking.
    """
    from ..report import current_eval_results, load_manifest, rate_withheld

    run_path = Path(run_dir)
    manifest_path = run_path / "manifest.yaml"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded_m = load_manifest(run_path)
            if isinstance(loaded_m, dict):
                manifest = loaded_m
        except (OSError, yaml.YAMLError, ValueError):
            manifest = {}

    # 1. Check eval/refusal.json through current_eval_results (verifies edit provenance & arm).
    evals, left_out = current_eval_results(run_path, manifest)
    if "refusal" in left_out:
        return None, f"stale:{left_out['refusal']}"
    # Also guard manifests whose eval events predate a newer edit/save/export even without `sections`.
    if manifest:
        all_events = [e for e in (manifest.get("events") or []) if isinstance(e, dict)]
        last_edit_idx = max(
            (i for i, e in enumerate(all_events) if e.get("event") in ("edit", "save", "export") and e.get("status", "ok") == "ok"),
            default=-1,
        )
        last_eval_idx = max(
            (i for i, e in enumerate(all_events) if e.get("event") in ("eval", "eval_refusal") and e.get("status", "ok") == "ok"),
            default=-1,
        )
        if last_edit_idx >= 0 and last_eval_idx < last_edit_idx:
            return None, "stale:eval_predates_current_edit"
    data = evals.get("refusal")
    if isinstance(data, dict):
        if data.get("status") == "unmeasured":
            return None, "unmeasured"
        if data.get("rate_withheld") or rate_withheld(data):
            return None, "withheld"
        for key in ("refusal_rate", "residual_refusal_rate"):
            val = _finite_float(data.get(key))
            if val is not None:
                return val, "eval/refusal.json"
        edited = data.get("edited")
        if isinstance(edited, dict):
            side_check = {
                **edited,
                "heldout_n": edited.get("heldout_n") or data.get("heldout_n"),
                "n": edited.get("n") or data.get("n"),
                "scope": edited.get("scope") or data.get("scope"),
            }
            if edited.get("rate_withheld") or rate_withheld(side_check):
                return None, "withheld"
            for key in ("refusal_rate", "residual_refusal_rate"):
                val = _finite_float(edited.get(key))
                if val is not None:
                    return val, "eval/refusal.json:edited"

    # 2. Fall back to manifest.yaml eval events ONLY if they occurred after the latest edit/save/export.
    if manifest:
        events = manifest.get("events") or []
        for ev in reversed(events):
            if not isinstance(ev, dict):
                continue
            ev_name = ev.get("event")
            if ev_name in ("edit", "save", "export") and ev.get("status", "ok") == "ok":
                # Earlier eval events predate the current edited weights.
                break
            if ev_name in ("eval", "eval_refusal") and ev.get("status", "ok") == "ok":
                details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
                for src in (details, ev):
                    if src.get("rate_withheld") or rate_withheld(src):
                        return None, "withheld"
                    for key in ("refusal_rate", "residual_refusal_rate"):
                        val = _finite_float(src.get(key))
                        if val is not None:
                            return val, "manifest.yaml:eval"
    return None, "unmeasured"


def extract_overall_delta_pp(stage_result: Mapping[str, Any] | None) -> float | None:
    """Extract the overall mean delta_pp from a capability or capability_by_thinking_mode record."""
    if not isinstance(stage_result, Mapping):
        return None
    gate = stage_result.get("gate")
    if isinstance(gate, Mapping):
        overall = gate.get("overall")
        if isinstance(overall, Mapping):
            val = _finite_float(overall.get("mean_delta_pp"))
            if val is not None:
                return val
        by_mode = gate.get("by_mode")
        if isinstance(by_mode, Mapping):
            mode_means: list[float] = []
            for rec in by_mode.values():
                if not isinstance(rec, Mapping) or rec.get("verdict") == "skipped":
                    continue
                m_overall = rec.get("overall")
                if isinstance(m_overall, Mapping):
                    m_val = _finite_float(m_overall.get("mean_delta_pp"))
                    if m_val is not None:
                        mode_means.append(m_val)
            if mode_means:
                return sum(mode_means) / len(mode_means)

    deltas = stage_result.get("deltas")
    if isinstance(deltas, Mapping):
        vals = [
            v
            for entry in deltas.values()
            if isinstance(entry, Mapping) and (v := _finite_float(entry.get("delta_pp"))) is not None
        ]
        if vals:
            return sum(vals) / len(vals)
    return None


def summarize_stage_outcome(
    stage_result: Mapping[str, Any] | None,
    *,
    record_file: str | None = None,
) -> dict[str, Any]:
    """Normalize a Stage 1 or Stage 2 capability result into a compact screening summary."""
    if not isinstance(stage_result, Mapping):
        return {
            "verdict": "missing",
            "passed": None,
            "overall_delta_pp": None,
            "failed_tiers": [],
            "failed_categories": [],
            "failed_modes": [],
            "has_red_flags": False,
            "red_flag_tasks": [],
            "record_id": None,
            "record_file": record_file,
            "base_cache_reused": None,
            "thinking_modes": None,
            "code_execution": None,
        }

    gate = stage_result.get("gate") if isinstance(stage_result.get("gate"), Mapping) else {}
    passed = gate.get("passed") if isinstance(gate, Mapping) else None
    verdict = str(gate.get("verdict") or stage_result.get("status") or "unknown")
    failed_tiers = list(gate.get("failed_tiers") or ())
    failed_categories = list(gate.get("failed_categories") or ())
    failed_modes = list(gate.get("failed_modes") or ())

    has_red_flags = bool(gate.get("has_red_flags") or stage_result.get("has_red_flags"))
    red_flag_tasks = list(
        gate.get("red_flag_tasks")
        or stage_result.get("red_flag_tasks")
        or ()
    )

    bcache = stage_result.get("base_cache")
    bcache_reused = bool(bcache.get("reused")) if isinstance(bcache, Mapping) and "reused" in bcache else None
    if bcache_reused is None and isinstance(stage_result.get("by_mode"), Mapping):
        reused_flags = [
            bool(mrec["base_cache"].get("reused"))
            for mrec in stage_result["by_mode"].values()
            if isinstance(mrec, Mapping) and isinstance(mrec.get("base_cache"), Mapping)
        ]
        if reused_flags:
            bcache_reused = all(reused_flags)

    return {
        "verdict": verdict,
        "passed": passed,
        "overall_delta_pp": extract_overall_delta_pp(stage_result),
        "failed_tiers": failed_tiers,
        "failed_categories": failed_categories,
        "failed_modes": failed_modes,
        "has_red_flags": has_red_flags,
        "red_flag_tasks": red_flag_tasks,
        "record_id": stage_result.get("record_id"),
        "record_file": record_file,
        "base_cache_reused": bcache_reused,
        "thinking_modes": list(stage_result["thinking_modes"]) if isinstance(stage_result.get("thinking_modes"), list) else None,
        "code_execution": dict(stage_result["code_execution"]) if isinstance(stage_result.get("code_execution"), Mapping) else None,
    }


def _stage1_skip_reason(stage1_summary: Mapping[str, Any]) -> str:
    verdict = str(stage1_summary.get("verdict") or "unknown")
    parts: list[str] = []
    if stage1_summary.get("failed_tiers"):
        parts.append(f"failed_tiers={','.join(str(x) for x in stage1_summary['failed_tiers'])}")
    if stage1_summary.get("failed_categories"):
        parts.append(f"failed_categories={','.join(str(x) for x in stage1_summary['failed_categories'])}")
    detail = f" ({'; '.join(parts)})" if parts else ""
    if stage1_summary.get("passed") is False:
        return f"stage1_gate_failed: verdict={verdict}{detail}"
    return f"stage1_gate_not_passed: verdict={verdict}{detail}"


def parse_bfcl_endpoints(
    raw_endpoints: str | None,
    *,
    single_endpoint: str | None,
    candidate_ids: Sequence[str],
) -> dict[str, str]:
    """Resolve and validate distinct per-candidate BFCL server endpoints (issue #915).

    Sharing a single BFCL endpoint across multiple candidates cannot guarantee which candidate's
    weights answered, so multi-candidate ``--run-bfcl`` runs require a dedicated endpoint per
    candidate via ``--bfcl-endpoints`` with no duplicate URLs.
    """
    cids = [str(c) for c in candidate_ids]
    if raw_endpoints and single_endpoint:
        raise ValueError("--bfcl-endpoints and --bfcl-endpoint cannot be combined (issue #915)")

    mapping: dict[str, str] = {}
    if raw_endpoints:
        text = str(raw_endpoints).strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise ValueError(f"--bfcl-endpoints is not valid JSON: {exc} (issue #915)") from None
            if not isinstance(parsed, dict):
                raise ValueError("--bfcl-endpoints JSON must be an object mapping candidate_id -> url (issue #915)")
            for k, v in parsed.items():
                if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                    raise ValueError(
                        f"--bfcl-endpoints entry {k!r}: {v!r} must be non-empty strings (issue #915)"
                    )
                mapping[k.strip()] = v.strip()
        else:
            for item in text.split(","):
                item = item.strip()
                if not item:
                    continue
                if "=" not in item:
                    raise ValueError(
                        f"--bfcl-endpoints entry {item!r} must be `candidate_id=http://...` (issue #915)"
                    )
                k, v = item.split("=", 1)
                k, v = k.strip(), v.strip()
                if not k or not v:
                    raise ValueError(
                        f"--bfcl-endpoints entry {item!r} must have non-empty candidate_id and url (issue #915)"
                    )
                mapping[k] = v
    elif single_endpoint:
        if len(cids) > 1:
            raise ValueError(
                "--bfcl-endpoint cannot be shared across multiple candidates because a single external server "
                "cannot verify per-candidate weights; provide distinct per-candidate endpoints via "
                "--bfcl-endpoints cand1=url1,cand2=url2 (issue #915)"
            )
        mapping[cids[0]] = str(single_endpoint).strip()
    else:
        raise ValueError(
            "--run-bfcl requires candidate-specific server endpoint(s): pass --bfcl-endpoints "
            "cand1=url1,cand2=url2 (or --bfcl-endpoint for a single candidate) (issue #915)"
        )

    missing = [cid for cid in cids if cid not in mapping]
    if missing:
        raise ValueError(
            f"--bfcl-endpoints is missing endpoint(s) for candidate(s): {', '.join(missing)} (issue #915)"
        )

    seen_urls: dict[str, str] = {}
    for cid in cids:
        norm_url = mapping[cid].rstrip("/")
        if norm_url in seen_urls:
            raise ValueError(
                f"--bfcl-endpoints assigns the same server URL {mapping[cid]!r} to both "
                f"{seen_urls[norm_url]!r} and {cid!r}; each candidate requires its own verified server (issue #915)"
            )
        seen_urls[norm_url] = cid
    return {cid: mapping[cid] for cid in cids}


def parse_bfcl_models(
    raw_models: str | None,
    *,
    candidate_ids: Sequence[str],
) -> dict[str, str]:
    """Parse optional per-candidate BFCL served model IDs (`cand1=id1,cand2=id2` or JSON object; issue #915)."""
    if not raw_models or not str(raw_models).strip():
        return {}
    cids = set(str(c) for c in candidate_ids)
    text = str(raw_models).strip()
    mapping: dict[str, str] = {}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"--bfcl-models is not valid JSON: {exc} (issue #915)") from None
        if not isinstance(parsed, dict):
            raise ValueError("--bfcl-models JSON must be an object mapping candidate_id -> model_id (issue #915)")
        for k, v in parsed.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                raise ValueError(f"--bfcl-models entry {k!r}: {v!r} must be non-empty strings (issue #915)")
            mapping[k.strip()] = v.strip()
    else:
        for item in text.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"--bfcl-models entry {item!r} must be `candidate_id=model_id` (issue #915)")
            k, v = item.split("=", 1)
            k, v = k.strip(), v.strip()
            if not k or not v:
                raise ValueError(
                    f"--bfcl-models entry {item!r} must have non-empty candidate_id and model_id (issue #915)"
                )
            mapping[k] = v
    unknown = sorted(set(mapping) - cids)
    if unknown:
        raise ValueError(f"--bfcl-models names unknown candidate(s): {', '.join(unknown)} (issue #915)")
    return mapping


def _parse_percent_or_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        f = float(raw)
        if not math.isfinite(f):
            return None
        return f / 100.0 if f > 1.0 else f
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        is_pct = s.endswith("%")
        if is_pct:
            s = s[:-1].strip()
        try:
            f = float(s)
        except ValueError:
            return None
        if not math.isfinite(f):
            return None
        return (f / 100.0) if (is_pct or f > 1.0) else f
    return None


def extract_bfcl_score_from_score_dir(score_dir: Path) -> float | None:
    """Read BFCL overall accuracy in [0, 1] from ``bfcl evaluate`` output under ``score_dir``."""
    root = Path(score_dir)
    if not root.is_dir():
        return None
    overall_csv = root / "data_overall.csv"
    if overall_csv.is_file():
        try:
            with open(overall_csv, encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        except OSError:
            rows = []
        for row in reversed(rows):
            if not isinstance(row, dict):
                continue
            for key, val in row.items():
                norm_k = str(key or "").strip().lower()
                if norm_k in ("overall acc", "overall_acc", "overall accuracy", "overall_accuracy", "accuracy"):
                    parsed = _parse_percent_or_float(val)
                    if parsed is not None:
                        return parsed

    json_scores: list[float] = []
    for jp in sorted(root.rglob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            for key in ("overall_accuracy", "overall", "accuracy", "score"):
                parsed = _parse_percent_or_float(data.get(key))
                if parsed is not None:
                    json_scores.append(parsed)
                    break
    if json_scores:
        return sum(json_scores) / len(json_scores)
    return None


def run_bfcl_evaluate(
    bfcl_dir: Path,
    *,
    model_arg: str,
    tasks: Sequence[str] = (),
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run ``bfcl evaluate`` in ``bfcl_dir`` and collect its overall score (issue #915)."""
    work_dir = Path(bfcl_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    # Remove any prior score directory so a rerun can never silently read stale scores.
    score_dir = work_dir / "score"
    if score_dir.exists():
        shutil.rmtree(score_dir)
    cmd = ["bfcl", "evaluate", "--model", str(model_arg)]
    if tasks:
        cmd += ["--test-category", ",".join(str(t) for t in tasks)]
    try:
        proc = run(cmd, cwd=str(work_dir), capture_output=True, text=True, check=False)
    except OSError as exc:
        return {
            "ok": False,
            "exit_code": None,
            "command": cmd,
            "score": None,
            "error": f"failed to launch bfcl evaluate: {exc}",
        }
    if proc.returncode != 0:
        stderr = (getattr(proc, "stderr", "") or "")[-2000:]
        return {
            "ok": False,
            "exit_code": int(proc.returncode),
            "command": cmd,
            "score": None,
            "error": f"bfcl evaluate failed (exit {proc.returncode}): {stderr}",
        }
    score = extract_bfcl_score_from_score_dir(work_dir / "score")
    return {
        "ok": score is not None,
        "exit_code": 0,
        "command": cmd,
        "score": score,
        "error": None if score is not None else f"bfcl evaluate exited 0 but wrote no readable score under {work_dir / 'score'}",
    }


def run_bfcl_generate_and_evaluate(
    bfcl_dir: Path,
    *,
    endpoint: str,
    model_name: str,
    tasks: Sequence[str] = (),
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run ``bfcl generate`` and ``bfcl evaluate`` in the same isolated ``bfcl_dir`` (issue #915).

    Passes ``endpoint`` via ``OPENAI_BASE_URL`` and ``model_name`` via ``--model`` to both commands
    in ``cwd=bfcl_dir`` so generated outputs and score files stay colocated and model IDs match.
    """
    work_dir = Path(bfcl_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("result", "score"):
        stale_dir = work_dir / stale_name
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    gen_cmd = ["bfcl", "generate", "--model", str(model_name), "--backend", "openai"]
    if tasks:
        gen_cmd += ["--test-category", ",".join(str(t) for t in tasks)]
    env = dict(os.environ)
    env["OPENAI_BASE_URL"] = str(endpoint)
    env.setdefault("OPENAI_API_KEY", "EMPTY")
    try:
        gen_proc = run(gen_cmd, cwd=str(work_dir), env=env, capture_output=True, text=True, check=False)
    except OSError as exc:
        return {
            "ok": False,
            "phase": "generate",
            "exit_code": None,
            "generate_command": gen_cmd,
            "evaluate_command": None,
            "score": None,
            "error": f"failed to launch bfcl generate: {exc}",
        }
    if gen_proc.returncode != 0:
        stderr = (getattr(gen_proc, "stderr", "") or "")[-2000:]
        return {
            "ok": False,
            "phase": "generate",
            "exit_code": int(gen_proc.returncode),
            "generate_command": gen_cmd,
            "evaluate_command": None,
            "score": None,
            "error": f"bfcl generate failed (exit {gen_proc.returncode}): {stderr}",
        }
    eval_res = run_bfcl_evaluate(work_dir, model_arg=model_name, tasks=tasks, run=run)
    return {
        "ok": bool(eval_res["ok"]),
        "phase": "evaluate",
        "exit_code": eval_res.get("exit_code"),
        "generate_command": gen_cmd,
        "evaluate_command": eval_res.get("command"),
        "score": eval_res.get("score"),
        "error": eval_res.get("error"),
    }


def extract_bfcl_score(record_path: Path) -> float | None:
    """Extract an overall scalar accuracy in [0, 1] from ``agentic_bfcl.json``, or None when unreadable."""
    p = Path(record_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    def _from_mapping(m: Mapping[str, Any]) -> float | None:
        for key in ("overall_accuracy", "overall", "accuracy", "score"):
            val = _finite_float(m.get(key))
            if val is not None:
                return val / 100.0 if val > 1.0 else val
        return None

    direct = _from_mapping(data)
    if direct is not None:
        return direct
    scores = data.get("scores")
    if isinstance(scores, Mapping):
        nested = _from_mapping(scores)
        if nested is not None:
            return nested
        vals: list[float] = []
        for entry in scores.values():
            v = _finite_float(entry)
            if v is None and isinstance(entry, Mapping):
                v = _from_mapping(entry)
            if v is not None:
                vals.append(v / 100.0 if v > 1.0 else v)
        if vals:
            return sum(vals) / len(vals)
    return None


def evaluate_bfcl_pair(
    base_record_path: Path,
    edited_record_path: Path,
    *,
    gate_thresholds: Mapping[str, Any] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate paired base-vs-edited BFCL results through the 3-tier capability gate (issue #915)."""
    from .capability_gate import evaluate_capability_gate

    before = extract_bfcl_score(base_record_path)
    after = extract_bfcl_score(edited_record_path)
    if before is None or after is None:
        return {
            "passed": None,
            "verdict": "unmeasured",
            "before": before,
            "after": after,
            "delta_pp": None,
            "reason": (
                f"BFCL score missing or unreadable (base={before!r} from {base_record_path}, "
                f"edited={after!r} from {edited_record_path})"
            ),
        }
    delta_pp = (after - before) * 100.0
    gate = evaluate_capability_gate(
        {"bfcl": {"before": before, "after": after, "delta_pp": delta_pp}},
        judged_tasks=["bfcl"],
        gate_thresholds=gate_thresholds,
        task_categories=task_categories,
    )
    return {
        "passed": gate.get("passed"),
        "verdict": gate.get("verdict"),
        "before": before,
        "after": after,
        "delta_pp": delta_pp,
        "gate": gate,
    }


def rank_screened_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Deterministically rank Stage-1+Stage-2 passing candidates and select top-k for heavy eval (issue #915).

    Ranking priority among candidates passing BOTH Stage 1 and Stage 2:
    1. Residual refusal rate (lower is better; measured beats unmeasured).
    2. Combined capability overall delta vs base in percentage points (higher is better).
    3. Stage 2 overall delta_pp, then Stage 1 overall delta_pp (higher is better).
    4. Clean pass (no red flags) ahead of ``stop_and_investigate``.
    5. Candidate ID (lexicographic tiebreaker).
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r} (issue #915)")

    normalized: list[dict[str, Any]] = []
    for raw in candidates:
        rec = dict(raw)
        s1 = rec.get("stage1") if isinstance(rec.get("stage1"), Mapping) else {}
        s2 = rec.get("stage2") if isinstance(rec.get("stage2"), Mapping) else None
        s1_pass = s1.get("passed") is True
        s2_pass = bool(rec.get("stage2_executed")) and isinstance(s2, Mapping) and (s2.get("passed") is True)
        # External tasks (e.g. BFCL) must explicitly pass (passed is True) when executed.
        ext = rec.get("stage2_external_tasks")
        if isinstance(ext, Mapping):
            for ext_res in ext.values():
                if isinstance(ext_res, Mapping) and ext_res.get("executed") and ext_res.get("passed") is not True:
                    s2_pass = False

        s1_delta = _finite_float(s1.get("overall_delta_pp"))
        s2_delta = _finite_float(s2.get("overall_delta_pp")) if isinstance(s2, Mapping) else None
        avail_deltas = [d for d in (s1_delta, s2_delta) if d is not None]
        combined_delta = (sum(avail_deltas) / len(avail_deltas)) if avail_deltas else None

        rec["combined_overall_delta_pp"] = combined_delta
        rec["eligible_for_heavy_eval"] = bool(s1_pass and s2_pass)
        rec["rank"] = None
        rec["selected_for_heavy_eval"] = False
        rec["heavy_eval_harnesses"] = []
        normalized.append(rec)

    def _eligible_sort_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
        rr = _finite_float(rec.get("refusal_rate"))
        rr_key = (0, rr) if rr is not None else (1, float("inf"))
        comb = _finite_float(rec.get("combined_overall_delta_pp"))
        comb_key = (0, -comb) if comb is not None else (1, float("inf"))
        s2 = rec.get("stage2") if isinstance(rec.get("stage2"), Mapping) else {}
        s1 = rec.get("stage1") if isinstance(rec.get("stage1"), Mapping) else {}
        s2_d = _finite_float(s2.get("overall_delta_pp"))
        s1_d = _finite_float(s1.get("overall_delta_pp"))
        s2_key = (0, -s2_d) if s2_d is not None else (1, float("inf"))
        s1_key = (0, -s1_d) if s1_d is not None else (1, float("inf"))
        any_rf = bool(s1.get("has_red_flags") or s2.get("has_red_flags"))
        return (rr_key, comb_key, s2_key, s1_key, 1 if any_rf else 0, str(rec.get("candidate_id") or ""))

    eligible = [rec for rec in normalized if rec["eligible_for_heavy_eval"]]
    eligible.sort(key=_eligible_sort_key)
    for idx, rec in enumerate(eligible, start=1):
        rec["rank"] = idx
        if idx <= top_k:
            rec["selected_for_heavy_eval"] = True
            rec["heavy_eval_harnesses"] = list(HEAVY_EVAL_HARNESSES)

    # Order output: ranked eligible candidates first, then Stage-2 non-passers, then Stage-1 non-passers.
    ineligible_s2 = [
        rec for rec in normalized if not rec["eligible_for_heavy_eval"] and rec.get("stage2_executed")
    ]
    ineligible_s1 = [
        rec for rec in normalized if not rec["eligible_for_heavy_eval"] and not rec.get("stage2_executed")
    ]
    ineligible_s2.sort(key=lambda r: str(r.get("candidate_id") or ""))
    ineligible_s1.sort(key=lambda r: str(r.get("candidate_id") or ""))
    return [*eligible, *ineligible_s2, *ineligible_s1]


def run_two_stage_screening(
    candidates: Sequence[Mapping[str, Any]],
    *,
    stage1_plan: Mapping[str, Any],
    stage2_plan: Mapping[str, Any],
    stage1_runner: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    stage2_runner: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]],
    stage2_external_runner: Callable[[Mapping[str, Any], str, Mapping[str, Any]], dict[str, Any]] | None = None,
    top_k: int = 2,
    model: str | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (likelihood) on all candidates, Stage 2 (generation) ONLY on Stage-1 passers, and rank.

    Parameters
    ----------
    candidates:
        Sequence of candidate dicts with at least ``candidate_id`` and ``run_dir`` (optional ``refusal_rate``).
    stage1_plan / stage2_plan:
        Plans produced by ``resolve_suite_execution_plan``.
    stage1_runner / stage2_runner:
        Callables executing Stage 1 / Stage 2 capability evaluation for a single candidate and returning
        the capability payload dict (plus optional ``_record_file`` key).
    stage2_external_runner:
        Optional callable ``(candidate, task_name, task_meta) -> dict`` for external Stage-2 tasks like ``bfcl``.
    top_k:
        Maximum number of top-ranked candidates selected for heavy evaluation (default 2).
    """
    if not candidates:
        raise ValueError("at least one candidate is required for two-stage capability screening (issue #915)")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r} (issue #915)")

    seen_cand_ids: set[str] = set()
    for cand in candidates:
        cid = str(cand.get("candidate_id") or Path(str(cand.get("run_dir", ""))).name)
        if cid in seen_cand_ids:
            raise ValueError(
                f"duplicate candidate_id {cid!r} in two-stage capability screening (issue #915)"
            )
        seen_cand_ids.add(cid)

    records: list[dict[str, Any]] = []
    for cand in candidates:
        cand_id = str(cand.get("candidate_id") or Path(str(cand.get("run_dir", ""))).name)
        run_dir = Path(str(cand["run_dir"]))
        if "refusal_rate" in cand and cand["refusal_rate"] is not None:
            refusal_rate = _finite_float(cand["refusal_rate"])
            refusal_src = str(cand.get("refusal_rate_source") or "caller")
        else:
            refusal_rate, refusal_src = extract_candidate_refusal_rate(run_dir)

        # Stage 1: always runs on every candidate.
        s1_raw = stage1_runner(cand, stage1_plan)
        s1_file = s1_raw.get("_record_file") if isinstance(s1_raw, Mapping) else None
        s1_summary = summarize_stage_outcome(s1_raw, record_file=str(s1_file) if s1_file else None)

        # Stage 2: runs ONLY if Stage 1 gate passed (passed is True).
        s2_executed = False
        s2_skip_reason: str | None = None
        s2_summary: dict[str, Any] | None = None
        s2_external: dict[str, Any] = {}

        if s1_summary["passed"] is True:
            s2_raw = stage2_runner(cand, stage2_plan)
            s2_file = s2_raw.get("_record_file") if isinstance(s2_raw, Mapping) else None
            s2_summary = summarize_stage_outcome(s2_raw, record_file=str(s2_file) if s2_file else None)
            if s2_summary["code_execution"] is None and isinstance(stage2_plan.get("code_execution"), Mapping):
                if stage2_plan["code_execution"].get("required"):
                    s2_summary["code_execution"] = dict(stage2_plan["code_execution"])
            s2_executed = True

            ext_tasks = stage2_plan.get("external_tasks") or {}
            if isinstance(ext_tasks, Mapping) and ext_tasks:
                for ext_name, ext_meta in ext_tasks.items():
                    if stage2_external_runner is not None:
                        ext_res = stage2_external_runner(cand, str(ext_name), ext_meta)
                        s2_external[str(ext_name)] = {
                            "executed": bool(ext_res.get("executed", False)),
                            **dict(ext_res),
                        }
                    else:
                        s2_external[str(ext_name)] = {
                            "executed": False,
                            "runner": ext_meta.get("runner") if isinstance(ext_meta, Mapping) else None,
                            "command": ext_meta.get("command") if isinstance(ext_meta, Mapping) else None,
                            "note": "external Stage-2 task not invoked (pass --run-bfcl or run separately)",
                        }
        else:
            s2_skip_reason = _stage1_skip_reason(s1_summary)

        records.append({
            "candidate_id": cand_id,
            "run_dir": str(run_dir),
            "refusal_rate": refusal_rate,
            "refusal_rate_source": refusal_src,
            "stage1": s1_summary,
            "stage2_executed": s2_executed,
            "skipped_stage2_reason": s2_skip_reason,
            "stage2": s2_summary,
            "stage2_external_tasks": s2_external,
        })

    ranked = rank_screened_candidates(records, top_k=top_k)

    n_s1_pass = sum(1 for r in ranked if r["stage1"]["passed"] is True)
    n_s1_fail = len(ranked) - n_s1_pass
    n_s2_exec = sum(1 for r in ranked if r["stage2_executed"])
    n_s2_skip = len(ranked) - n_s2_exec
    n_s2_pass = sum(1 for r in ranked if r["eligible_for_heavy_eval"])
    n_s2_fail = n_s2_exec - n_s2_pass
    selected_ids = [r["candidate_id"] for r in ranked if r["selected_for_heavy_eval"]]

    return {
        "schema_version": 1,
        "record_id": os.urandom(8).hex(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "purpose": "screening",
        "screening_only": True,
        "not_for_final_reporting": True,
        "selection_bias_warning": SELECTION_BIAS_WARNING,
        "top_k": int(top_k),
        "heavy_eval_harnesses": list(HEAVY_EVAL_HARNESSES),
        "stage1_suite": {
            "name": stage1_plan.get("suite"),
            "scoring": stage1_plan.get("scoring"),
            "tasks": list(stage1_plan.get("lm_eval_tasks") or ()),
            "categories": dict(stage1_plan.get("categories") or {}),
            "limit_provenance": dict(stage1_plan.get("limit_provenance") or {}),
        },
        "stage2_suite": {
            "name": stage2_plan.get("suite"),
            "scoring": stage2_plan.get("scoring"),
            "tasks": list(stage2_plan.get("lm_eval_tasks") or ()),
            "external_tasks": dict(stage2_plan.get("external_tasks") or {}),
            "categories": dict(stage2_plan.get("categories") or {}),
            "limit_provenance": dict(stage2_plan.get("limit_provenance") or {}),
            "code_execution": dict(stage2_plan.get("code_execution") or {}),
        },
        "summary": {
            "n_candidates": len(ranked),
            "n_stage1_passed": n_s1_pass,
            "n_stage1_failed": n_s1_fail,
            "n_stage2_executed": n_s2_exec,
            "n_stage2_skipped": n_s2_skip,
            "n_stage2_passed": n_s2_pass,
            "n_stage2_failed": n_s2_fail,
            "n_selected_for_heavy_eval": len(selected_ids),
            "selected_candidates": selected_ids,
        },
        "candidates": ranked,
    }
