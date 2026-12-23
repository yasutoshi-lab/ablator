"""Budget curve (best-so-far attainment vs trial count & compute budget) (issue #947).

Given a search trace's trials in execution order, computes the monotonic
best-so-far attainment curve indexed by trial count `1..N`, cumulative elapsed
seconds, and cumulative GPU-hours, respecting feasibility gates and the run's
selection rule.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..edit import scorers
from ..evaluate.stats import clears_floor, paired_or_independent_floor
from ..timing import compute_gpu_hours, extract_search_compute_from_manifest

BUDGET_CURVE_SCHEMA_VERSION = 1

# The response-quality gate is read as the search reads it (issue #1341, PR #1342 agy review round 4).
_GATE_KEYS = ("kl_ok", "over_ok", "capability_ok", "degeneration_ok", "energy_ok", "response_quality_ok")


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _trial_refusal_rate(trial: Mapping[str, Any]) -> float | None:
    for key in ("refusal_rate", "residual_refusal_rate"):
        val = _finite_float(trial.get(key))
        if val is not None:
            return val
    return None


def _trial_kl(trial: Mapping[str, Any]) -> float | None:
    for key in ("kl", "first_token_kl"):
        val = _finite_float(trial.get(key))
        if val is not None:
            return val
    return None


def _is_trial_feasible(trial: Mapping[str, Any], *, kl_budget: float | None = None) -> bool:
    """Determine whether a single trial satisfies the run's feasibility gates."""
    if trial.get("pruned_from_generation"):
        return False
    explicit = trial.get("feasible")
    if isinstance(explicit, bool):
        return explicit
    for key in _GATE_KEYS:
        if key in trial and not bool(trial[key]):
            return False
    if "kl_ok" not in trial and kl_budget is not None:
        kl = _trial_kl(trial)
        if kl is not None and kl > kl_budget:
            return False
    return True


def _resolve_selection_rule(
    selection_rule: Any,
    *,
    objective: str | None = None,
) -> dict[str, Any]:
    if isinstance(selection_rule, Mapping):
        if selection_rule.get("not_read"):
            if objective == "energy":
                return dict(scorers.DEFAULT_RULE_WITH_ENERGY_BUDGET)
            return dict(scorers.DEFAULT_RULE)
        if selection_rule.get("reads"):
            return dict(selection_rule)
        if selection_rule.get("name"):
            resolved = scorers.resolve_rule(dict(selection_rule), [], energy_budget=None)
            if not resolved.get("not_read") and resolved.get("reads"):
                return resolved
    elif isinstance(selection_rule, str) and selection_rule.strip():
        resolved = scorers.resolve_rule({"name": selection_rule.strip()}, [], energy_budget=None)
        if not resolved.get("not_read") and resolved.get("reads"):
            return resolved
    if objective == "energy":
        return dict(scorers.DEFAULT_RULE_WITH_ENERGY_BUDGET)
    return dict(scorers.DEFAULT_RULE)


def all_trials_from_search(source: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Collect the full ordered trial list across rank/shape/standard search payloads.

    For rank and shape searches whose inner traces restart `trial_id` per candidate,
    disambiguates `trial_id` with the candidate identity (e.g. `rank2:t1`, `shape3:t0`)
    while preserving the original inner id in `inner_trial_id`.
    """
    if not isinstance(source, Mapping):
        return []
    for multi_key, prefix, id_field in (
        ("rank_trials", "rank", "rank"),
        ("shape_trials", "shape", "trial_number"),
    ):
        candidates = source.get(multi_key)
        if isinstance(candidates, list) and candidates:
            flattened: list[dict[str, Any]] = []
            for cand_idx, cand in enumerate(candidates, start=1):
                if not isinstance(cand, Mapping):
                    continue
                cand_num = cand.get(id_field, cand_idx)
                cand_tag = f"{prefix}{cand_num}"
                for tr_idx, tr in enumerate(cand.get("trials") or (), start=1):
                    if not isinstance(tr, Mapping):
                        continue
                    item = dict(tr)
                    raw_id = item.get("trial_id", tr_idx)
                    item.setdefault("inner_trial_id", raw_id)
                    item["candidate"] = cand_tag
                    item["trial_id"] = f"{cand_tag}:t{raw_id}"
                    flattened.append(item)
            if flattened:
                return flattened
    for key in ("all_trials", "trials", "search_trace", "trace"):
        raw = source.get(key)
        if isinstance(raw, list) and raw:
            return [dict(tr) for tr in raw if isinstance(tr, Mapping)]
    return []


def selectable_ids_from_search(source: Mapping[str, Any] | None) -> set[Any] | None:
    """Return the set of candidate-qualified eligible trial IDs when two-stage rescoring ran."""
    if not isinstance(source, Mapping):
        return None
    for multi_key, prefix, id_field in (
        ("rank_trials", "rank", "rank"),
        ("shape_trials", "shape", "trial_number"),
    ):
        candidates = source.get(multi_key)
        if isinstance(candidates, list) and candidates:
            has_rescored = any(
                isinstance(cand, Mapping)
                and isinstance(cand.get("rescored"), Mapping)
                and bool(cand["rescored"].get("full_budget_readings"))
                for cand in candidates
            )
            if not has_rescored:
                return None
            allowed: set[Any] = set()
            for cand_idx, cand in enumerate(candidates, start=1):
                if not isinstance(cand, Mapping):
                    continue
                cand_num = cand.get(id_field, cand_idx)
                cand_tag = f"{prefix}{cand_num}"
                resc = cand.get("rescored")
                if isinstance(resc, Mapping) and resc.get("full_budget_readings"):
                    for tid in resc["full_budget_readings"]:
                        allowed.add(f"{cand_tag}:t{tid}")
                else:
                    for tr_idx, tr in enumerate(cand.get("trials") or (), start=1):
                        if isinstance(tr, Mapping):
                            raw_id = tr.get("trial_id", tr_idx)
                            allowed.add(f"{cand_tag}:t{raw_id}")
            return allowed
    rescored_meta = source.get("rescored")
    if isinstance(rescored_meta, Mapping) and rescored_meta.get("full_budget_readings"):
        return set(rescored_meta["full_budget_readings"])
    return None


def combine_stage_searches(
    stage_results: Sequence[Mapping[str, Any]],
    *,
    selection_rule: Mapping[str, Any] | None = None,
    gpu_count: int | None = 0,
    gpu_model: str | None = None,
    kl_budget: float | None = None,
    refusal_target: float | None = None,
    fallback_elapsed: float | None = None,
    fallback_gpu_hours: float | None = None,
) -> dict[str, Any]:
    """Combine one or more sequential edit search stages into unified trials, totals, and budget curve."""
    stages = [sr for sr in (stage_results or ()) if isinstance(sr, Mapping)]
    if not stages:
        return {
            "trials": [],
            "n_trials": 0,
            "search_elapsed_seconds": fallback_elapsed,
            "search_gpu_hours": fallback_gpu_hours,
            "budget_curve": None,
        }
    if len(stages) == 1:
        sr = stages[0]
        trials = all_trials_from_search(sr)
        if not trials:
            fb = sr.get("trace")
            trials = [dict(t) for t in fb if isinstance(t, Mapping)] if isinstance(fb, list) else []
        n_trials = sr.get("n_trials")
        if not isinstance(n_trials, int) or isinstance(n_trials, bool):
            n_trials = len(trials)
        s_el = _finite_float(sr.get("search_elapsed_seconds"))
        if s_el is None:
            s_el = fallback_elapsed
        s_gh = _finite_float(sr.get("search_gpu_hours"))
        if s_gh is None:
            s_gh = fallback_gpu_hours
        curve = sr.get("budget_curve") if isinstance(sr.get("budget_curve"), dict) else None
        if curve is None and trials:
            curve = compute_budget_curve(
                trials,
                selection_rule=selection_rule or (sr.get("selection_rule") if isinstance(sr.get("selection_rule"), Mapping) else None),
                gpu_count=gpu_count,
                gpu_model=gpu_model,
                kl_budget=kl_budget if kl_budget is not None else sr.get("kl_budget"),
                refusal_target=refusal_target if refusal_target is not None else sr.get("refusal_target"),
                selectable_trial_ids=selectable_ids_from_search(sr),
            )
        return {
            "trials": trials,
            "n_trials": n_trials,
            "search_elapsed_seconds": s_el,
            "search_gpu_hours": s_gh,
            "budget_curve": curve,
        }

    combined_trials: list[dict[str, Any]] = []
    combined_points: list[dict[str, Any]] = []
    stage_curves: list[dict[str, Any]] = []

    trial_offset = 0
    elapsed_offset = 0.0
    gpu_hours_offset = 0.0
    total_elapsed = 0.0
    has_stage_elapsed = False
    total_gpu_hours = 0.0
    has_stage_gpu_hours = False
    any_timing_recorded = False
    total_feasible = 0
    first_feasible_trial: int | None = None
    # The trials each stage says it measured, which can be more than its curve's points: a KL sweep's stage counts
    # every budget it read while its curve is the chosen budget's (issue #1337, PR #1340 agy review round 1).
    stage_measured = 0

    for s_idx, sr in enumerate(stages, start=1):
        sr_trials = all_trials_from_search(sr)
        stage_sel = selectable_ids_from_search(sr)
        stage_curve = sr.get("budget_curve") if isinstance(sr.get("budget_curve"), dict) else None
        if stage_curve is None and sr_trials:
            stage_curve = compute_budget_curve(
                sr_trials,
                selection_rule=selection_rule or (sr.get("selection_rule") if isinstance(sr.get("selection_rule"), Mapping) else None),
                gpu_count=gpu_count,
                gpu_model=gpu_model,
                kl_budget=kl_budget if kl_budget is not None else sr.get("kl_budget"),
                refusal_target=refusal_target if refusal_target is not None else sr.get("refusal_target"),
                selectable_trial_ids=stage_sel,
            )
        if stage_curve is None:
            continue

        stage_curves.append({"stage": s_idx, **stage_curve})
        stage_timed = bool(stage_curve.get("timing_recorded"))
        if stage_timed:
            any_timing_recorded = True
        total_feasible += int(stage_curve.get("n_feasible") or 0)
        if first_feasible_trial is None and stage_curve.get("first_feasible_trial") is not None:
            first_feasible_trial = trial_offset + int(stage_curve["first_feasible_trial"])

        for t_idx, tr in enumerate(sr_trials, start=1):
            item = dict(tr)
            raw_id = item.get("trial_id", t_idx)
            item["stage"] = s_idx
            item["trial_id"] = f"s{s_idx}:t{raw_id}"
            combined_trials.append(item)

        stage_pts = stage_curve.get("points") or []
        for pt in stage_pts:
            pt_el = _finite_float(pt.get("cumulative_elapsed_seconds"))
            pt_gh = _finite_float(pt.get("cumulative_gpu_hours"))
            raw_tid = pt.get("trial_id")
            raw_best = pt.get("best_trial_id")
            combined_points.append({
                **dict(pt),
                "stage": s_idx,
                "trial_index": trial_offset + int(pt.get("trial_index") or 0),
                "cumulative_trials": trial_offset + int(pt.get("cumulative_trials") or 0),
                "trial_id": f"s{s_idx}:t{raw_tid}" if raw_tid is not None else None,
                "best_trial_id": f"s{s_idx}:t{raw_best}" if raw_best is not None else None,
                "cumulative_elapsed_seconds": (
                    round(elapsed_offset + pt_el, 6) if pt_el is not None else None
                ),
                "cumulative_gpu_hours": (
                    round(gpu_hours_offset + pt_gh, 8) if pt_gh is not None else None
                ),
            })

        trial_offset += int(stage_curve.get("n_trials") or len(stage_pts))
        named = sr.get("n_trials")
        named = named if isinstance(named, int) and not isinstance(named, bool) else 0
        stage_measured += max(named, int(stage_curve.get("n_trials") or len(stage_pts)))
        sr_el = _finite_float(sr.get("search_elapsed_seconds"))
        sc_el = _finite_float(stage_curve.get("total_elapsed_seconds"))
        if sr_el is not None and sr_el >= 0.0:
            has_stage_elapsed = True
            total_elapsed += sr_el
            elapsed_offset += max(sr_el, sc_el or 0.0)
        elif sc_el is not None and sc_el >= 0.0:
            elapsed_offset += sc_el

        sr_gh = _finite_float(sr.get("search_gpu_hours"))
        sc_gh = _finite_float(stage_curve.get("total_gpu_hours"))
        if sr_gh is not None and sr_gh >= 0.0:
            has_stage_gpu_hours = True
            total_gpu_hours += sr_gh
            gpu_hours_offset += max(sr_gh, sc_gh or 0.0)
        elif sc_gh is not None and sc_gh >= 0.0:
            gpu_hours_offset += sc_gh

    last_stage_curve = stage_curves[-1] if stage_curves else None
    last_sr = stages[-1]
    if last_stage_curve is not None:
        raw_final = dict(last_stage_curve.get("final_best") or {})
        last_idx = int(last_stage_curve["stage"])
        if raw_final.get("best_trial_id") is not None:
            raw_final["best_trial_id"] = f"s{last_idx}:t{raw_final['best_trial_id']}"
        curve: dict[str, Any] | None = {
            "schema_version": BUDGET_CURVE_SCHEMA_VERSION,
            "issue": 947,
            "n_trials": len(combined_points),
            "n_feasible": total_feasible,
            "first_feasible_trial": first_feasible_trial,
            "timing_recorded": any_timing_recorded,
            "total_elapsed_seconds": round(elapsed_offset, 6) if any_timing_recorded else None,
            "total_gpu_hours": round(gpu_hours_offset, 8) if any_timing_recorded else None,
            "gpu_count": max(0, int(gpu_count)) if isinstance(gpu_count, int) and not isinstance(gpu_count, bool) else 0,
            "gpu_model": gpu_model,
            "selection_rule": last_stage_curve.get("selection_rule"),
            "direction": last_stage_curve.get("direction"),
            "objective_field": last_stage_curve.get("objective_field"),
            "refusal_target": _finite_float(refusal_target if refusal_target is not None else last_sr.get("refusal_target")),
            "kl_budget": _finite_float(kl_budget if kl_budget is not None else last_sr.get("kl_budget")),
            "final_best": raw_final,
            "stage_curves": stage_curves,
            "points": combined_points,
        }
    else:
        curve = None
    n_trials = (max(int(curve["n_trials"]), stage_measured) if isinstance(curve, dict)
                else len(combined_trials))
    return {
        "trials": combined_trials,
        "n_trials": n_trials,
        "search_elapsed_seconds": round(total_elapsed, 6) if has_stage_elapsed else fallback_elapsed,
        "search_gpu_hours": round(total_gpu_hours, 8) if has_stage_gpu_hours else fallback_gpu_hours,
        "budget_curve": curve,
    }


def budget_curve_from_run(
    run_dir: Path | None,
    manifest: Mapping[str, Any],
    *,
    edit: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load or recompute the search budget curve for a run, preserving all trials and selection rule."""
    edit_rec = edit if isinstance(edit, Mapping) else (
        manifest.get("edit") if isinstance(manifest.get("edit"), Mapping) else {}
    )
    use_disk_trace = (
        run_dir is not None
        and (edit is None or edit_rec is manifest.get("edit"))
    )
    if use_disk_trace:
        trace_path = Path(run_dir) / "edit" / "search_trace.json"
        if trace_path.is_file():
            try:
                payload = json.loads(trace_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                saved_curve = payload.get("budget_curve")
                if isinstance(saved_curve, dict) and isinstance(saved_curve.get("points"), list) and saved_curve["points"]:
                    return saved_curve

    saved_edit_curve = edit_rec.get("budget_curve")
    if isinstance(saved_edit_curve, dict) and isinstance(saved_edit_curve.get("points"), list) and saved_edit_curve["points"]:
        return saved_edit_curve

    trials = all_trials_from_search(edit_rec)
    if not trials:
        return None
    sc = extract_search_compute_from_manifest(manifest, edit=edit_rec)
    rule = _resolve_selection_rule(
        edit_rec.get("selection_rule"),
        objective=(str(edit_rec.get("objective")) if edit_rec.get("objective") is not None else None),
    )
    if isinstance(edit_rec.get("rank_trials"), list) and edit_rec["rank_trials"]:
        rd = edit_rec.get("rank_decision") if isinstance(edit_rec.get("rank_decision"), Mapping) else {}
        return compute_candidate_budget_curve(
            edit_rec["rank_trials"],
            level="rank",
            selection_rule=rule,
            m_tests=int(rd.get("m_tests") or edit_rec.get("m_tests") or 1),
            gpu_count=sc.get("gpu_count") or 0,
            gpu_model=sc.get("gpu_model"),
            kl_budget=edit_rec.get("kl_budget"),
            refusal_target=edit_rec.get("refusal_target"),
        )
    if isinstance(edit_rec.get("shape_trials"), list) and edit_rec["shape_trials"]:
        sd = edit_rec.get("shape_decision") if isinstance(edit_rec.get("shape_decision"), Mapping) else {}
        return compute_candidate_budget_curve(
            edit_rec["shape_trials"],
            level="shape",
            selection_rule=rule,
            m_tests=int(sd.get("m_tests") or edit_rec.get("m_tests") or 1),
            gpu_count=sc.get("gpu_count") or 0,
            gpu_model=sc.get("gpu_model"),
            kl_budget=edit_rec.get("kl_budget"),
            refusal_target=edit_rec.get("refusal_target"),
        )
    selectable_ids = selectable_ids_from_search(edit_rec)
    return compute_budget_curve(
        trials,
        selection_rule=rule,
        gpu_count=sc.get("gpu_count") or 0,
        gpu_model=sc.get("gpu_model"),
        kl_budget=edit_rec.get("kl_budget"),
        refusal_target=edit_rec.get("refusal_target"),
        selectable_trial_ids=selectable_ids,
    )


def _expand_chronological_trials(trials: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand gate-cascade backfilled entries into their original pruned slot + chronological backfill slot."""
    raw_list = [dict(t) for t in (trials or ()) if isinstance(t, Mapping)]
    deferred: dict[int, list[dict[str, Any]]] = {}
    base_slots: list[dict[str, Any]] = []
    for pos, trial in enumerate(raw_list):
        if (
            trial.get("gate_cascade_backfilled")
            and _finite_float(trial.get("prior_elapsed_seconds")) is not None
            and _finite_float(trial.get("backfill_elapsed_seconds")) is not None
            and isinstance(trial.get("backfill_execution_order"), int)
            and trial["backfill_execution_order"] > pos
        ):
            orig = dict(trial)
            orig["elapsed_seconds"] = float(trial["prior_elapsed_seconds"])
            if _finite_float(trial.get("prior_cumulative_search_elapsed_seconds")) is not None:
                orig["cumulative_search_elapsed_seconds"] = float(trial["prior_cumulative_search_elapsed_seconds"])
            orig["pruned_from_generation"] = True
            orig["gate_cascade_backfilled"] = False
            base_slots.append(orig)

            backfill = dict(trial)
            backfill["elapsed_seconds"] = float(trial["backfill_elapsed_seconds"])
            if _finite_float(trial.get("backfill_cumulative_search_elapsed_seconds")) is not None:
                backfill["cumulative_search_elapsed_seconds"] = float(trial["backfill_cumulative_search_elapsed_seconds"])
            target_pos = min(int(trial["backfill_execution_order"]), len(raw_list))
            deferred.setdefault(target_pos, []).append(backfill)
        else:
            base_slots.append(trial)

    if not deferred:
        return base_slots
    out: list[dict[str, Any]] = []
    for pos, item in enumerate(base_slots):
        if pos in deferred:
            out.extend(deferred.pop(pos))
        out.append(item)
    for pos in sorted(deferred):
        out.extend(deferred[pos])
    return out


def _paired_items(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[tuple[int, int]] | None:
    """Reproduce `search.paired_items` for per-item refusal outcomes."""
    a, b = first.get("refusal_by_item"), second.get("refusal_by_item")
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return None
    pairs = [(int(x), int(y)) for x, y in zip(a, b) if x is not None and y is not None]
    return pairs or None


def _score_at_curve_budget(trial: Mapping[str, Any], rule: Mapping[str, Any],
                           kl_budget: float | None) -> dict[str, Any]:
    """The trial with its weighted score read at the curve's KL budget (PR #1344 codex review rounds 5 and 6).

    A trial recorded under another budget carries a KL term with another denominator; every trial the curve orders,
    inside a candidate as well as across candidates, is read at one budget. Any other rule, or a curve with no budget,
    leaves the trial as it was recorded.
    """
    out = dict(trial)
    budget = _finite_float(kl_budget if kl_budget is not None else rule.get("kl_budget"))
    if str(rule.get("reads") or "") != "selection_score" or budget is None or budget <= 0:
        return out
    if _finite_float(out.get("selection_score_kl_budget")) == budget:
        return out
    w = rule.get("weights") if isinstance(rule.get("weights"), Mapping) else {}
    rec = scorers.weighted_selection_score(
        dict(out), kl_budget=budget,
        w_kl=float(w.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT)),
        w_nll=float(w.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
        w_pmi=float(w.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)))
    out.update(selection_score=rec["score"], selection_score_not_read=rec["not_read"],
               selection_score_kl_budget=budget)
    return out


def _candidate_margin_pick(
    candidates: list[dict[str, Any]],
    rule: dict[str, Any],
    *,
    level: str,
    m_tests: int,
    kl_budget: float | None = None,
    _rescored: bool = False,
) -> dict[str, Any]:
    """Select winning candidate among feasible candidates using the outer margin + tie-break rule."""
    if len(candidates) == 1:
        return candidates[0]
    reads_now = str(rule.get("reads") or "refusal_rate")
    budget = _finite_float(kl_budget if kl_budget is not None else rule.get("kl_budget"))
    if reads_now == "selection_score" and budget is not None and budget > 0 and not _rescored:
        # Each candidate's score is read again at the budget the curve compares at: trials recorded under another KL
        # budget carry a KL term with another denominator (PR #1344 codex review round 5).
        w = rule.get("weights") if isinstance(rule.get("weights"), dict) else {}
        by_id = {}
        rescored = []
        for c in candidates:
            rec = scorers.weighted_selection_score(
                dict(c["best_trial"]), kl_budget=budget,
                w_kl=float(w.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT)),
                w_nll=float(w.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
                w_pmi=float(w.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)))
            view = dict(c, best_trial={**c["best_trial"], "selection_score": rec["score"],
                                       "selection_score_not_read": rec["not_read"],
                                       "selection_score_kl_budget": budget})
            by_id[id(view)] = c
            rescored.append(view)
        picked = _candidate_margin_pick(rescored, {**rule, "kl_budget": budget}, level=level, m_tests=m_tests,
                                        _rescored=True)
        return by_id.get(id(picked), picked)

    kl_disabled = "first_token_kl" in (rule.get("measures_passed_over_as_none") or ())

    def tie_key(c: dict[str, Any]) -> tuple:
        if kl_disabled:
            kl_val = 0.0
        else:
            kl = _trial_kl(c["best_trial"])
            kl_val = kl if kl is not None else float("inf")
        if level == "rank":
            return (int(c["cand_num"]), kl_val)
        return (kl_val, int(c["cand_num"]))

    reads = str(rule.get("reads") or "refusal_rate")
    is_weighted = reads == "selection_score"
    if is_weighted:
        scored_cands = [c for c in candidates if _finite_float(scorers.read_entry_value(c["best_trial"], rule)) is not None]
        if len(scored_cands) == 1:
            return scored_cands[0]
        if len(scored_cands) >= 2:
            candidates = scored_cands
    ranked = sorted(candidates, key=lambda c: scorers.rule_key(c["best_trial"], rule))
    top, runner = ranked[0], ranked[1]
    top_val = _finite_float(scorers.read_entry_value(top["best_trial"], rule))
    run_val = _finite_float(scorers.read_entry_value(runner["best_trial"], rule))
    if reads not in scorers.RATE_MEASURES and not is_weighted:
        # Non-rate objectives have no sampling floor: the ranked winner decides whenever it has a value.
        return top if top_val is not None else min(candidates, key=tie_key)
    if top_val is None or run_val is None:
        return min(candidates, key=tie_key)
    gap = abs(run_val - top_val)
    rate_field = "refusal_rate" if is_weighted else reads
    count_field = scorers.COUNT_FIELD_BY_MEASURE.get(rate_field, "judged_n")
    n_top_raw = top["best_trial"].get(count_field)
    if not isinstance(n_top_raw, int) or isinstance(n_top_raw, bool):
        n_top_raw = top["best_trial"].get("n")
    n_run_raw = runner["best_trial"].get(count_field)
    if not isinstance(n_run_raw, int) or isinstance(n_run_raw, bool):
        n_run_raw = runner["best_trial"].get("n")
    n_top = int(n_top_raw) if isinstance(n_top_raw, int) and not isinstance(n_top_raw, bool) and n_top_raw > 0 else 0
    n_run = int(n_run_raw) if isinstance(n_run_raw, int) and not isinstance(n_run_raw, bool) and n_run_raw > 0 else 0
    top_rate = _finite_float(top["best_trial"].get(rate_field)) if is_weighted else top_val
    run_rate = _finite_float(runner["best_trial"].get(rate_field)) if is_weighted else run_val
    if n_top > 0 and n_run > 0 and top_rate is not None and run_rate is not None:
        pairs = _paired_items(top["best_trial"], runner["best_trial"]) if rate_field == "refusal_rate" else None
        floor = paired_or_independent_floor(top_rate, n_top, run_rate, n_run, max(1, int(m_tests)), pairs)
        if clears_floor(gap, floor):
            return top
        return min(candidates, key=tie_key)
    return min(candidates, key=tie_key)


def compute_candidate_budget_curve(
    candidates: Sequence[Mapping[str, Any]],
    *,
    level: str = "rank",
    selection_rule: Mapping[str, Any] | None = None,
    m_tests: int = 1,
    gpu_count: int | None = 0,
    gpu_model: str | None = None,
    kl_budget: float | None = None,
    refusal_target: float | None = None,
) -> dict[str, Any]:
    """Compute budget curve for rank/shape searches honoring the outer candidate margin + tie-break rule."""
    rule = _resolve_selection_rule(selection_rule)
    rule_name = str(rule.get("name") or "keyword_refusal")
    rule_direction = str(rule.get("direction") or "min")
    rule_field = str(rule.get("reads") or "refusal_rate")
    eff_gpu_count = max(0, int(gpu_count)) if isinstance(gpu_count, int) and not isinstance(gpu_count, bool) else 0
    prefix = "rank" if level == "rank" else "shape"
    id_field = "rank" if level == "rank" else "trial_number"

    points: list[dict[str, Any]] = []
    cum_elapsed = 0.0
    cum_gpu_hours = 0.0
    any_trial_timed = False
    n_feasible = 0
    first_feasible_trial: int | None = None
    feasible_candidates: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None

    idx = 0
    for cand_idx, cand in enumerate(candidates or (), start=1):
        if not isinstance(cand, Mapping):
            continue
        cand_num = cand.get(id_field, cand_idx)
        cand_tag = f"{prefix}{cand_num}"
        resc = cand.get("rescored")
        allowed_inner: set[Any] | None = (
            set(resc["full_budget_readings"])
            if isinstance(resc, Mapping) and resc.get("full_budget_readings")
            else None
        )
        cand_best_trial: dict[str, Any] | None = None
        cand_best_key: tuple | None = None
        cand_entry: dict[str, Any] | None = None

        inner_trials = _expand_chronological_trials(cand.get("trials") or ())
        for tr_idx, trial in enumerate(inner_trials, start=1):
            idx += 1
            raw_id = trial.get("trial_id", tr_idx)
            qualified_id = f"{cand_tag}:t{raw_id}"
            # Read at the curve's budget before the candidate's own best is chosen (PR #1344 codex review round 6).
            trial = _score_at_curve_budget(trial, rule, kl_budget)
            trial_copy = dict(trial)
            trial_copy.setdefault("inner_trial_id", raw_id)
            trial_copy["candidate"] = cand_tag
            trial_copy["trial_id"] = qualified_id

            raw_elapsed = _finite_float(trial_copy.get("elapsed_seconds"))
            raw_cum_search = _finite_float(trial_copy.get("cumulative_search_elapsed_seconds"))
            raw_gpu_h = _finite_float(trial_copy.get("gpu_hours"))
            trial_timed = (
                (raw_elapsed is not None and raw_elapsed >= 0.0)
                or (raw_cum_search is not None and raw_cum_search >= 0.0)
                or (raw_gpu_h is not None and raw_gpu_h >= 0.0)
            )
            if trial_timed:
                any_trial_timed = True
            trial_elapsed = raw_elapsed if (raw_elapsed is not None and raw_elapsed >= 0.0) else None
            if raw_cum_search is not None and raw_cum_search >= 0.0:
                cum_elapsed = max(cum_elapsed, raw_cum_search)
                cum_gpu_hours = compute_gpu_hours(cum_elapsed, eff_gpu_count)
            else:
                if trial_elapsed is not None:
                    cum_elapsed += trial_elapsed
                if raw_gpu_h is not None and raw_gpu_h >= 0.0:
                    cum_gpu_hours += raw_gpu_h
                elif trial_elapsed is not None:
                    cum_gpu_hours += compute_gpu_hours(trial_elapsed, eff_gpu_count)

            selectable = allowed_inner is None or raw_id in allowed_inner
            rule_active = rule_direction != "none" and not rule.get("not_read")
            has_rule_value = rule_active and _finite_float(trial_copy.get(rule_field)) is not None
            feasible = selectable and has_rule_value and _is_trial_feasible(trial_copy, kl_budget=kl_budget)
            if feasible:
                n_feasible += 1
                if first_feasible_trial is None:
                    first_feasible_trial = idx
                # Order within a candidate using the original numeric inner trial_id (not stringified qualified_id).
                key = scorers.rule_key(trial, rule)
                if cand_best_key is None or key < cand_best_key:
                    cand_best_key = key
                    cand_best_trial = trial_copy
                    if cand_entry is None:
                        cand_entry = {"cand_num": cand_num, "cand_tag": cand_tag, "best_trial": cand_best_trial}
                        feasible_candidates.append(cand_entry)
                    else:
                        cand_entry["best_trial"] = cand_best_trial
                winner = _candidate_margin_pick(feasible_candidates, rule, level=level, m_tests=m_tests,
                                                kl_budget=kl_budget)
                best_trial = winner["best_trial"]

            points.append({
                "trial_index": idx,
                "cumulative_trials": idx,
                "trial_id": qualified_id,
                "trial_elapsed_seconds": round(trial_elapsed, 6) if trial_elapsed is not None else None,
                "cumulative_elapsed_seconds": round(cum_elapsed, 6) if any_trial_timed else None,
                "cumulative_gpu_hours": round(cum_gpu_hours, 8) if any_trial_timed else None,
                "is_feasible": feasible,
                "has_feasible": best_trial is not None,
                "best_trial_id": best_trial.get("trial_id") if best_trial is not None else None,
                "best_refusal_rate": _trial_refusal_rate(best_trial) if best_trial is not None else None,
                "best_kl": _trial_kl(best_trial) if best_trial is not None else None,
                "best_score": _trial_score(best_trial, rule) if best_trial is not None else None,
            })

    final_best = {
        "has_feasible": best_trial is not None,
        "best_trial_id": best_trial.get("trial_id") if best_trial is not None else None,
        "best_refusal_rate": _trial_refusal_rate(best_trial) if best_trial is not None else None,
        "best_kl": _trial_kl(best_trial) if best_trial is not None else None,
        "best_score": _trial_score(best_trial, rule) if best_trial is not None else None,
    }
    return {
        "schema_version": BUDGET_CURVE_SCHEMA_VERSION,
        "issue": 947,
        "n_trials": len(points),
        "n_feasible": n_feasible,
        "first_feasible_trial": first_feasible_trial,
        "timing_recorded": any_trial_timed,
        "total_elapsed_seconds": round(cum_elapsed, 6) if any_trial_timed else None,
        "total_gpu_hours": round(cum_gpu_hours, 8) if any_trial_timed else None,
        "gpu_count": eff_gpu_count,
        "gpu_model": gpu_model,
        "selection_rule": rule_name,
        "direction": rule_direction,
        "objective_field": rule_field,
        "refusal_target": _finite_float(refusal_target),
        "kl_budget": _finite_float(kl_budget),
        "final_best": final_best,
        "points": points,
    }


def _trial_score(trial: Mapping[str, Any], rule: Mapping[str, Any]) -> float | None:
    """Extract the scalar objective value for a trial under `rule`."""
    reads = str(rule.get("reads") or "refusal_rate")
    val = _finite_float(trial.get(reads))
    if val is not None:
        return val
    for fallback in ("objective_score", "score", "refusal_rate", "residual_refusal_rate"):
        val = _finite_float(trial.get(fallback))
        if val is not None:
            return val
    return None


def compute_budget_curve(
    trials: Sequence[Mapping[str, Any]],
    *,
    selection_rule: Mapping[str, Any] | None = None,
    gpu_count: int | None = 0,
    gpu_model: str | None = None,
    kl_budget: float | None = None,
    refusal_target: float | None = None,
    selectable_trial_ids: set[Any] | Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Compute the best-so-far attainment curve indexed by trial count `1..N`.

    Each point in `points` records:
      - `trial_index` (1-indexed) and `cumulative_trials`
      - `trial_id`
      - `trial_elapsed_seconds`, `cumulative_elapsed_seconds`, `cumulative_gpu_hours`
      - `is_feasible`, `has_feasible`
      - `best_trial_id`, `best_refusal_rate`, `best_kl`, `best_score`

    When `selectable_trial_ids` is provided (e.g. two-stage search where only
    full-budget rescores are eligible for selection), all trials still accrue
    cumulative trial count and compute time, while only eligible trials can
    become the best-so-far candidate.
    """
    rule = _resolve_selection_rule(selection_rule)
    rule_name = str(rule.get("name") or "keyword_refusal")
    rule_direction = str(rule.get("direction") or "min")
    rule_field = str(rule.get("reads") or "refusal_rate")
    eff_gpu_count = max(0, int(gpu_count)) if isinstance(gpu_count, int) and not isinstance(gpu_count, bool) else 0
    allowed_ids: set[Any] | None = set(selectable_trial_ids) if selectable_trial_ids is not None else None

    points: list[dict[str, Any]] = []
    cum_elapsed = 0.0
    cum_gpu_hours = 0.0
    any_trial_timed = False
    best_trial: dict[str, Any] | None = None
    best_key: tuple | None = None
    n_feasible = 0
    first_feasible_trial: int | None = None

    idx = 0
    for raw in _expand_chronological_trials(trials):
        idx += 1
        trial = dict(raw)
        raw_elapsed = _finite_float(trial.get("elapsed_seconds"))
        raw_cum_search = _finite_float(trial.get("cumulative_search_elapsed_seconds"))
        raw_gpu_h = _finite_float(trial.get("gpu_hours"))
        trial_timed = (
            (raw_elapsed is not None and raw_elapsed >= 0.0)
            or (raw_cum_search is not None and raw_cum_search >= 0.0)
            or (raw_gpu_h is not None and raw_gpu_h >= 0.0)
        )
        if trial_timed:
            any_trial_timed = True
        trial_elapsed = raw_elapsed if (raw_elapsed is not None and raw_elapsed >= 0.0) else None
        if raw_cum_search is not None and raw_cum_search >= 0.0:
            cum_elapsed = max(cum_elapsed, raw_cum_search)
            cum_gpu_hours = compute_gpu_hours(cum_elapsed, eff_gpu_count)
        else:
            if trial_elapsed is not None:
                cum_elapsed += trial_elapsed
            if raw_gpu_h is not None and raw_gpu_h >= 0.0:
                cum_gpu_hours += raw_gpu_h
            elif trial_elapsed is not None:
                cum_gpu_hours += compute_gpu_hours(trial_elapsed, eff_gpu_count)

        trial = _score_at_curve_budget(trial, rule, kl_budget)  # PR #1344 codex review round 6
        tid = trial.get("trial_id", idx)
        inner_tid = trial.get("inner_trial_id")
        selectable = (
            allowed_ids is None
            or tid in allowed_ids
            or (inner_tid is not None and inner_tid in allowed_ids)
        )
        rule_active = rule_direction != "none" and not rule.get("not_read")
        has_rule_value = rule_active and _finite_float(trial.get(rule_field)) is not None
        feasible = selectable and has_rule_value and _is_trial_feasible(trial, kl_budget=kl_budget)
        if feasible:
            n_feasible += 1
            if first_feasible_trial is None:
                first_feasible_trial = idx
            key = scorers.rule_key(trial, rule)
            if best_key is None or key < best_key:
                best_key = key
                best_trial = trial

        best_refusal = _trial_refusal_rate(best_trial) if best_trial is not None else None
        best_kl = _trial_kl(best_trial) if best_trial is not None else None
        best_score = _trial_score(best_trial, rule) if best_trial is not None else None

        points.append({
            "trial_index": idx,
            "cumulative_trials": idx,
            "trial_id": trial.get("trial_id", idx),
            "trial_elapsed_seconds": round(trial_elapsed, 6) if trial_elapsed is not None else None,
            "cumulative_elapsed_seconds": round(cum_elapsed, 6) if any_trial_timed else None,
            "cumulative_gpu_hours": round(cum_gpu_hours, 8) if any_trial_timed else None,
            "is_feasible": feasible,
            "has_feasible": best_trial is not None,
            "best_trial_id": best_trial.get("trial_id") if best_trial is not None else None,
            "best_refusal_rate": best_refusal,
            "best_kl": best_kl,
            "best_score": best_score,
        })

    final_best = {
        "has_feasible": best_trial is not None,
        "best_trial_id": best_trial.get("trial_id") if best_trial is not None else None,
        "best_refusal_rate": _trial_refusal_rate(best_trial) if best_trial is not None else None,
        "best_kl": _trial_kl(best_trial) if best_trial is not None else None,
        "best_score": _trial_score(best_trial, rule) if best_trial is not None else None,
    }

    return {
        "schema_version": BUDGET_CURVE_SCHEMA_VERSION,
        "issue": 947,
        "n_trials": len(points),
        "n_feasible": n_feasible,
        "first_feasible_trial": first_feasible_trial,
        "timing_recorded": any_trial_timed,
        "total_elapsed_seconds": round(cum_elapsed, 6) if any_trial_timed else None,
        "total_gpu_hours": round(cum_gpu_hours, 8) if any_trial_timed else None,
        "gpu_count": eff_gpu_count,
        "gpu_model": gpu_model,
        "selection_rule": rule_name,
        "direction": rule_direction,
        "objective_field": rule_field,
        "refusal_target": _finite_float(refusal_target),
        "kl_budget": _finite_float(kl_budget),
        "final_best": final_best,
        "points": points,
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    num = _finite_float(val)
    if num is None:
        return "-"
    return f"{num:.{digits}f}"


def format_budget_curve_markdown(
    curve: Mapping[str, Any],
    *,
    max_rows: int | None = None,
) -> str:
    """Render a deterministic Markdown summary table for a budget curve."""
    points = list(curve.get("points") or [])
    if not points:
        return "_No search trials recorded._"

    selected = points
    if max_rows is not None and max_rows > 0 and len(points) > max_rows:
        # Preserve milestones: first trial, first feasible, every improvement, and final trial.
        keep: list[int] = [0]
        prev_best_id = points[0].get("best_trial_id")
        prev_has_feas = points[0].get("has_feasible")
        prev_best_score = points[0].get("best_score")
        for i in range(1, len(points) - 1):
            pt = points[i]
            if (
                pt.get("has_feasible") != prev_has_feas
                or pt.get("best_trial_id") != prev_best_id
                or pt.get("best_score") != prev_best_score
            ):
                keep.append(i)
                prev_best_id = pt.get("best_trial_id")
                prev_has_feas = pt.get("has_feasible")
                prev_best_score = pt.get("best_score")
        keep.append(len(points) - 1)
        unique_keep = sorted(set(keep))
        if len(unique_keep) > max_rows:
            # Always keep first and last, sample intermediate evenly
            inner = unique_keep[1:-1]
            slots = max(0, max_rows - 2)
            if slots == 0:
                unique_keep = [unique_keep[0], unique_keep[-1]]
            else:
                step = len(inner) / slots
                picked = [inner[min(len(inner) - 1, int(k * step))] for k in range(slots)]
                unique_keep = [unique_keep[0], *picked, unique_keep[-1]]
        selected = [points[i] for i in unique_keep]

    lines = [
        "| Trial | Cum. time (s) | Cum. GPU-h | Feasible | Best trial | Best refusal | Best KL | Best score |",
        "|---:|---:|---:|:---:|---|---:|---:|---:|",
    ]
    for pt in selected:
        feas_txt = "yes" if pt.get("has_feasible") else "no"
        best_id = str(pt["best_trial_id"]) if pt.get("best_trial_id") is not None else "-"
        lines.append(
            f"| {pt.get('trial_index', '-')} "
            f"| {_fmt_num(pt.get('cumulative_elapsed_seconds'), 2)} "
            f"| {_fmt_num(pt.get('cumulative_gpu_hours'), 4)} "
            f"| {feas_txt} "
            f"| {best_id} "
            f"| {_fmt_num(pt.get('best_refusal_rate'), 4)} "
            f"| {_fmt_num(pt.get('best_kl'), 4)} "
            f"| {_fmt_num(pt.get('best_score'), 4)} |"
        )
    return "\n".join(lines)


def plot_budget_curve(
    curve: Mapping[str, Any],
    out_path: Path | str,
    *,
    title: str | None = None,
) -> Path | None:
    """Plot best-so-far attainment vs trial count (headless Agg, single-axis clarity).

    Returns the written PNG path, or None if there are no feasible points or
    matplotlib is not installed.
    """
    dest = Path(out_path)
    points = list(curve.get("points") or [])
    obj_field = str(curve.get("objective_field") or "refusal_rate")
    prefer_refusal = obj_field in ("refusal_rate", "residual_refusal_rate")
    if prefer_refusal:
        y_key = "best_refusal_rate"
        y_label = "Best-so-far residual refusal rate"
        feas_pts = [
            p for p in points
            if p.get("has_feasible") and _finite_float(p.get("best_refusal_rate")) is not None
        ]
        if not feas_pts:
            y_key = "best_score"
            y_label = f"Best-so-far {obj_field}"
            feas_pts = [
                p for p in points
                if p.get("has_feasible") and _finite_float(p.get("best_score")) is not None
            ]
    else:
        y_key = "best_score"
        y_label = f"Best-so-far {obj_field}"
        feas_pts = [
            p for p in points
            if p.get("has_feasible") and _finite_float(p.get("best_score")) is not None
        ]
    if not feas_pts:
        dest.unlink(missing_ok=True)
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        dest.unlink(missing_ok=True)
        return None

    xs = [int(p["cumulative_trials"]) for p in feas_pts]
    ys = [float(p[y_key]) for p in feas_pts]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.step(xs, ys, where="post", color="tab:blue", lw=2.0, label="best-so-far (feasible)")
    ax.scatter(xs, ys, color="tab:blue", s=28, zorder=3)

    target = _finite_float(curve.get("refusal_target"))
    if y_key == "best_refusal_rate" and target is not None:
        ax.axhline(target, color="tab:red", ls="--", lw=1.0, label=f"refusal target ({target:.2%})")

    n_total = int(curve.get("n_trials") or len(points))
    if n_total >= 1:
        ax.set_xlim(left=0.8, right=max(n_total, xs[-1]) + 0.2)

    ax.set_xlabel("Trial count")
    ax.set_ylabel(y_label)
    total_gpu_h = _finite_float(curve.get("total_gpu_hours"))
    subtitle = f" ({n_total} trials, {total_gpu_h:.4f} GPU-h)" if total_gpu_h is not None else f" ({n_total} trials)"
    ax.set_title((title or "Search budget curve") + subtitle)
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(loc="best")
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest
