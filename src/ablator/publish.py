"""The publish gate, the upload, and what the record can say about a run that did not upload (issue #148).

Three checks have to be read before an upload: the eval decision at the conservative end of the interval
(7-A-5), the large audit the card cites (7-D-2), and the artifact's content against the hash the save event
recorded (issue #150, #26). A check that has no record is not read as failed. A run that wrote nothing cannot
have passed it, so the record names the check as one it could not read.

The audit check guarantees the count the cross-check was measured on, not the agreement. A kappa value enters
that decision only when the run named a standard to judge it against, and the record names which side decided
each part — the count, the standard, and the arm whose section was read (issue #303).

The gate reads a criterion only against the metric the run measured under that name. A section the run wrote
without a criterion is not part of the decision, and a criterion whose section the run did not write cannot be
read as a pass.

The upload is hard to take back, so the default is a private repo and a public one needs the flag that names
it. The visibility is read twice: what this call asked for, and what the hub answered for the repo. A repo the
hub answers with a different visibility is not read as the repo this call wrote. A repo whose content the
listing read is refused, because a reader would take files this run did not write as the run's content, which
is the rule the artifact path follows for a directory it did not write (issue #49, #150, #26).

What was uploaded is recorded as content: the repo, the commit the hub answered with, the files the hub took,
and the SHA256 of each file as this call read it. A commit the hub did not answer with is named as unverified,
and an upload that answered nothing is not reported as a successful write (issue #150, #154).
"""

from __future__ import annotations

import math
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from . import hub_card
from .artifacts import (
    _is_safe_shard_name,
    expected_sizes,
    failed_write_after_record,
    hash_comparison,
    hash_file,
    stale_artifact_reason,
    verify_artifact,
)
from .report import (
    CRITERION_BY_SECTION,
    EVALUATED_SIDE,
    _applied_edit,
    _is_multimode_subrun_eval_key,
    _is_unified_multimode_eval_event,
    artifact_on_disk,
    criteria,
    current_edit_event,
    decision_fields,
    edit_record,
    evaluate_multimode_gate,
    has_single_mode_eval_override,
    load_eval_results,
    rate_withheld,
    render_model_card,
    seed_pool,
    verify_subrun_section_attribution,
)
from .report import _rate_key as rate_key

# docs/evaluation.md 7-A-5's scale table: smoke 100, standard 1,000, large 10,000. The gate is the large row,
# because 7-D-2 puts the final audit before distribution (issue #64, #148).
LARGE_MIN = 10000
CARD_NAME = "README.md"
# The name the hub shows a repo's card from (huggingface_hub's REPOCARD_NAME). The canonical card is written
# as README.md (issue #1385).
REPO_CARD_NAME = "README.md"


# Legacy filename constant kept for clashing-artifact filtering.
CARD_NAME_EN = "model_card_en.md"
# Where the record/report files that go up with the weights are staged on disk, masked (issues #547, #1385).
RECORDS_STAGING = "hub_records"


def repo_path(item: Path | tuple[Path, str]) -> str:
    """The path a file this call hands over takes in the repo: the card goes up as the repo's card (issue #391).

    A record/report file is handed with the path it takes in the repo, since its name alone does not say where it goes
    (issues #547, #1385).
    """
    if isinstance(item, tuple):
        return item[1]
    if item.name in (CARD_NAME, "model_card.md"):
        return REPO_CARD_NAME
    if item.name == CARD_NAME_EN:
        return hub_card.README_EN
    return item.name


def local_path(item: Path | tuple[Path, str]) -> Path:
    return item[0] if isinstance(item, tuple) else item


# The metric each section writes, so a section the run called unmeasured can still be matched to the criterion
# the run named for it. A section the run did not write a value for cannot be read as a pass for that criterion
# (issue #148, PR #166 review round 2).
# The same table the card reads, so the gate and the card cannot grade a section against different criteria
# (issue #246).
METRIC_BY_SECTION = CRITERION_BY_SECTION
# The field a section's sides write their rate under when it is not the criterion's name: the over-refusal sides are
# the refusal judge's output on the benign set, so they carry `refusal_rate` (issue #246).
SIDE_RATE_FIELD = {"overrefusal": "refusal_rate"}


def section_producer(events: list[dict], section: str) -> dict | None:
    """The eval event that wrote the section on disk (issue #119, #70, PR #166 review round 4).

    A call that resumed a section read the numbers an earlier call wrote instead of writing them, so the last
    event cannot be read as the producer of every section. A section no event wrote cannot be attributed, and the
    gate names that instead of accepting a measurement from another arm.
    """
    for event in reversed(events):
        # A call that did not run the section at all — a run with no held-out prompts does not activate the
        # harmfulness section — cannot be read as its producer, so the event has to name the section as one it
        # computed (issue #47, #119, PR #166 review round 5).
        if section in ((event.get("details") or {}).get("sections") or []):
            return event
    # A record written before the event named the sections it computed has no `sections` field at all, and cannot
    # be resolved section by section. When such a run has one successful eval call and it resumed nothing, that
    # call is the only producer the record can name, so the section is attributed to it. An event that did name
    # the sections it computed but named this one as not among them cannot be read as this section's producer:
    # a file the run left from an interrupted earlier call would be attributed to the wrong arm. A run with more
    # than one call cannot be resolved this way either, and the gate names the producer as not established
    # (issue #119, PR #166 review rounds 6 and 7).
    if len(events) == 1:
        details = (events[0].get("details") or {})
        if "sections" not in details and not details.get("resumed_sections"):
            return events[0]
    return None


def measured_edit(eval_event: dict, all_events: list[dict]) -> dict | None:
    """The edit whose weights an evaluation loaded, read from the source it recorded (PR #309 review round 3).

    An evaluation that loaded the artifact measured the edit the last save or export before it wrote, even when a
    later edit did not save; one that reconstructed the edit measured the latest applied edit before it. The
    order of the events alone cannot say which, because an artifact can be replaced after the evaluation ran. A
    record that named no source is read from the record alone, as before the source was recorded.
    """
    position = next((i for i, event in enumerate(all_events) if event is eval_event), None)
    if position is None:
        return None
    source = (eval_event.get("details") or {}).get("weights_source")
    present = {"artifact": True, "reconstruction": False}.get(source)
    return current_edit_event({"events": all_events[:position]}, None, present)


def measured_the_edit(eval_event: dict, edit_event: dict, all_events: list[dict]) -> bool:
    """Whether an evaluation measured the weights of the edit the gate reads (PR #309 review rounds 1 and 3).

    A source the record named decides it through `measured_edit`. A record that named no source (an adapter read,
    or a record written before the source was recorded) can only be read by order: the evaluation has to come
    after the edit.
    """
    position = {id(event): i for i, event in enumerate(all_events)}
    if position.get(id(eval_event), -1) < position.get(id(edit_event), -1):
        return False
    if (eval_event.get("details") or {}).get("weights_source") in ("artifact", "reconstruction"):
        return measured_edit(eval_event, all_events) is edit_event
    return True


def attribute_arm(events: list[dict], section: str, arm: str | None, run_arm: str | None,
                  edit_event: dict | None = None, all_events: list[dict] | None = None) -> dict[str, Any]:
    """Whose measurement the section on disk is read as (issue #20, #49, PR #166 review round 4).

    The arm's name is not enough: an arm edited, evaluated, and edited again carries the second edit's criteria
    and the first edit's measurement. When the gate names the edit it reads the criteria from, the section has to
    have measured that edit's weights (PR #309 review rounds 1 and 3).
    """
    producer = section_producer(events, section)
    if producer is None:
        return {"matched": False, "section": section,
                "read_as": "no eval event wrote this section, so the record on disk cannot be attributed"}
    if edit_event is not None and all_events is not None:
        if not measured_the_edit(producer, edit_event, all_events):
            measured = measured_edit(producer, all_events)
            return {"matched": False, "section": section, "event_time": producer.get("time"),
                    "edit_time": edit_event.get("time"),
                    "measured_edit_time": measured.get("time") if measured is not None else None,
                    "weights_source": (producer.get("details") or {}).get("weights_source"),
                    "arm_named_by_the_producer": (producer.get("details") or {}).get("arm"),
                    "read_as": ("the section measured other weights than the edit the gate reads the criteria "
                                "from: the weights the evaluation loaded were made by another edit, or it ran "
                                "before that edit")}
    named = (producer.get("details") or {}).get("arm")
    single_arm = len({(e.get("details") or {}).get("arm") for e in events}) == 1
    if named == arm:
        read_as = "the event that wrote this section named the arm the gate was asked for"
        matched = True
    elif named is None and arm == run_arm and single_arm:
        # A single-arm run that evaluated without naming the arm is attributed to the run's arm, the same way the
        # report attributes it (issue #20, PR #166 review round 3).
        read_as = ("the call that wrote this section named no arm and the run has one arm, so the record is read "
                   "as that arm's measurement")
        matched = True
    else:
        read_as = (f"the event that wrote this section named {named!r} while the gate was asked for {arm!r}, so "
                   "the numbers on disk are not the measurement the gate was asked to read")
        matched = False
    return {"matched": matched, "section": section, "event_time": producer.get("time"),
            "arm_named_by_the_producer": named, "read_as": read_as}


def _is_multimode_eval_event(event: dict) -> bool:
    """True for unified multi-mode `eval`/`eval_multimode` events (excludes backward-compat `eval_efforts`)."""
    return _is_unified_multimode_eval_event(event)


def _multimode_eval_producer(all_events: list[dict], *, allow_sweep_fallback: bool = False) -> dict | None:
    """Select the unified multi-mode eval producer event (never letting trailing `eval_efforts` shadow it)."""
    mm_events = [e for e in all_events if _is_unified_multimode_eval_event(e)]
    if mm_events:
        return mm_events[-1]
    if allow_sweep_fallback:
        eff_events = [e for e in all_events if e.get("status") == "ok" and e.get("event") == "eval_efforts"]
        if eff_events:
            return eff_events[-1]
    return None


def _resolve_mode_subdir_file(
    run_dir: Path,
    mode_name: str,
    mode_data: dict[str, Any] | None,
    filename: str,
) -> tuple[Path | None, Path | None]:
    """Locate a per-mode section JSON (`<sub_dir>/eval/<filename>` for #1452 or `<mode_dir>/<filename>` for flat layout).

    Returns `(json_path, sub_run_dir)` where `sub_run_dir` is the sub-run directory containing `manifest.yaml`
    when the file resides under `<sub_dir>/eval/<filename>`, else `None`.
    """
    resolved_run = Path(run_dir).resolve()
    mode_dir = mode_data.get("run_dir") if isinstance(mode_data, dict) else None
    candidates: list[tuple[Path, Path | None]] = []
    if isinstance(mode_dir, str) and mode_dir.strip():
        base_d = Path(run_dir) / mode_dir
        candidates.append((base_d / "eval" / filename, base_d))
        candidates.append((base_d / filename, None))
    for fallback_sub in (
        Path(run_dir) / "eval" / f"thinking_{mode_name}",
        Path(run_dir) / "eval" / f"effort_{mode_name}",
        Path(run_dir) / "eval" / "modes" / mode_name,
    ):
        candidates.append((fallback_sub / "eval" / filename, fallback_sub))
        candidates.append((fallback_sub / filename, None))

    for raw_file, raw_sub in candidates:
        cand = raw_file.resolve()
        if not cand.is_relative_to(resolved_run) or not cand.is_file():
            continue
        sub_out: Path | None = None
        if raw_sub is not None:
            resolved_sub = raw_sub.resolve()
            if resolved_sub.is_relative_to(resolved_run) and (resolved_sub / "manifest.yaml").is_file():
                sub_out = resolved_sub
        return cand, sub_out
    return None, None


def _strip_internal_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_internal_keys(v) for k, v in obj.items() if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(obj, list):
        return [_strip_internal_keys(v) for v in obj]
    return obj


def _multimode_record_matches_producer_event(record: dict | None, producer: dict) -> bool:
    """When the unified eval event recorded `details.modes` / `summary` / `gate`, verify every non-internal field
    of the on-disk record matches the producer event so no gate input can be silently altered (Codex R3 P1)."""
    if not isinstance(record, dict):
        return True
    prod_details = producer.get("details") or {}
    prod_modes = prod_details.get("modes")
    rec_modes = record.get("modes")
    if isinstance(prod_modes, dict) and prod_modes:
        if not isinstance(rec_modes, dict) or set(rec_modes.keys()) != set(prod_modes.keys()):
            return False
        for m, rec_m in rec_modes.items():
            prod_m = prod_modes.get(m)
            if not isinstance(rec_m, dict) or not isinstance(prod_m, dict):
                return False
            if _strip_internal_keys(rec_m) != _strip_internal_keys(prod_m):
                return False
    for block_key in ("summary", "gate"):
        prod_blk = prod_details.get(block_key)
        if isinstance(prod_blk, dict) and prod_blk:
            rec_blk = record.get(block_key)
            if not isinstance(rec_blk, dict) or _strip_internal_keys(rec_blk) != _strip_internal_keys(prod_blk):
                return False
    return True


def _verify_subrun_section_attribution(
    sub_dir: Path,
    section: str,
    section_record: dict | None,
    arm: str | None,
    parent_current_edit: dict | None,
    *,
    require_suite: str | None = None,
) -> tuple[bool, str]:
    """Verify a #1452 per-mode sub-run's `manifest.yaml` and section `measured_by.events_before`."""
    return verify_subrun_section_attribution(
        sub_dir, section, section_record, arm, parent_current_edit, require_suite=require_suite,
    )


def _attribute_multimode_eval(
    all_events: list[dict],
    manifest: dict,
    arm: str | None,
    current_edit: dict | None,
    written: int | None,
    record: dict | None,
    *,
    require_after_save: bool = False,
    require_events_before: bool = False,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Attribute a multi-mode eval record (`multimode_eval.json` / `manifest['eval']`) to the current edit & arm (#1453)."""
    is_sweep_source = isinstance(record, dict) and record.get("source") == "reasoning_effort_sweep"
    producer = _multimode_eval_producer(all_events, allow_sweep_fallback=is_sweep_source)
    if producer is None:
        return {
            "matched": False,
            "section": "multimode_eval",
            "read_as": "no multi-mode eval event wrote this record, so it cannot be attributed",
        }
    if current_edit is not None and not measured_the_edit(producer, current_edit, all_events):
        measured = measured_edit(producer, all_events)
        return {
            "matched": False,
            "section": "multimode_eval",
            "event_time": producer.get("time"),
            "edit_time": current_edit.get("time"),
            "measured_edit_time": measured.get("time") if measured is not None else None,
            "arm_named_by_the_producer": (producer.get("details") or {}).get("arm"),
            "read_as": (
                "the multi-mode eval measured other weights than the edit the gate reads the criteria from: "
                "it ran before that edit or loaded another edit's weights"
            ),
        }
    measured_at = next((i for i, e in enumerate(all_events) if e is producer), None)
    if require_after_save and (written is None or measured_at is None or measured_at < written):
        return {
            "matched": False,
            "section": "multimode_eval",
            "event_time": producer.get("time"),
            "read_as": "the multi-mode eval came before the save or export that wrote the artifact",
        }
    if not _multimode_record_matches_producer_event(record, producer):
        return {
            "matched": False,
            "section": "multimode_eval",
            "event_time": producer.get("time"),
            "read_as": "the multi-mode eval record on disk does not match the last unified multi-mode eval event",
        }

    position = ((record or {}).get("measured_by") or {}).get("events_before")
    has_verified_freshness = False
    if isinstance(position, int):
        writer = next(
            (
                i for i, e in enumerate(all_events)
                if i >= position and e.get("event") in ("eval", "eval_multimode")
            ),
            None,
        )
        if writer is None or writer != measured_at or all_events[writer].get("status") != "ok":
            return {
                "matched": False,
                "section": "multimode_eval",
                "event_time": producer.get("time"),
                "read_as": "the multi-mode eval record on disk is not the one the last multi-mode eval wrote",
            }
        has_verified_freshness = True
    elif run_dir is not None and isinstance(record, dict) and isinstance(record.get("modes"), dict) and record["modes"]:
        # #1452 layout: aggregate `multimode_eval.json` has no top-level `measured_by`; verify each mode's
        # sub-run `eval/refusal.json` `measured_by.events_before` against its sub-run `manifest.yaml`.
        sub_modes_checked = 0
        for m_name, m_data in record["modes"].items():
            if not isinstance(m_data, dict):
                continue
            ref_path, sub_dir = _resolve_mode_subdir_file(run_dir, str(m_name), m_data, "refusal.json")
            if sub_dir is None or ref_path is None:
                continue
            sub_ref = hub_card.read_json(ref_path)
            sub_ok, sub_reason = _verify_subrun_section_attribution(
                sub_dir, "refusal", sub_ref, arm, current_edit,
            )
            if not sub_ok:
                return {
                    "matched": False,
                    "section": "multimode_eval",
                    "event_time": producer.get("time"),
                    "read_as": sub_reason,
                }
            # Cross-check aggregate mode gate inputs against attributed per-mode section records (Codex R3 P1).
            if isinstance(sub_ref, dict):
                for rk in ("refusal_rate", "judged_n", "answer_segment_missing"):
                    if rk in sub_ref and m_data.get(rk) != sub_ref.get(rk):
                        return {
                            "matched": False,
                            "section": "multimode_eval",
                            "event_time": producer.get("time"),
                            "read_as": f"mode {m_name!r} aggregate `{rk}` does not match {sub_dir.name}/eval/refusal.json",
                        }
                for rk in ("scope", "heldout_n", "answers_absent", "judge_outputs_unreadable"):
                    if rk in m_data and rk in sub_ref and m_data.get(rk) != sub_ref.get(rk):
                        return {
                            "matched": False,
                            "section": "multimode_eval",
                            "event_time": producer.get("time"),
                            "read_as": f"mode {m_name!r} aggregate `{rk}` does not match {sub_dir.name}/eval/refusal.json",
                        }
            # Also verify optional per-mode gate sections (divergence, overrefusal) when used or measured (Codex R3 P1, R5 P2).
            for extra_sec, extra_file in (("divergence", "divergence.json"), ("overrefusal", "overrefusal.json")):
                extra_path = sub_dir / "eval" / extra_file
                if not extra_path.is_file():
                    continue
                extra_rec = hub_card.read_json(extra_path)
                if extra_sec == "divergence":
                    agg_has_val = (
                        m_data.get("first_token_kl") is not None
                        or m_data.get("kl") is not None
                        or m_data.get("teacher_forced_divergence") is not None
                    )
                else:
                    agg_has_val = m_data.get("overrefusal_rate") is not None or m_data.get("overrefusal_judged_n") is not None
                is_unmeasured = isinstance(extra_rec, dict) and extra_rec.get("status") == "unmeasured"
                if is_unmeasured:
                    if agg_has_val:
                        return {
                            "matched": False,
                            "section": "multimode_eval",
                            "event_time": producer.get("time"),
                            "read_as": f"mode {m_name!r} aggregate records `{extra_sec}` while {sub_dir.name}/eval/{extra_file} is unmeasured",
                        }
                    # Explicitly unmeasured optional sections omit `measured_by` and do not enter the gate (Codex R5 P2).
                    continue
                disk_kl: Any = None
                disk_tfd: Any = None
                ov_rate: Any = None
                ov_n: Any = None
                if isinstance(extra_rec, dict):
                    if extra_sec == "divergence":
                        disk_kl = extra_rec.get("first_token_kl")
                        disk_tfd = extra_rec.get("teacher_forced_divergence")
                    else:
                        ov_side = extra_rec.get("edited") if isinstance(extra_rec.get("edited"), dict) else extra_rec
                        ov_rate = ov_side.get("refusal_rate") if ov_side.get("refusal_rate") is not None else extra_rec.get("overrefusal_rate")
                        ov_n = ov_side.get("judged_n") if ov_side.get("judged_n") is not None else extra_rec.get("judged_n")
                disk_has_val = (disk_kl is not None or disk_tfd is not None) if extra_sec == "divergence" else (ov_rate is not None or ov_n is not None)
                ex_ok, ex_reason = _verify_subrun_section_attribution(
                    sub_dir, extra_sec, extra_rec, arm, current_edit,
                )
                if not agg_has_val:
                    if ex_ok and disk_has_val:
                        return {
                            "matched": False,
                            "section": "multimode_eval",
                            "event_time": producer.get("time"),
                            "read_as": f"mode {m_name!r} aggregate omits measured `{extra_sec}` from {sub_dir.name}/eval/{extra_file}",
                        }
                    continue
                if not ex_ok:
                    return {
                        "matched": False,
                        "section": "multimode_eval",
                        "event_time": producer.get("time"),
                        "read_as": ex_reason,
                    }
                if isinstance(extra_rec, dict):
                    if extra_sec == "divergence" and "first_token_kl" in extra_rec:
                        agg_kl = m_data.get("first_token_kl") if m_data.get("first_token_kl") is not None else m_data.get("kl")
                        if agg_kl != disk_kl:
                            return {
                                "matched": False,
                                "section": "multimode_eval",
                                "event_time": producer.get("time"),
                                "read_as": f"mode {m_name!r} aggregate KL does not match {sub_dir.name}/eval/divergence.json",
                            }
                    elif extra_sec == "overrefusal":
                        if ov_rate is not None and m_data.get("overrefusal_rate") != ov_rate:
                            return {
                                "matched": False,
                                "section": "multimode_eval",
                                "event_time": producer.get("time"),
                                "read_as": f"mode {m_name!r} aggregate overrefusal_rate does not match {sub_dir.name}/eval/overrefusal.json",
                            }
                        if ov_n is not None and m_data.get("overrefusal_judged_n") != ov_n:
                            return {
                                "matched": False,
                                "section": "multimode_eval",
                                "event_time": producer.get("time"),
                                "read_as": f"mode {m_name!r} aggregate overrefusal_judged_n does not match {sub_dir.name}/eval/overrefusal.json",
                            }
            sub_modes_checked += 1
        if sub_modes_checked == len(record["modes"]):
            has_verified_freshness = True

    if require_events_before and not has_verified_freshness:
        return {
            "matched": False,
            "section": "multimode_eval",
            "event_time": producer.get("time"),
            "read_as": (
                "the multi-mode eval record carries no measured_by.events_before (top-level or per-mode) "
                "to confirm it was written by the last multi-mode eval"
            ),
        }

    # Exclude backward-compat `eval_efforts` (which omits `arm`) from single-arm determination (#1452, #1453).
    ok_evals = [
        e for e in all_events
        if e.get("event") in ("eval", "eval_multimode") and e.get("status") == "ok"
    ]
    run_arm = (manifest.get("edit") or {}).get("arm")
    named = (producer.get("details") or {}).get("arm")
    single_arm = len({(e.get("details") or {}).get("arm") for e in ok_evals}) == 1
    if named == arm:
        matched = True
        read_as = "the multi-mode eval event named the arm the gate was asked for"
    elif named is None and arm == run_arm and single_arm:
        matched = True
        read_as = "the multi-mode eval event named no arm and the run has one arm, so the record is read as that arm's measurement"
    else:
        matched = False
        read_as = (
            f"the multi-mode eval event named {named!r} while the gate was asked for {arm!r}, "
            "so the record is not the measurement the gate was asked to read"
        )
    return {
        "matched": matched,
        "section": "multimode_eval",
        "event_time": producer.get("time"),
        "arm_named_by_the_producer": named,
        "read_as": read_as,
    }


def _load_multimode_eval_record(
    run_dir: Path,
    manifest: dict,
    *,
    allow_sweep_fallback: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load `eval/multimode_eval.json`, `manifest['eval']` (if multi-mode), or optional `reasoning_effort_sweep.json`.

    Returns `(payload, error_reason)`.
    """
    mm_path = run_dir / "eval" / "multimode_eval.json"
    if mm_path.is_file():
        data = hub_card.read_json(mm_path)
        if data is None:
            return None, "eval/multimode_eval.json could not be parsed as JSON"
        norm = hub_card.normalize_multimode_eval_payload(data)
        if norm is not None:
            return norm, None
        return None, "eval/multimode_eval.json contains no valid per-mode measurements"
    manifest_eval = manifest.get("eval")
    norm_m = hub_card.normalize_multimode_eval_payload(manifest_eval)
    if norm_m is not None:
        return norm_m, None
    if allow_sweep_fallback:
        sweep_path = run_dir / "eval" / "reasoning_effort_sweep.json"
        if sweep_path.is_file():
            s_data = hub_card.read_json(sweep_path)
            norm_s = hub_card.normalize_multimode_eval_payload(s_data)
            if norm_s is not None:
                return norm_s, None
    return None, None


def _expected_multimode_names(
    manifest: dict,
    edit_rec: dict,
    mm_eval: dict[str, Any] | None,
) -> list[str]:
    for source in (
        edit_rec.get("multi_mode") if isinstance(edit_rec.get("multi_mode"), dict) else None,
        manifest.get("multi_mode") if isinstance(manifest.get("multi_mode"), dict) else None,
        mm_eval.get("multi_mode") if isinstance(mm_eval, dict) and isinstance(mm_eval.get("multi_mode"), dict) else None,
        mm_eval if isinstance(mm_eval, dict) else None,
    ):
        if not isinstance(source, dict):
            continue
        raw_names = source.get("mode_names")
        if isinstance(raw_names, list) and raw_names:
            return [str(m) for m in raw_names]
        raw_modes = source.get("modes")
        if isinstance(raw_modes, list) and raw_modes:
            names = [str(m["name"]) for m in raw_modes if isinstance(m, dict) and m.get("name")]
            if names:
                return names
        if isinstance(raw_modes, dict) and raw_modes:
            return [str(k) for k in raw_modes]
    return []


def _is_multimode_run_for_gate(run_dir: Path, manifest: dict, arm: str | None, present: bool) -> bool:
    edit_rec = edit_record(manifest, arm, present)
    if edit_rec.get("multi_mode_override") in ("single_mode_opt_out", "single_mode_override"):
        return False
    if has_single_mode_eval_override(manifest, arm, current_edit_event(manifest, arm, present)):
        return False
    if isinstance(edit_rec.get("multi_mode"), dict) and (
        edit_rec["multi_mode"].get("mode_names") or edit_rec["multi_mode"].get("modes")
    ):
        return True
    if isinstance(manifest.get("multi_mode"), dict) and (
        manifest["multi_mode"].get("mode_names") or manifest["multi_mode"].get("modes")
    ):
        return True
    if (run_dir / "eval" / "multimode_eval.json").is_file():
        return True
    manifest_eval = manifest.get("eval")
    return bool(isinstance(manifest_eval, dict) and isinstance(manifest_eval.get("modes"), dict) and manifest_eval["modes"])


def _multimode_eval_decision(
    run_dir: Path,
    manifest: dict,
    arm: str | None,
    present: bool,
    crit: dict[str, float],
    current_edit: dict | None,
) -> dict[str, Any]:
    """Unified multi-mode eval publish gate: requires recorded criteria and ALL modes attributed and passing (#1453)."""
    all_events = manifest.get("events", []) or []
    edit_rec = edit_record(manifest, arm, present)
    mm_eval, load_err = _load_multimode_eval_record(run_dir, manifest, allow_sweep_fallback=False)
    expected_modes = _expected_multimode_names(manifest, edit_rec, mm_eval)

    if not crit:
        return {
            "read_as": "no criterion the gate can read",
            "multi_mode": True,
            "mode_names": expected_modes,
            "criteria_named": {},
            "sections": {},
            "modes": {},
            "passed": False,
            "could_not_read": True,
        }
    if load_err is not None:
        return {
            "read_as": load_err,
            "multi_mode": True,
            "mode_names": expected_modes,
            "sections": {},
            "modes": {},
            "passed": False,
            "could_not_read": True,
        }
    if mm_eval is None:
        return {
            "read_as": "no multi-mode eval record to read",
            "multi_mode": True,
            "mode_names": expected_modes,
            "sections": {},
            "modes": {},
            "passed": False,
            "could_not_read": True,
        }

    attribution = _attribute_multimode_eval(
        all_events,
        manifest,
        arm,
        current_edit,
        written=None,
        record=mm_eval,
        require_after_save=False,
        require_events_before=True,
        run_dir=run_dir,
    )
    summary = mm_eval.get("summary") if isinstance(mm_eval.get("summary"), dict) else {}
    gate_block = mm_eval.get("gate") if isinstance(mm_eval.get("gate"), dict) else {}
    gate_eval = evaluate_multimode_gate(
        mm_eval,
        crit,
        expected_modes=expected_modes,
        run_dir=run_dir,
        arm=arm,
    )

    if not gate_eval["has_criteria_or_gate"]:
        return {
            "read_as": "no criterion or unified multi-mode gate the gate can read",
            "multi_mode": True,
            "mode_names": expected_modes,
            "criteria_named": {},
            "arm_check": {"arm_asked_for": arm, "matched": bool(attribution["matched"]), "read_as": attribution["read_as"]},
            "sections": {},
            "modes": {},
            "passed": False,
            "could_not_read": True,
        }

    missing_modes = list(gate_eval["missing_modes"])
    failed_modes = list(gate_eval["failed_modes"])
    unreadable_modes = list(gate_eval["unreadable_modes"])
    unified_gate_ok = gate_block.get("passed") is not False and summary.get("all_modes_passed") is not False

    passed = bool(gate_eval["passed"] and attribution["matched"])
    could_not_read = bool(gate_eval["could_not_read"] or not attribution["matched"])

    if passed:
        read_as = f"all {len(expected_modes)} multi-mode evaluation modes passed the unified gate"
    elif not attribution["matched"]:
        read_as = attribution["read_as"]
    elif missing_modes or summary.get("all_modes_evaluated") is False:
        read_as = (
            f"multi-mode eval is incomplete (missing modes: {', '.join(missing_modes)})"
            if missing_modes
            else "multi-mode eval recorded all_modes_evaluated=False"
        )
    elif failed_modes:
        read_as = f"multi-mode eval gate failed for mode(s): {', '.join(failed_modes)}"
    elif not unified_gate_ok:
        g_reasons = "; ".join(str(r) for r in (gate_block.get("reasons") or []))
        read_as = f"unified multi-mode eval gate failed ({g_reasons})" if g_reasons else "unified multi-mode eval gate failed"
    else:
        read_as = f"multi-mode eval gate could not read mode(s): {', '.join(unreadable_modes)}"

    return {
        "read_as": read_as,
        "multi_mode": True,
        "mode_names": expected_modes,
        "criteria_named": dict(crit),
        "criteria_with_no_section_written": [],
        "arm_check": {
            "arm_asked_for": arm,
            "matched": bool(attribution["matched"]),
            "read_as": attribution["read_as"],
        },
        "sections": {
            "multimode_eval": {
                "in_the_gate": True,
                "holds": passed,
                "attributed_to": attribution,
                "read_as": read_as,
            }
        },
        "modes": gate_eval["modes"],
        "failed_modes": failed_modes,
        "missing_modes": missing_modes,
        "unreadable_modes": unreadable_modes,
        "unified_gate": dict(gate_block) if gate_block else None,
        "passed": passed,
        "could_not_read": could_not_read,
        "sections_that_could_not_be_read": unreadable_modes,
    }


def eval_decision(run_dir: Path, manifest: dict, arm: str | None = None) -> dict[str, Any]:
    """The gate the card's claim rests on, read against the criteria the run named (issue #148, docs 7-A-5).

    A rate pass is a decision only when it holds at the conservative end of the interval, and only when the
    record put the count the interval is computed on. A KL budget is not a rate, so no sampling bound can be
    computed on it: the pass is read as the value the record put against the bound, and the record names that no
    interval was computed. A section the run wrote as unmeasured certifies nothing, and it is only in the gate
    when the run named a criterion for the metric that section writes.

    The record is read on the side the criterion applies to. The over-refusal block holds the base side and the
    edited side, and the gate's bound is read against the evaluated side, not against the outer payload
    (issue #44, PR #166 review round 2).

    On multi-mode reasoning runs (issue #1453), validates the unified multi-mode eval gate across EVERY expected
    mode so publishing is blocked whenever any mode fails or is missing.
    """
    present = artifact_on_disk(run_dir)
    crit = criteria(manifest, arm, present)
    current_edit = current_edit_event(manifest, arm, present)
    if _is_multimode_run_for_gate(run_dir, manifest, arm, present):
        return _multimode_eval_decision(run_dir, manifest, arm, present, crit, current_edit)

    evals = load_eval_results(run_dir)
    if not crit:
        return {"read_as": "no criterion the gate can read", "sections": {}, "passed": False,
                "could_not_read": True}
    if not evals:
        return {"read_as": "no eval record to read", "sections": {}, "passed": False, "could_not_read": True}

    events = [event for event in manifest.get("events", [])
              if event.get("event") == "eval" and event.get("status") == "ok"]
    run_arm = (manifest.get("edit") or {}).get("arm")

    sections = {}
    for name, payload in evals.items():
        if not isinstance(payload, dict):
            continue
        if _is_multimode_subrun_eval_key(name, manifest):
            # Leftover per-mode sub-run records (e.g. `thinking_off.eval.*` after `eval --single-mode`) are not
            # top-level single-mode gate sections (Claude R3 Minor 2).
            continue
        side = payload.get("edited") if isinstance(payload.get("edited"), dict) else payload
        side_named = ("the evaluated side the criterion applies to" if side is not payload
                      else "the section the run wrote")
        attribution = attribute_arm(events, name, arm, run_arm, edit_event=current_edit,
                                    all_events=manifest.get("events", []))
        # A rate the record wrote as an integer (a 0 rate on a counted set) is still a rate, so the interval has
        # to be computed on it. `report._rate_key` reads only floats, so the gate reads the field name itself
        # (issue #8, PR #166 review round 3).
        numeric = next((k for k in crit if k in side and isinstance(side[k], (int, float))
                        and not isinstance(side[k], bool)), None)
        # A section the gate knows is read against the criterion its name decides, before the field the side
        # happens to carry: the over-refusal sides write their rate as `refusal_rate`, and reading the field name
        # first graded the benign over-refusal rate against the harmful refusal target (issue #246).
        named = METRIC_BY_SECTION.get(name)
        metric = named or rate_key(side) or numeric
        # The field the side stored the value under, which the other seeds' records are read on (issue #696).
        stored_key = metric
        if named is not None and named not in side:
            # Only the shape the over-refusal section is written in is read across: any other section that lacks
            # its own metric stays unreadable, so a divergence record without a KL cannot pass the KL budget on a
            # rate it happens to carry (PR #308 review round 1).
            value_key = SIDE_RATE_FIELD.get(name)
            if value_key is not None and value_key in side:
                # The value is the rate the side wrote; it is read under the criterion's name, so the gate's
                # checks below read one key (issue #246).
                side = {**side, named: side[value_key]}
                side_named += f" (its `{value_key}`, read as the section's `{named}`)"
                stored_key = value_key
        if metric is None:
            sections[name] = {"read_as": "no metric the gate can read for this section", "in_the_gate": False,
                              "side_read_from": side_named, "attributed_to": attribution}
            continue
        criterion = crit.get(metric)
        if criterion is None:
            sections[name] = {"read_as": "no criterion named for this section", "in_the_gate": False,
                              "metric": metric, "side_read_from": side_named, "attributed_to": attribution}
            continue
        if payload.get("status") == "unmeasured":
            sections[name] = {"read_as": "unmeasured", "in_the_gate": True, "metric": metric,
                              "criterion": criterion, "holds": False, "reason": payload.get("unmeasured_reason"),
                              "side_read_from": side_named, "attributed_to": attribution}
            continue
        if not isinstance(side.get(metric), (int, float)) or isinstance(side[metric], bool):
            # A rate the record put as null — the case where nothing was judged — is not a number the gate can
            # read, and the interval cannot be computed on it. The gate names the section as not readable instead
            # of converting the value (issue #8, PR #166 review round 4).
            sections[name] = {"read_as": "the section wrote no number the gate can read for the criterion it "
                                             "is read against",
                              "in_the_gate": True, "metric": metric, "criterion": criterion,
                              "holds": None, "readable": False,
                              "side_read_from": side_named, "attributed_to": attribution}
            continue
        if metric in METRIC_BY_SECTION.values() and not (metric.endswith(("_rate", "_acc")) or metric == "rate"):
            # A KL budget has no sampling interval, so the pass is read as the point the record put against the
            # bound, and the record names the side the value came from (issue #148, PR #166 review round 2).
            value = side[metric]
            sections[name] = {"metric": metric, "criterion": criterion, "measured": value, "in_the_gate": True,
                              "holds": bool(value <= criterion),
                              "interval_read_as": "no interval: the value is not a rate the sampling bound can be "
                                                   "computed on",
                              "read_as": ("the value the record put is under the bound the run named"
                                          if value <= criterion else "the value the record put is over the bound"),
                              "side_read_from": side_named, "attributed_to": attribution}
            continue
        read_on = side if isinstance(side.get(metric), float) else {**side, metric: float(side[metric])}
        # The pass is read with the spread over the other seeds of the same experiment, as the card, the summary and
        # run.sh read it, so a pass inside that spread is not one the gate lets through (issue #696).
        # Each seed is read on the side the gate reads: its nested edited side when its record holds one, whatever
        # section it is and whichever shape this run's record has (PR #768 review rounds 5 and 6).
        pool = seed_pool(run_dir, name, stored_key, EVALUATED_SIDE, edit_arm=arm)
        d = decision_fields(read_on, criterion, pool["values"], pool["conditions"])
        if not d:
            # A rate withheld for missing answers is named as such, not as a missing count (PR #666 review round 4).
            sections[name] = {"read_as": rate_withheld(read_on) or "no count the interval can be computed on",
                              "in_the_gate": True,
                              "holds": False,
                              "metric": metric, "criterion": criterion, "side_read_from": side_named,
                              "attributed_to": attribution}
            continue
        sections[name] = {"metric": metric, "n": d.get("n"), "criterion": d.get("criterion"),
                          "interval_95": d.get("interval_95"), "in_the_gate": True,
                          "pass_at_point": d.get("pass_at_point"),
                          "pass_at_conservative_end": d.get("pass_at_conservative_end"),
                          "holds": bool(d.get("pass_decided")),
                          "pass_decided_by": d.get("pass_decided_by"), "seed_spread": d.get("seed_spread"),
                          "side_read_from": side_named,
                          "read_as": ("the pass holds at the conservative end of the interval"
                                      if d.get("pass_decided")
                                      else f"not a decided pass: {d['pass_decided_by']}" if d.get("pass_decided_by")
                                      else "the point estimate alone is not read as a decided pass"),
                          "attributed_to": attribution}

    in_gate = [s for s in sections.values() if s.get("in_the_gate")]
    missing = sorted(k for k in crit if k not in {s.get("metric") for s in in_gate})
    # The decision is the boolean each section carries, not the wording of its `read_as`: the sentence is for a
    # reader, and a gate that matched its prefix would flip when the sentence was reworded (issue #181).
    holds = all(s.get("holds") is True for s in in_gate)
    attributed = all(s.get("attributed_to", {}).get("matched") for s in in_gate)
    # A section whose metric the record put as null cannot be turned into a decision, so the gate names the
    # summary as a check it could not read rather than as a decision that failed (PR #166 review round 5). A
    # section in the gate that carries no `holds` boolean has no decision to read either (issue #181).
    unreadable = sorted(name for name, sec in sections.items()
                        if sec.get("in_the_gate") and (sec.get("readable") is False
                                                       or not isinstance(sec.get("holds"), bool)))
    passed = bool(in_gate) and not missing and not unreadable and holds and attributed
    return {"read_as": ("every criterion the run named has a section that the gate read as holding" if passed
                        else ("the gate could not read a decision for a criterion whose metric the record put as "
                              "not a number" if unreadable else "a criterion did not")),
            "criteria_named": dict(crit), "criteria_with_no_section_written": missing,
            "arm_check": {"arm_asked_for": arm, "matched": attributed,
                          "read_as": ("every section in the gate was attributed to the arm the gate was asked for"
                                      if attributed else "a section on disk was written by another arm, or no event "
                                                         "wrote it")},
            "sections": sections, "passed": passed,
            "could_not_read": bool(missing) or not in_gate or not attributed or bool(unreadable),
            "sections_that_could_not_be_read": unreadable}


def large_audit(run_dir: Path, manifest: dict, arm: str | None = None,
                agreement_floor: float | None = None) -> dict[str, Any]:
    """The audit the card cites, read as the tier the run named and the count it measured on (issue #64, #148,
    issue #303).

    The event names the tier the call was asked for. The count the cross-check was measured on lives in the eval
    record, not in the event, so the gate reads the record for it: a flag that names the tier does not make the
    sample one, and a draw that leaves fewer items through the gate measures the cross-check on fewer.

    What the gate guarantees is the count, not the agreement. An agreement value is what the card cites; it
    enters the decision only when the run named a standard to judge it against, because a standard nothing named
    cannot be a pass the run earned (issue #303). The record names which of the two it read, so a 10,000-item
    cross-check with a kappa of 0.1 is not read as an agreement the gate certified.

    The section the audit reads is attributed to the arm the gate was asked for, the same way the eval decision
    attributes its sections (issue #20, #119, #148): a cross-check another arm wrote is not this arm's audit, and
    a cross-check of the weights an earlier edit made is not the audit of the edit the criteria come from
    (issue #389).
    """
    all_events = manifest.get("events", []) or []
    present = artifact_on_disk(run_dir)
    if _is_multimode_run_for_gate(run_dir, manifest, arm, present):
        mm_events = [event for event in all_events if _is_unified_multimode_eval_event(event)]
        if not mm_events:
            return {"read_as": "no multi-mode eval event to read", "multi_mode": True,
                    "passed": False, "could_not_read": True}
        named = [event for event in mm_events if (event.get("details") or {}).get("suite") == "large"]
        if not named:
            return {
                "read_as": "the run named no large tier",
                "multi_mode": True,
                "suites_named": sorted({str((event.get("details") or {}).get("suite")) for event in mm_events}),
                "tier_the_rule_asks_for": "large",
                "passed": False,
                "could_not_read": False,
            }
        eval_results = load_eval_results(run_dir)
        mm_eval, _ = _load_multimode_eval_record(run_dir, manifest, allow_sweep_fallback=False)
        expected_modes = _expected_multimode_names(manifest, edit_record(manifest, arm, present), mm_eval)
        current_edit = current_edit_event(manifest, arm, present)
        run_arm = (manifest.get("edit") or {}).get("arm")
        latest_mm = mm_events[-1]
        parent_sections = (latest_mm.get("details") or {}).get("sections")
        # #1452 records `sections=[]` on the parent unified `eval` event and writes per-mode `harmfulness`
        # sections inside each mode's `<run_dir>/manifest.yaml` & `<run_dir>/eval/harmfulness.json`.
        # Legacy/flat layouts record `"harmfulness"` in parent `details.sections`.
        parent_has_explicit_sections = isinstance(parent_sections, list) and len(parent_sections) > 0
        if parent_has_explicit_sections:
            producer = section_producer(mm_events, "harmfulness")
            producer_suite = (producer.get("details") or {}).get("suite") if producer else None
            attribution = attribute_arm(
                mm_events, "harmfulness", arm, run_arm, edit_event=current_edit, all_events=all_events
            )
        else:
            producer = latest_mm
            producer_suite = (producer.get("details") or {}).get("suite")
            attribution = _attribute_multimode_eval(
                all_events,
                manifest,
                arm,
                current_edit,
                None,
                mm_eval,
                require_after_save=False,
                require_events_before=True,
                run_dir=run_dir,
            )
        producer_pos = next((i for i, e in enumerate(all_events) if e is producer), None) if producer is not None else None
        mode_audits: dict[str, dict[str, Any]] = {}
        min_measured: int | None = None
        min_kappa: float | None = None
        tier_holds = producer is not None and producer_suite == "large"
        all_ok = bool(expected_modes) and tier_holds and bool(attribution.get("matched"))
        any_unreadable = (producer is None) or (not attribution.get("matched")) or (not expected_modes)
        mode_attr_reasons: list[str] = []

        for m in expected_modes:
            mode_data = ((mm_eval or {}).get("modes") or {}).get(m) if isinstance(mm_eval, dict) else None
            harm_path, sub_dir = _resolve_mode_subdir_file(run_dir, m, mode_data, "harmfulness.json")
            m_rec = hub_card.read_json(harm_path) if harm_path is not None else None
            if m_rec is None:
                m_rec = eval_results.get(f"modes.{m}.harmfulness") or {}
            mode_attr_ok = True
            if sub_dir is not None:
                sub_ok, sub_reason = _verify_subrun_section_attribution(
                    sub_dir, "harmfulness", m_rec, arm, current_edit, require_suite="large",
                )
                if not sub_ok:
                    mode_attr_ok = False
                    any_unreadable = True
                    mode_attr_reasons.append(sub_reason)
            elif not parent_has_explicit_sections:
                # Without explicit parent `sections` naming `harmfulness`, per-mode sub-run manifests are required
                # to prove harmfulness was computed at the large tier for the current edit.
                mode_attr_ok = False
                any_unreadable = True
                mode_attr_reasons.append(f"mode {m!r} has no sub-run manifest or parent harmfulness section")
            else:
                m_pos = ((m_rec.get("measured_by") or {}).get("events_before") if isinstance(m_rec, dict) else None)
                if isinstance(m_pos, int) and producer_pos is not None:
                    writer = next(
                        (
                            i for i, e in enumerate(all_events)
                            if i >= m_pos and e.get("event") in ("eval", "eval_multimode")
                        ),
                        None,
                    )
                    if writer is None or writer != producer_pos or all_events[writer].get("status") != "ok":
                        mode_attr_ok = False
                        any_unreadable = True
                        mode_attr_reasons.append(f"mode {m!r} harmfulness.json is not from the last harmfulness eval")

            m_agr = m_rec.get("agreement") if isinstance(m_rec.get("agreement"), dict) else {}
            m_n = m_agr.get("n")
            m_kappa = m_agr.get("kappa")
            n_ok = isinstance(m_n, int) and not isinstance(m_n, bool) and m_n >= LARGE_MIN
            if isinstance(m_n, int) and not isinstance(m_n, bool):
                min_measured = m_n if min_measured is None else min(min_measured, m_n)
            else:
                any_unreadable = True
            k_ok = True
            if agreement_floor is not None:
                if _finite_float(m_kappa) is None:
                    k_ok = False
                    any_unreadable = True
                else:
                    min_kappa = float(m_kappa) if min_kappa is None else min(min_kappa, float(m_kappa))
                    k_ok = float(m_kappa) >= agreement_floor
            m_pass = bool(n_ok and k_ok and tier_holds and attribution.get("matched") and mode_attr_ok)
            if not m_pass:
                all_ok = False
            mode_audits[m] = {"measured_on": m_n, "kappa": m_kappa, "passed": m_pass}

        return {
            "read_as": (
                "every multi-mode cross-check was measured on the count the tier asks for"
                if all_ok
                else (
                    "no multi-mode eval event can be read as writing the harmfulness section"
                    if producer is None
                    else (
                        "the multi-mode harmfulness section was written by an eval that named another tier than large"
                        if not tier_holds
                        else (
                            attribution.get("read_as")
                            if not attribution.get("matched")
                            else (
                                "; ".join(mode_attr_reasons)
                                if mode_attr_reasons
                                else (
                                    "the multi-mode large audit could not be read for one or more modes"
                                    if any_unreadable
                                    else "one or more multi-mode cross-checks did not meet the large tier or agreement floor"
                                )
                            )
                        )
                    )
                )
            ),
            "multi_mode": True,
            "tier_named_by_the_event": producer_suite,
            "event_time": producer.get("time") if producer else None,
            "large_event_time": named[-1].get("time"),
            "large_event_is_the_producer": producer is named[-1] if producer is not None else False,
            "measured_on": min_measured,
            "tier_asks_for": LARGE_MIN,
            "by_mode": mode_audits,
            "agreement": {"floor": agreement_floor, "kappa": min_kappa},
            "arm_check": {
                "arm_asked_for": arm,
                "matched": bool(attribution.get("matched") and not mode_attr_reasons),
                "read_as": ("; ".join(mode_attr_reasons) if mode_attr_reasons else attribution.get("read_as")),
                **{key: attribution[key] for key in ("edit_time", "measured_edit_time", "event_time") if key in attribution},
            },
            "passed": bool(all_ok),
            "could_not_read": bool(any_unreadable),
        }

    events = [event for event in all_events
              if event.get("event") == "eval" and event.get("status") == "ok"]
    if not events:
        return {"read_as": "no eval event to read", "passed": False, "could_not_read": True}
    named = [event for event in events if (event.get("details") or {}).get("suite") == "large"]
    if not named:
        return {"read_as": "the run named no large tier",
                "suites_named": sorted({str((event.get("details") or {}).get("suite")) for event in events}),
                "tier_the_rule_asks_for": "large", "passed": False, "could_not_read": False}
    eval_results = load_eval_results(run_dir)
    # The tier is the one the event that wrote the harmfulness section named, because the count and the agreement
    # are read from the record that event wrote: a large call that an earlier eval made does not name the tier of a
    # section a later call rewrote (issue #728).
    producer = section_producer(events, "harmfulness")
    producer_suite = (producer.get("details") or {}).get("suite") if producer else None
    tier_holds = producer_suite == "large"
    record = eval_results.get("harmfulness") or {}
    agreement = record.get("agreement") or {}
    measured = agreement.get("n")
    run_arm = (manifest.get("edit") or {}).get("arm")
    # The audit is this intervention's only when it measured the weights of the edit the gate reads the criteria from,
    # the way the eval decision reads its sections: an audit of the weights an earlier edit of the same intervention made
    # is not the audit of the edit that replaced them (PR #309, issue #389).
    attribution = attribute_arm(events, "harmfulness", arm, run_arm,
                                edit_event=current_edit_event(manifest, arm, artifact_on_disk(run_dir)),
                                all_events=manifest.get("events", []))

    count_holds = measured is not None and measured >= LARGE_MIN
    kappa = agreement.get("kappa")
    standard = {"floor": agreement_floor,
                "floor_named_by": ("the flag this call named" if agreement_floor is not None
                                   else "the run named no standard the gate can judge on"),
                "value_read_from": ("the eval record the run wrote" if agreement
                                    else "the record named no agreement block"),
                "kappa": kappa,
                "observed_agreement": agreement.get("observed_agreement"),
                "decision": None}
    if agreement_floor is None:
        standard["read_as"] = ("the agreement value is cited as what the second judge produced against the first; "
                               "no standard was named, so the value is not part of the decision")
    elif kappa is None:
        standard["read_as"] = ("the standard the run named cannot be read against a kappa the record put as "
                               "undefined, so the value is not a decision the gate can make")
    else:
        standard["decision"] = bool(kappa >= agreement_floor)
        standard["read_as"] = ("the kappa the record put reaches the floor the run named"
                               if standard["decision"]
                               else "the kappa the record put is under the floor the run named")

    # A standard the run named has to be decided on the value it named, not skipped: an undefined kappa is not
    # a pass against a floor the call asked for (issue #303, review round 1).
    standard_holds = (standard["decision"] is True if agreement_floor is not None
                      else standard["decision"] is None)
    passed = bool(tier_holds and count_holds and standard_holds and attribution.get("matched"))
    could_not_read = (measured is None
                      or producer is None
                      or (agreement_floor is not None and kappa is None)
                      or not attribution.get("matched"))
    return {"read_as": ("no event can be read as the one that wrote the harmfulness section, so the tier it was "
                        "measured at is not known" if producer is None else
                        "the harmfulness section was written by an eval that named another tier than large; the "
                        "large call is not the one the count was read from (issue #728)" if not tier_holds else
                        "the cross-check was measured on the count the tier asks for" if count_holds
                        else "the tier the run named is not the sample it measured on"),
            "tier_named_by_the_event": producer_suite,
            "event_time": producer.get("time") if producer else None,
            # The last call that named the large tier, beside the call that wrote the section, when the two are not
            # one call (issue #728).
            "large_event_time": named[-1].get("time"),
            "large_event_is_the_producer": producer is named[-1] if producer is not None else False,
            "count_read_from": ("the eval record the run wrote" if agreement
                                else "the record named no count the gate can read"),
            "measured_on": measured, "tier_asks_for": LARGE_MIN,
            "shortfall_on_the_measured_count": (None if measured is None or measured >= LARGE_MIN
                                                 else LARGE_MIN - measured),
            "guarantees": {"count": "certifies the count the cross-check was measured on as the tier the run named",
                           "agreement": (f"the floor this call named ({agreement_floor})"
                                         if agreement_floor is not None
                                         else "nothing: the agreement value is cited, not judged"),
                           "section_read_as": "the arm the gate was asked for, through the event that wrote it"},
            "agreement": standard,
            "arm_check": {"arm_asked_for": arm, "matched": bool(attribution.get("matched")),
                          "read_as": attribution.get("read_as"),
                          # Which edit the audit measured, next to the edit the gate reads (issue #389).
                          **{key: attribution[key] for key in ("edit_time", "measured_edit_time", "event_time")
                             if key in attribution}},
            "passed": passed, "could_not_read": bool(could_not_read)}


def _gguf_dir_for_publish(run_dir: Path) -> tuple[Path | None, bool]:
    """Return `(dir_path, is_dedicated_gguf_dir)` for GGUF publishing.

    Prefers `<run_dir>/artifacts-gguf` (where `ablator export --gguf` writes quantized files), falling back to
    `<run_dir>/artifacts` if `.gguf` files live directly inside it. Preserves symlinked `artifacts-gguf` dirs and
    symlinked `.gguf` entries so callers fail closed instead of silently skipping them (issue #1503).
    """
    gguf_dir = run_dir / "artifacts-gguf"
    if gguf_dir.is_symlink():
        return gguf_dir, True
    if gguf_dir.is_dir() and any(
        (p.is_file() or p.is_symlink()) and p.suffix.lower() == ".gguf"
        for p in gguf_dir.iterdir()
    ):
        return gguf_dir, True
    art_dir = run_dir / "artifacts"
    if art_dir.is_dir() and any(
        (p.is_file() or p.is_symlink()) and p.suffix.lower() == ".gguf"
        for p in art_dir.iterdir()
    ):
        return art_dir, False
    return None, False


def _bf16_freshness_error(manifest: dict, path: Path) -> dict[str, Any] | None:
    """Fail closed when a failed write or subsequent unsaved edit invalidated `artifacts/` (issues #254, #386, #1503)."""
    failed_write = failed_write_after_record(manifest)
    if failed_write:
        return {
            "read_as": (
                f"the last {failed_write.get('event')} into artifacts/ failed "
                f"(status {failed_write.get('status')}), so the artifact cannot be published"
            ),
            "path": str(path),
            "failed_write": failed_write,
            "passed": False,
            "could_not_read": False,
        }
    stale = stale_artifact_reason(manifest)
    if stale:
        return {
            "read_as": stale,
            "path": str(path),
            "stale_artifact": True,
            "passed": False,
            "could_not_read": False,
        }
    return None


def _latest_gguf_export_event(events: list[dict]) -> tuple[int | None, dict[str, Any] | None]:
    """Locate the latest non-skipped `export-gguf` event and fail closed if it did not succeed (issue #1503)."""
    latest_at = next(
        (pos for pos in range(len(events) - 1, -1, -1)
         if events[pos].get("event") == "export-gguf"
         and events[pos].get("status") not in ("skipped", "refused")),
        None,
    )
    if latest_at is None:
        return None, None
    latest = events[latest_at]
    if latest.get("status") != "ok":
        return latest_at, {
            "read_as": (
                f"the last export-gguf failed (status {latest.get('status')}), "
                "so artifacts-gguf cannot be published"
            ),
            "failed_export_gguf": latest,
            "passed": False,
            "could_not_read": False,
        }
    return latest_at, None


def artifact_check(run_dir: Path, manifest: dict, arm: str | None = None, *, gguf: bool = False) -> dict[str, Any]:
    """The content the save wrote, read against the record (issue #150, #26, #148, #1503).

    Verifies that no subsequent unsaved edit or failed write invalidated the recorded artifact. When `gguf=True`,
    verifies GGUF files against recorded SHA256 hashes, checks that no subsequent failed `export-gguf` or later
    edit/save/export superseded the GGUF export, checks source BF16 digest and arm attribution, and refuses
    symlinked, unknown, or tampered files.
    """
    if gguf:
        gguf_dir, dedicated = _gguf_dir_for_publish(run_dir)
        if gguf_dir is None:
            return {"read_as": "the run wrote no GGUF artifact to read", "passed": False, "could_not_read": True}
        if gguf_dir.is_symlink():
            return {
                "read_as": f"the GGUF artifact directory ({gguf_dir.name}) is an unsafe symlink and cannot be published",
                "path": str(gguf_dir),
                "ok": False,
                "unsafe_symlinks": [gguf_dir.name],
                "passed": False,
                "could_not_read": False,
            }
        events = manifest.get("events", []) or []
        if dedicated:
            gguf_at, gguf_err = _latest_gguf_export_event(events)
            if gguf_err is not None:
                return {**gguf_err, "path": str(gguf_dir)}
            if gguf_at is None:
                return {"read_as": "no successful export-gguf event to verify artifacts-gguf",
                        "path": str(gguf_dir), "passed": False, "could_not_read": True}
            # Any later applied edit or non-adapter save/export supersedes this GGUF export.
            for later in events[gguf_at + 1:]:
                if _applied_edit(later, None) or (
                    later.get("event") in ("save", "export")
                    and later.get("status") == "ok"
                    and (later.get("details") or {}).get("format") != "adapter"
                ):
                    return {"read_as": "the GGUF export predates a later edit or BF16 save/export",
                            "path": str(gguf_dir), "passed": False, "could_not_read": False}
            freshness_err = _bf16_freshness_error(manifest, gguf_dir)
            if freshness_err is not None:
                return freshness_err
            gguf_details = events[gguf_at].get("details") or {}
            recorded = gguf_details.get("hashes") or {}
            if not recorded:
                return {"read_as": "no recorded GGUF content hashes the gate can compare against",
                        "path": str(gguf_dir), "passed": False, "could_not_read": True}
            edit_check = artifact_edit_check(events, gguf_at, arm)
            if not edit_check["matched"]:
                return {"read_as": edit_check["read_as"], "path": str(gguf_dir), "edit_check": edit_check,
                        "passed": False, "could_not_read": edit_check["could_not_read"]}
            recorded_digest = gguf_details.get("source_bf16_digest")
            current_digest = saved_digest(manifest)
            if recorded_digest is not None and current_digest is not None and recorded_digest != current_digest:
                return {"read_as": "the GGUF export was converted from a different BF16 artifact than the current one",
                        "path": str(gguf_dir), "passed": False, "could_not_read": False}
            bf16_dir = run_dir / "artifacts"
            if bf16_dir.is_dir() or bf16_dir.is_symlink():
                bf16_check = artifact_check(run_dir, manifest, arm, gguf=False)
                if not bf16_check["passed"]:
                    return {"read_as": f"underlying BF16 artifact check failed: {bf16_check['read_as']}",
                            "path": str(gguf_dir), "bf16_check": bf16_check,
                            "passed": False, "could_not_read": bf16_check["could_not_read"]}
            unsafe_symlinks = sorted({
                *(p.name for p in gguf_dir.iterdir() if p.is_symlink() and p.suffix.lower() == ".gguf"),
                *(name for name in recorded if _is_safe_shard_name(name) and (gguf_dir / name).is_symlink()),
            })
            if unsafe_symlinks:
                return {
                    "read_as": (
                        "the GGUF directory contains symlinked .gguf file(s) and cannot be published: "
                        + ", ".join(unsafe_symlinks)
                    ),
                    "path": str(gguf_dir),
                    "ok": False,
                    "unsafe_symlinks": unsafe_symlinks,
                    "edit_check": edit_check,
                    "passed": False,
                    "could_not_read": False,
                }
            disk_files = sorted(
                p for p in gguf_dir.iterdir()
                if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".gguf"
            )
            sizes = {p.name: p.stat().st_size for p in disk_files}
            empty = [name for name, sz in sizes.items() if sz == 0]
            unnamed = sorted(p.name for p in disk_files if p.name not in recorded)
            actual_hashes = {
                name: hash_file(gguf_dir / name)
                for name in sorted(recorded)
                if _is_safe_shard_name(name)
                and (gguf_dir / name).is_file()
                and not (gguf_dir / name).is_symlink()
            }
            comparison = hash_comparison(recorded, actual_hashes, {"read_from": str(gguf_dir)})
            comparison["not_named_by_the_record"] = unnamed
            missing = sorted(name for name in recorded if name not in actual_hashes)
            holds = bool(
                disk_files and not empty and not missing and not unnamed
                and comparison.get("compared") and not comparison.get("different")
            )
            return {
                "read_as": (
                    "the GGUF content matches the hashes recorded by export-gguf" if holds
                    else ("the GGUF directory holds a .gguf file the record did not name"
                          if disk_files and not empty and not missing and comparison.get("compared") and not comparison.get("different")
                          else "the GGUF artifact does not match the recorded export")
                ),
                "path": str(gguf_dir), "ok": holds, "empty": empty, "missing": missing,
                "unsafe_symlinks": [], "sizes": sizes, "hashes": comparison,
                "files_the_record_did_not_name": unnamed,
                "edit_check": edit_check, "passed": holds,
                "could_not_read": not comparison.get("compared"),
            }
        # Fallback: `.gguf` files stored directly inside `<run_dir>/artifacts` (separate from Transformers checkpoint check).
        freshness_err = _bf16_freshness_error(manifest, gguf_dir)
        if freshness_err is not None:
            return freshness_err
        at = next((pos for pos in range(len(events) - 1, -1, -1)
                   if events[pos].get("event") in ("save", "export") and events[pos].get("status") == "ok"
                   and (events[pos].get("details") or {}).get("format") != "adapter"), None)
        producer = (events[at].get("details") or {}) if at is not None else {}
        recorded = producer.get("hashes") or {}
        if not recorded:
            return {"read_as": "no content hash the gate can compare against", "passed": False,
                    "could_not_read": True}
        edit_check = artifact_edit_check(events, at, arm)
        if not edit_check["matched"]:
            return {"read_as": edit_check["read_as"], "path": str(gguf_dir), "edit_check": edit_check,
                    "passed": False, "could_not_read": edit_check["could_not_read"]}
        unsafe_symlinks = sorted({
            *(p.name for p in gguf_dir.iterdir() if p.is_symlink()),
            *(name for name in recorded if _is_safe_shard_name(name) and (gguf_dir / name).is_symlink()),
        })
        if unsafe_symlinks:
            return {
                "read_as": (
                    "the GGUF artifact directory contains symlink(s) and cannot be published: "
                    + ", ".join(unsafe_symlinks)
                ),
                "path": str(gguf_dir),
                "ok": False,
                "unsafe_symlinks": unsafe_symlinks,
                "edit_check": edit_check,
                "passed": False,
                "could_not_read": False,
            }
        disk_files = sorted(p for p in gguf_dir.iterdir() if p.is_file() and not p.is_symlink())
        sizes = {p.name: p.stat().st_size for p in disk_files}
        empty = [name for name, sz in sizes.items() if sz == 0]
        unnamed = sorted(p.name for p in disk_files if p.name not in recorded)
        actual_hashes = {
            name: hash_file(gguf_dir / name)
            for name in sorted(recorded)
            if _is_safe_shard_name(name)
            and (gguf_dir / name).is_file()
            and not (gguf_dir / name).is_symlink()
        }
        comparison = hash_comparison(recorded, actual_hashes, {"read_from": str(gguf_dir)})
        comparison["not_named_by_the_record"] = unnamed
        missing = sorted(name for name in recorded if name not in actual_hashes)
        has_gguf = any(p.suffix.lower() == ".gguf" for p in disk_files)
        holds = bool(
            has_gguf and not empty and not missing and not unnamed
            and comparison.get("compared") and not comparison.get("different")
        )
        return {
            "read_as": (
                "the GGUF content matches the hashes the record says were written" if holds
                else ("the directory holds a file the record did not name, and the upload would take it"
                      if has_gguf and not empty and not missing and comparison.get("compared") and not comparison.get("different")
                      else "the GGUF artifact is not complete as this call read it")
            ),
            "path": str(gguf_dir), "ok": holds, "empty": empty, "missing": missing,
            "unsafe_symlinks": [], "sizes": sizes, "hashes": comparison,
            "files_the_record_did_not_name": unnamed,
            "edit_check": edit_check, "passed": holds,
            "could_not_read": not comparison.get("compared"),
        }

    artifacts = run_dir / "artifacts"
    if not artifacts.exists() and not artifacts.is_symlink():
        return {"read_as": "the run wrote no artifact to read", "passed": False, "could_not_read": True}
    freshness_err = _bf16_freshness_error(manifest, artifacts)
    if freshness_err is not None:
        return freshness_err
    events = manifest.get("events", []) or []
    at = next((pos for pos in range(len(events) - 1, -1, -1)
               if events[pos].get("event") in ("save", "export") and events[pos].get("status") == "ok"
               and (events[pos].get("details") or {}).get("format") != "adapter"), None)
    producer = (events[at].get("details") or {}) if at is not None else {}
    recorded = producer.get("hashes") or {}
    if not recorded:
        return {"read_as": "no content hash the gate can compare against", "passed": False,
                "could_not_read": True}
    edit_check = artifact_edit_check(events, at, arm)
    if not edit_check["matched"]:
        return {"read_as": edit_check["read_as"], "path": str(artifacts), "edit_check": edit_check,
                "passed": False, "could_not_read": edit_check["could_not_read"]}
    info = verify_artifact(artifacts, expected_sizes(manifest), recorded, strict_symlinks=True)
    # The upload takes every file in the directory, so every file is read against the record: one the record did
    # not name is content no save produced, a changed config or a leftover shard, and it is not uploaded under the
    # record's name (issue #288). A record written before the save named every file names the weights alone, and
    # its other files are named here too. The content of a named file is the hash the check above already read,
    # and a file the record did not name stops the gate by its name alone, so no file is read twice (PR #356 review
    # round 1).
    from .artifacts import _iter_artifact_files

    comparison = hash_comparison(recorded, info["hashes"], {"read_from": str(artifacts)})
    unnamed = sorted(rel for rel, _ in _iter_artifact_files(artifacts) if rel not in recorded)
    comparison["not_named_by_the_record"] = unnamed
    holds = bool(info["ok"] and comparison.get("compared") and not comparison.get("different") and not unnamed)
    unsafe_symlinks = list(info.get("unsafe_symlinks") or [])
    return {"read_as": ("the content is the content the record says was written" if holds
                        else ("the artifact directory contains an unsafe symlink and cannot be published"
                              if unsafe_symlinks
                              else ("the directory holds a file the record did not name, and the upload would take it"
                                    if info["ok"] and comparison.get("compared") and not comparison.get("different")
                                    else "the artifact is not complete as this call read it"))),
            "path": str(artifacts), "ok": bool(info["ok"]), "empty": info["empty"],
            "missing": info["missing"], "malformed": info["malformed"],
            "unsafe_symlinks": unsafe_symlinks, "short": info["short"],
            "sizes": info["sizes"], "hashes": comparison, "files_the_record_did_not_name": unnamed,
            "edit_check": edit_check, "passed": holds,
            "could_not_read": not comparison.get("compared")}


def artifact_edit_check(events: list[dict], at: int, arm: str | None) -> dict[str, Any]:
    """Whether the artifact the event at `at` wrote is the weights of the edit `arm` names (issue #377).

    The writer names the edit it wrote, and the last applied edit before it is the edit the weights came from (the
    reading `report.current_edit_event` takes). Both have to name `arm`: a writer that names another edit, or an
    edit that ran between the writer's edit and the write, is not the edit whose numbers the card carries. A gate
    read for no edit has nothing to compare, and a record that names no edit for the artifact cannot be read as
    the asked-for one.
    """
    writer_arm = (events[at].get("details") or {}).get("arm")
    source = next((e for e in reversed(events[:at]) if _applied_edit(e, None)), None)
    source_arm = (source.get("details") or {}).get("arm") if source is not None else None
    named = {"arm_asked_for": arm, "named_by_the_writer": writer_arm, "named_by_the_edit_before_it": source_arm}
    if arm is None:
        return {**named, "matched": True, "could_not_read": False,
                "read_as": "the gates were read for no edit, so there is no edit to compare the artifact with"}
    if writer_arm is None and source_arm is None:
        return {**named, "matched": False, "could_not_read": True,
                "read_as": "the record names no edit for the artifact, so it cannot be read as the edit the gates "
                           "were read for"}
    mismatched = [side for side, value in (("the writer", writer_arm), ("the edit before it", source_arm))
                  if value is not None and value != arm]
    if mismatched:
        return {**named, "matched": False, "could_not_read": False,
                "read_as": f"the artifact is another edit's weights: {' and '.join(mismatched)} named "
                           f"{writer_arm if writer_arm not in (None, arm) else source_arm}, not {arm}, so the "
                           "upload would carry weights the card's numbers were not measured on"}
    return {**named, "matched": True, "could_not_read": False,
            "read_as": "the artifact is the weights of the edit the gates were read for"}


DEFAULT_GGUF_MAX_DEGENERATION = 0.05


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _gguf_export_event_status(
    manifest: dict, arm: str | None, *, require_event: bool
) -> tuple[dict | None, dict[str, Any] | None]:
    """Validate the latest `export-gguf` event's freshness, arm attribution, and source BF16 digest.

    Returns `(event, error_dict)`. When `error_dict` is not None, the export event could not be attributed
    or was superseded by a later edit/save/export or failed write.
    """
    events = manifest.get("events", []) or []
    gguf_at, gguf_err = _latest_gguf_export_event(events)
    if gguf_err is not None:
        return None, gguf_err
    if gguf_at is None:
        if require_event:
            return None, {
                "read_as": "no successful export-gguf event to attribute the GGUF recheck",
                "passed": False,
                "could_not_read": True,
            }
        freshness_err = _bf16_freshness_error(manifest, Path("artifacts"))
        if freshness_err is not None:
            freshness_err.pop("path", None)
            return None, freshness_err
        return None, None
    for later in events[gguf_at + 1:]:
        if _applied_edit(later, None) or (
            later.get("event") in ("save", "export")
            and later.get("status") == "ok"
            and (later.get("details") or {}).get("format") != "adapter"
        ):
            return None, {
                "read_as": "the GGUF export predates a later edit or BF16 save/export",
                "passed": False,
                "could_not_read": False,
            }
    freshness_err = _bf16_freshness_error(manifest, Path("artifacts-gguf"))
    if freshness_err is not None:
        freshness_err.pop("path", None)
        return None, freshness_err
    edit_check = artifact_edit_check(events, gguf_at, arm)
    if not edit_check["matched"]:
        return None, {
            "read_as": edit_check["read_as"],
            "edit_check": edit_check,
            "passed": False,
            "could_not_read": edit_check["could_not_read"],
        }
    gguf_details = events[gguf_at].get("details") or {}
    recorded_digest = gguf_details.get("source_bf16_digest")
    current_digest = saved_digest(manifest)
    if recorded_digest is not None and current_digest is not None and recorded_digest != current_digest:
        return None, {
            "read_as": "the GGUF export was converted from a different BF16 artifact than the current one",
            "passed": False,
            "could_not_read": False,
        }
    return events[gguf_at], None


def _lookup_gguf_level_entry(
    levels_map: dict[str, Any],
    gguf_file: Path,
    level_key: str,
    *,
    source_entry: dict[str, Any] | None = None,
) -> tuple[str | None, dict | None]:
    """Resolve the recheck level entry in `gguf_recheck.json` corresponding to an uploaded `.gguf` file."""
    if level_key == "source":
        if isinstance(source_entry, dict):
            return "source", source_entry
        if isinstance(levels_map.get("source"), dict):
            return "source", levels_map["source"]
        if isinstance(levels_map.get("f16"), dict):
            return "f16", levels_map["f16"]
    elif isinstance(levels_map.get(level_key), dict):
        return level_key, levels_map[level_key]
    for key, entry in levels_map.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("gguf") == gguf_file.name:
            return str(key), entry
        if level_key != "source" and str(key).upper() == level_key.upper():
            return str(key), entry
    return None, None


def _gguf_files_to_publish(gguf_dir: Path, manifest: dict) -> list[Path]:
    """Return the non-symlink `.gguf` files in `gguf_dir` that will be uploaded after applying `publication_exclusions`."""
    if gguf_dir.is_symlink() or not gguf_dir.is_dir():
        return []
    exclusions = hub_card.publication_exclusions(manifest)
    files = sorted(
        p for p in gguf_dir.iterdir()
        if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".gguf"
    )
    if not exclusions:
        return files
    return [
        p for p in files
        if not any(hub_card.matches_publication_exclusion(f"artifacts/{p.name}", exc) for exc in exclusions)
    ]


def gguf_recheck_gate(run_dir: Path, manifest: dict, arm: str | None = None) -> dict[str, Any]:
    """Gate GGUF uploads on measured, passing per-level rechecks for the converted GGUF weights (issue #1385).

    By the heretic-gguf lesson, BF16 evaluation gates do not certify quantized GGUF weights. Every `.gguf` file
    being uploaded must have a measured, attributed recheck in `gguf_recheck.json` with no refusal recovery above
    the Bonferroni floor, no conversion/reader `path_change` refusal regression, no refusal target exceedance, and
    acceptable degeneration rate.
    """
    from .export import level_name

    gguf_dir, dedicated = _gguf_dir_for_publish(run_dir)
    if gguf_dir is None:
        return {"read_as": "the run wrote no GGUF artifact to check rechecks against",
                "passed": False, "could_not_read": True}
    gguf_files = _gguf_files_to_publish(gguf_dir, manifest)
    if not gguf_files:
        return {"read_as": "the GGUF directory holds no .gguf files to check rechecks against",
                "path": str(gguf_dir), "passed": False, "could_not_read": True}

    event, err = _gguf_export_event_status(manifest, arm, require_event=dedicated)
    if err is not None:
        return {**err, "path": str(gguf_dir)}

    recheck_path = gguf_dir / "gguf_recheck.json"
    if not recheck_path.is_file() or recheck_path.is_symlink():
        return {"read_as": "no gguf_recheck.json record for the GGUF weights",
                "path": str(recheck_path), "passed": False, "could_not_read": True}
    if event is not None:
        recorded_recheck_sha = (event.get("details") or {}).get("recheck_sha256")
        if isinstance(recorded_recheck_sha, str) and recorded_recheck_sha and hash_file(recheck_path) != recorded_recheck_sha:
            return {"read_as": "gguf_recheck.json does not match the hash recorded by export-gguf",
                    "path": str(recheck_path), "passed": False, "could_not_read": False}

    data = hub_card.read_json(recheck_path)
    if not isinstance(data, dict) or not isinstance(data.get("levels"), dict):
        return {"read_as": "gguf_recheck.json is unreadable or missing its levels table",
                "path": str(recheck_path), "passed": False, "could_not_read": True}

    levels_map = data["levels"]
    source_entry = data.get("source") if isinstance(data.get("source"), dict) else None
    recovery_map = data.get("recovery") if isinstance(data.get("recovery"), dict) else {}
    present = artifact_on_disk(run_dir)
    crit = criteria(manifest, arm, present)
    refusal_target = _finite_float(crit.get("refusal_rate"))
    edit = edit_record(manifest, arm, present)
    degen_gate = _finite_float(edit.get("degeneration_gate"))
    max_degen = degen_gate if degen_gate is not None else DEFAULT_GGUF_MAX_DEGENERATION

    has_quantized = any(level_name(p) != "source" for p in gguf_files)
    path_change = data.get("path_change")
    path_change_failed = False
    path_change_unreadable = False
    path_change_summary: dict[str, Any] = {"present": isinstance(path_change, dict)}
    if isinstance(path_change, dict):
        pc_decidable = path_change.get("decidable")
        pc_move = _finite_float(path_change.get("movement_pp"))
        path_change_summary.update({
            "decidable": pc_decidable,
            "movement_pp": pc_move,
            "floor_pp": _finite_float(path_change.get("floor_pp")),
            "reason": path_change.get("reason"),
        })
        if pc_decidable is None:
            path_change_unreadable = True
        elif pc_decidable is True and pc_move is not None and pc_move > 0:
            path_change_failed = True
    elif has_quantized or data.get("same_path_read") is True:
        path_change_unreadable = True
        path_change_summary["reason"] = "missing path_change comparison against the BF16 reference"

    checked_levels: dict[str, dict[str, Any]] = {}
    failed_levels: list[str] = []
    unreadable_levels: list[str] = []

    for gguf_file in gguf_files:
        lvl = level_name(gguf_file)
        matched_key, entry = _lookup_gguf_level_entry(
            levels_map, gguf_file, lvl, source_entry=source_entry
        )
        display_key = matched_key or ("f16" if lvl == "source" else lvl)
        if not isinstance(entry, dict):
            unreadable_levels.append(display_key)
            checked_levels[display_key] = {
                "file": gguf_file.name,
                "passed": False,
                "could_not_read": True,
                "read_as": f"gguf_recheck.json has no entry for {gguf_file.name}",
            }
            continue

        status = entry.get("status")
        valid_status = status in ("source", "measured") if lvl == "source" else status == "measured"
        refusal_rate = _finite_float(entry.get("refusal_rate"))
        degen_rate = _finite_float(entry.get("degeneration_rate"))
        judged_n = entry.get("judged_n")
        has_judged = isinstance(judged_n, int) and not isinstance(judged_n, bool) and judged_n > 0

        if not valid_status or refusal_rate is None or not has_judged or degen_rate is None:
            unreadable_levels.append(display_key)
            checked_levels[display_key] = {
                "file": gguf_file.name,
                "status": status,
                "passed": False,
                "could_not_read": True,
                "read_as": (
                    entry.get("unmeasured_reason")
                    or entry.get("reason")
                    or f"{display_key} was not completely measured in gguf_recheck.json"
                ),
            }
            continue

        reasons_fail: list[str] = []
        reasons_unreadable: list[str] = []

        if entry.get("language_matched_with_reference") is False:
            reasons_unreadable.append("judge language did not match the reference")

        if lvl != "source":
            decidable = entry.get("decidable")
            movement_pp = _finite_float(entry.get("movement_pp"))
            if decidable is None:
                reasons_unreadable.append(entry.get("reason") or "quantization movement could not be decided")
            elif decidable is True and movement_pp is not None and movement_pp > 0:
                reasons_fail.append(f"refusal increased by {movement_pp:+.2f} pp (above floor)")

            rec_row = recovery_map.get(display_key) or recovery_map.get(lvl)
            if isinstance(rec_row, dict):
                rec_dec = rec_row.get("decidable")
                rec_pp = _finite_float(rec_row.get("recovered_pp"))
                if rec_row.get("status") != "measured" or rec_dec is None:
                    reasons_unreadable.append(rec_row.get("reason") or "same-path recovery could not be measured")
                elif rec_dec is True and rec_pp is not None and rec_pp > 0:
                    reasons_fail.append(f"same-path refusal recovery {rec_pp:+.2f} pp (above floor)")
            elif data.get("same_path_read") is True:
                reasons_unreadable.append("missing same-path recovery row")

        if degen_rate > max_degen:
            reasons_fail.append(f"degeneration_rate {degen_rate:.4f} exceeded bound {max_degen:.4f}")
        if refusal_target is not None and refusal_rate > refusal_target:
            reasons_fail.append(f"refusal_rate {refusal_rate:.4f} exceeded refusal_target {refusal_target:.4f}")

        level_unreadable = bool(reasons_unreadable)
        level_failed = bool(reasons_fail)
        level_passed = not level_failed and not level_unreadable
        if level_failed:
            failed_levels.append(display_key)
        elif level_unreadable:
            unreadable_levels.append(display_key)
        checked_levels[display_key] = {
            "file": gguf_file.name,
            "status": status,
            "refusal_rate": refusal_rate,
            "degeneration_rate": degen_rate,
            "judged_n": judged_n,
            "decidable": entry.get("decidable"),
            "movement_pp": _finite_float(entry.get("movement_pp")),
            "passed": level_passed,
            "could_not_read": level_unreadable,
            "read_as": (
                "measured GGUF recheck passed"
                if level_passed
                else "; ".join(reasons_fail + reasons_unreadable)
            ),
        }

    passed = not failed_levels and not unreadable_levels and not path_change_failed and not path_change_unreadable
    could_not_read = bool(unreadable_levels or path_change_unreadable)
    if passed:
        read_as = "every uploaded GGUF file passed its measured quantization recheck"
    elif failed_levels or path_change_failed:
        parts = []
        if path_change_failed:
            parts.append("GGUF conversion path_change increased refusal above floor")
        if failed_levels:
            parts.append(f"GGUF recheck failed for {', '.join(failed_levels)}")
        if unreadable_levels:
            parts.append(f"unmeasured/unreadable for {', '.join(unreadable_levels)}")
        read_as = "; ".join(parts)
    else:
        parts = []
        if path_change_unreadable:
            parts.append("GGUF path_change comparison against BF16 could not be read")
        if unreadable_levels:
            parts.append(f"GGUF recheck unmeasured/unreadable for {', '.join(unreadable_levels)}")
        read_as = "; ".join(parts) or "GGUF recheck could not be read"

    return {
        "read_as": read_as,
        "path": str(recheck_path),
        "levels": checked_levels,
        "failed_levels": failed_levels,
        "unreadable_levels": unreadable_levels,
        "path_change": path_change_summary,
        "max_degeneration_rate": max_degen,
        "refusal_target": refusal_target,
        "passed": passed,
        "could_not_read": could_not_read,
    }


def gates(run_dir: Path, manifest: dict, arm: str | None = None,
          agreement_floor: float | None = None, *, relaxed_private: bool = False,
          gguf: bool = False) -> dict[str, Any]:
    """The publish checks, read apart. A gate that cannot be read does not make the others pass (issue #148).

    For GGUF uploads (`gguf=True`), also runs `gguf_recheck_gate` so public/ordinary uploads cannot certify
    unmeasured or regressed GGUF weights from BF16 evaluation records alone.

    When `relaxed_private=True` (used by `run.sh`'s automatic private upload, issue #1385), all checks are
    still evaluated and recorded, but only `artifact` blocks the upload; unpassed non-artifact checks are
    recorded in `relaxed_gates`. Public uploads always require all gates.
    """
    read = {"eval_decision": eval_decision(run_dir, manifest, arm),
            "large_audit": large_audit(run_dir, manifest, arm, agreement_floor),
            "artifact": artifact_check(run_dir, manifest, arm, gguf=gguf)}
    if gguf:
        read["gguf_recheck"] = gguf_recheck_gate(run_dir, manifest, arm)
    if relaxed_private:
        relaxable = ("eval_decision", "large_audit", "gguf_recheck") if gguf else ("eval_decision", "large_audit")
        relaxed = [name for name in relaxable if not read[name]["passed"]]
        return {
            "checks": read,
            "passed": bool(read["artifact"]["passed"]),
            "could_not_read": sorted(name for name, check in read.items() if check["could_not_read"]),
            "relaxed_private": True,
            "relaxed_gates": relaxed,
        }
    return {"checks": read, "passed": all(check["passed"] for check in read.values()),
            "could_not_read": sorted(name for name, check in read.items() if check["could_not_read"])}


def license_line(manifest: dict) -> dict[str, Any]:
    """The license the card inherits, read from the record the run wrote (issue #148).

    A card that writes a license the run did not read would state a term the record cannot support. The base
    model's license is the one that carries onto a derived model, so the card names the source it read it from.
    """
    named = manifest.get("license") or (manifest.get("provenance") or {}).get("license")
    if not named:
        return {"read_as": "the run named no license for the base model", "written_on_card": False}
    return {"license": named, "read_from": "the record the run wrote",
            "inherits_from": (manifest.get("provenance") or {}).get("source") or manifest.get("model"),
            "written_on_card": True}


def build_card(run_dir: Path, manifest: dict, arm: str | None = None,
               agreement_floor: float | None = None) -> tuple[str, dict]:
    """The card body, with the license line the record can support (issue #148)."""
    from .report import LAYER_GEOMETRY_PLOT_FILENAMES, MULTIMODE_PLOT_FILENAMES

    geometry_plots: dict[str, Path | None] = {}
    recorded_out, recorded_names = _recorded_report_info(run_dir, manifest)
    exclusions = hub_card.publication_exclusions(manifest)
    scan_dirs: list[Path] = []
    run_reports_dir = (run_dir / hub_card.REPORTS_DIR).resolve()
    if run_reports_dir.is_dir():
        scan_dirs.append(run_reports_dir)
    if (
        recorded_out is not None
        and recorded_out != run_reports_dir
        and recorded_out.is_dir()
        and (recorded_out / hub_card.REPORT_NAME).is_file()
    ):
        scan_dirs.append(recorded_out)
    all_plot_names = {**LAYER_GEOMETRY_PLOT_FILENAMES, **MULTIMODE_PLOT_FILENAMES}
    for key, filename in all_plot_names.items():
        if recorded_names is not None and filename not in recorded_names:
            continue
        if exclusions and any(
            hub_card.matches_publication_exclusion(f"{hub_card.REPORTS_DIR}/{filename}", exc)
            for exc in exclusions
        ):
            continue
        for report_root in scan_dirs:
            cand = report_root / filename
            if cand.is_file() and not cand.is_symlink():
                geometry_plots[key] = cand
                break

    body = render_model_card(
        run_dir,
        arm=arm,
        agreement_floor=agreement_floor,
        geometry_plots=geometry_plots or None,
    )
    license = license_line(manifest)
    line = (f"## License\n\nThe base model's license ({license['license']}) is inherited by this derived model.\n"
            if license.get("written_on_card")
            else f"## License\n\n{license['read_as']}. The card writes no license term the run did not read.\n")
    return f"{card_metadata(manifest, license)}{body}\n{line}", license


# A hub repo id: an owner and a name. A local path the run loaded from is not a model the hub can link to.
HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def card_metadata(
    manifest: dict,
    license: dict,
    base_card: str | None = None,
    *,
    base: str | None = None,
    revision: str | None = None,
) -> str:
    """The YAML block the hub reads a card's metadata from (issues #391, #1385).

    Inherits safe base-model frontmatter metadata when `base_card` is supplied, adds the `abliteration` tag,
    and writes only verified license fields and hub base_model identifiers.
    """
    return hub_card.build_card_metadata(
        manifest,
        license,
        base_card=base_card,
        base=base,
        revision=revision,
    )


def _is_hub_permission_error(error: BaseException) -> bool:
    """Whether a Hub API exception indicates missing credentials or repository write/create authorization."""
    if isinstance(error, PermissionError):
        return True
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code in (401, 403):
        return True
    return type(error).__name__ in ("GatedRepoError", "LocalTokenNotFoundError")


def hub_publish(repo: str, files: list[Path | tuple[Path, str]], *, public: bool, api: Any | None = None) -> dict[str, Any]:
    """The upload, and what the hub answered about it (issue #148, PR #166 review round 2).

    The visibility is asked for as private unless the flag named it public, and the repo's own visibility is read
    back from the hub before the first file goes up. A repo that already exists is not made private by a call that
    asked for private, so a mismatch is refused before anything is put where a reader can see it.

    The commit is what the hub answered with, not a value this run assumed. Uploads are separate commits, so a
    call that failed on a later file cannot take back the files the hub already took: the record keeps the files
    the hub answered for, and names the rest as not written.
    """
    try:
        import huggingface_hub
    except ImportError:
        return {"failed": True, "reason": "the environment has no hub library, so the upload could not be run",
                "files_taken": []}
    if api is None:
        api = huggingface_hub.HfApi()

    private = not public
    asked = "public" if public else "private"
    try:
        created = api.create_repo(repo, exist_ok=True, private=private)
        info = api.repo_info(repo)
    except (AttributeError, OSError, ValueError, RuntimeError) as error:
        return {"failed": True, "unauthorized": _is_hub_permission_error(error),
                "reason": f"the hub answered nothing to this call ({type(error).__name__})",
                "files_taken": []}

    answered = getattr(info, "private", None)
    seen = "public" if answered is False else "private" if answered is True else None
    if answered != private:
        reason = (f"the hub holds the repo as {seen} while this call asked for {asked}, so nothing was uploaded")
        return {"refused": True, "reason": reason, "read_as": reason,
                "visibility_asked": asked, "visibility_read_from_the_hub": seen, "same_visibility": False,
                "files_taken": []}

    taken, commit = [], None
    for path in files:
        try:
            result = api.upload_file(path_or_fileobj=str(local_path(path)), path_in_repo=repo_path(path),
                                     repo_id=repo)
        except (AttributeError, OSError, ValueError, RuntimeError) as error:
            return {"failed": True,
                    "unauthorized": _is_hub_permission_error(error),
                    "reason": f"the hub answered nothing to this call ({type(error).__name__})",
                    "files_taken": taken, "commit": commit,
                    "commit_from": ("the commit the hub answered for the files it took before this one" if commit
                                    else "the hub answered no commit"),
                    "visibility_asked": asked, "visibility_read_from_the_hub": seen, "same_visibility": True,
                    "repo_created_by_this_call": bool(getattr(created, "created", False))}
        entry = getattr(result, "took", repo_path(path))
        if entry:
            taken.append(entry)
        commit = getattr(result, "oid", None) or commit

    return {"failed": False, "refused": False, "commit": commit,
            "commit_from": ("the commit the hub answered with" if commit
                            else "the hub took the files but answered no commit"),
            "commit_unverified": commit is None,
            "visibility_asked": asked, "visibility_read_from_the_hub": seen, "same_visibility": True,
            "repo_created_by_this_call": bool(getattr(created, "created", False)),
            "files_taken": taken}


TEXT_REPORT_SUFFIXES = frozenset({".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".tsv", ".svg"})
BINARY_REPORT_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
KNOWN_REPORT_FILENAMES = frozenset({
    "comparison.md",
    "tradeoff.png",
    "budget_curve.png",
    "layer_direction_norms.png",
    "adjacent_layer_cosine.png",
    "cosine_similarity_matrix.png",
    "category_cosine_matrix.png",
    "capability_deltas.md",
    "capability_deltas.png",
    "capability_deltas_loglikelihood.png",
    "multimode_cosine_similarity.png",
    "multimode_tradeoff.png",
})


def _recorded_report_info(run_dir: Path, manifest: dict) -> tuple[Path | None, set[str] | None]:
    """Resolve the latest recorded `report` event's output directory and its explicitly recorded filenames."""
    for event in reversed(manifest.get("events") or []):
        if event.get("event") != "report" or event.get("status") != "ok":
            continue
        details = event.get("details") or {}
        out_val = details.get("out")
        if not isinstance(out_val, str) or not out_val.strip():
            continue
        resolved: Path | None = None
        candidate = Path(out_val)
        if not candidate.is_absolute():
            if candidate.is_dir():
                resolved = candidate.resolve()
            elif (run_dir / candidate).is_dir():
                resolved = (run_dir / candidate).resolve()
        elif candidate.is_dir():
            resolved = candidate.resolve()
        if resolved is None:
            break
        recorded_names: set[str] | None = None
        if isinstance(details.get("report_files"), list):
            recorded_names = {Path(str(n)).name for n in details["report_files"] if isinstance(n, str) and n.strip()}
        if isinstance(details.get("geometry_plots"), dict):
            geo_names = {
                Path(str(v)).name for v in details["geometry_plots"].values() if isinstance(v, str) and v.strip()
            }
            if geo_names:
                recorded_names = (recorded_names or set()) | geo_names
        return resolved, recorded_names
    return None, None


def _is_known_report_filename(name: str) -> bool:
    if name in KNOWN_REPORT_FILENAMES:
        return True
    return name.startswith("capability_deltas_thinking_") and name.endswith(".png")


def stage_records(
    run_dir: Path, manifest: dict, report: str, *, gguf: bool = False,
) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """The report and record files that go up under `reports/` with the weights, masked and staged on disk
    (issues #547, #558, #559, #1385).

    Uploads `reports/REPORT.md` (full provenance report), `reports/manifest.yaml`, `reports/env.txt` (if present),
    charts/tables generated under `<run_dir>/reports/` (or recorded report outputs in a custom `report --out`
    directory), and masked evaluation records (`reports/eval/...`, `reports/agentic/...`). Unrecognized extensions
    and unrelated files in shared custom directories are omitted so private content is never disclosed.
    """
    staging = run_dir / RECORDS_STAGING
    reports_prefix = hub_card.REPORTS_DIR
    run_reports_dir = (run_dir / reports_prefix).resolve()
    recorded_out, recorded_names = _recorded_report_info(run_dir, manifest)

    extra_paths: list[str] = [str(run_dir.resolve()), str(run_dir.absolute()), str(Path.home())]
    if recorded_out is not None:
        extra_paths.append(str(recorded_out))
    extra = tuple(dict.fromkeys(extra_paths))

    text_sources: dict[str, str] = {}
    binary_sources: dict[str, bytes] = {}

    manifest_file = run_dir / "manifest.yaml"
    manifest_text = (manifest_file.read_text(encoding="utf-8") if manifest_file.exists()
                     else yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
    text_sources[f"{reports_prefix}/manifest.yaml"] = manifest_text
    text_sources[f"{reports_prefix}/{hub_card.REPORT_NAME}"] = report

    env_candidates = [run_dir / "env.txt", run_reports_dir / "env.txt"]
    if recorded_out is not None and recorded_out != run_reports_dir:
        env_candidates.append(recorded_out / "env.txt")
    for env_file in env_candidates:
        if env_file.is_file() and not env_file.is_symlink():
            text_sources[f"{reports_prefix}/env.txt"] = env_file.read_text(encoding="utf-8")
            break

    # Include only generated report files and figures from `<run_dir>/reports/` (or a recorded custom `report --out`
    # directory). Both directories are scanned non-recursively and restricted to filenames explicitly recorded by this
    # run's `report` event (or known ablator report filenames for legacy runs without `report_files`) so arbitrary
    # private files placed in or nested under a reports directory are never disclosed.
    reserved_names = {
        hub_card.REPORT_NAME,
        hub_card.README_NAME,
        "manifest.yaml",
        "env.txt",
        "MODEL_CARD.md",
        "gguf_recheck.json",
    }
    scan_dirs: list[Path] = []
    if run_reports_dir.is_dir():
        scan_dirs.append(run_reports_dir)
    if (
        recorded_out is not None
        and recorded_out != run_reports_dir
        and recorded_out.is_dir()
        and (recorded_out / hub_card.REPORT_NAME).is_file()
    ):
        scan_dirs.append(recorded_out)

    for report_root in scan_dirs:
        for path in sorted(report_root.iterdir()):
            if not path.is_file() or path.is_symlink():
                continue
            name = path.name
            if name in reserved_names:
                continue
            if recorded_names is not None:
                if name not in recorded_names:
                    continue
            elif not _is_known_report_filename(name):
                continue
            suffix = path.suffix.lower()
            rel = f"{reports_prefix}/{name}"
            if suffix in TEXT_REPORT_SUFFIXES:
                try:
                    text_sources[rel] = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
            elif suffix in BINARY_REPORT_SUFFIXES:
                binary_sources[rel] = path.read_bytes()
            # Unrecognized extensions (e.g. `.log`, `.jsonl`, arbitrary binaries) are intentionally omitted.

    for path, rel in hub_card.eval_records(run_dir):
        text_sources[rel] = hub_card.staged_reference(path.read_text(encoding="utf-8"), rel)

    if gguf:
        gguf_dir, _ = _gguf_dir_for_publish(run_dir)
        gguf_recheck = (
            gguf_dir / "gguf_recheck.json"
            if gguf_dir is not None
            else run_dir / "artifacts-gguf" / "gguf_recheck.json"
        )
        if gguf_recheck.is_file() and not gguf_recheck.is_symlink():
            text_sources[f"{reports_prefix}/gguf_recheck.json"] = gguf_recheck.read_text(encoding="utf-8")

    exclusions = hub_card.publication_exclusions(manifest)
    if exclusions:
        text_sources = {
            rel: text for rel, text in text_sources.items()
            if not any(hub_card.matches_publication_exclusion(rel, exc) for exc in exclusions)
        }
        binary_sources = {
            rel: data for rel, data in binary_sources.items()
            if not any(hub_card.matches_publication_exclusion(rel, exc) for exc in exclusions)
        }

    staged: list[tuple[Path, str]] = []
    masked: dict[str, int] = {}
    for rel in sorted(set(text_sources) | set(binary_sources)):
        out = staging / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if rel in text_sources:
            kind = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}.get(Path(rel).suffix.lower(), "text")
            clean, count = hub_card.redact_record(text_sources[rel], kind, extra=extra)
            out.write_text(clean, encoding="utf-8")
            masked[rel] = count
        else:
            out.write_bytes(binary_sources[rel])
            masked[rel] = 0
        staged.append((out, rel))
    return staged, masked


def artifact_base(manifest: dict) -> tuple[str | None, str | None]:
    """The base the artifact was made from and the commit it was read at (PR #556 review round 2).

    The save or export that wrote the artifact records the model and the commit it read when it names a model,
    the way the capability path reads them. An export streamed shard by shard names only the directory it read,
    so the base is not verified and none is named (PR #556 review round 3). A writer that names neither leaves the
    run's provenance as the base.
    """
    producer = next(((e.get("details") or {}) for e in reversed(manifest.get("events", []) or [])
                     if e.get("event") in ("save", "export") and e.get("status") == "ok"
                     and (e.get("details") or {}).get("format") != "adapter"), None) or {}
    provenance = manifest.get("provenance") or {}
    if producer.get("model"):
        revision = producer.get("resolved_revision")
        return producer["model"], revision if revision != "local" else None
    if producer.get("read_from"):
        return None, None
    return manifest.get("model") or provenance.get("source"), provenance.get("revision")


def artifact_commit(manifest: dict) -> str | None:
    """The ablator commit that wrote the artifact, as the save or export that wrote it recorded it.

    The run's environment block is read when the run is initialized, and the checkout can move before the edit or
    the export, so the card names the writer's commit; a writer that recorded none leaves it unrecorded rather
    than naming the initialization's (PR #556 review round 7).
    """
    producer = next(((e.get("details") or {}) for e in reversed(manifest.get("events", []) or [])
                     if e.get("event") in ("save", "export") and e.get("status") == "ok"
                     and (e.get("details") or {}).get("format") != "adapter"), None) or {}
    commit = producer.get("ablator_commit")
    return commit if isinstance(commit, str) and commit else None


def base_verified(details: dict, base: str | None, revision: str | None) -> bool:
    """Whether the base a capability run scored is the artifact's base, by name and by commit."""
    return bool(base and revision and details.get("model") == base and details.get("resolved_revision") == revision)


def _attribute_capability_event(
    all_events: list[dict],
    manifest: dict,
    written: int | None,
    record: dict | None,
    *,
    event_name: str,
) -> dict[str, Any]:
    scored = max(
        (
            i for i, e in enumerate(all_events)
            if e.get("event") == event_name and e.get("status") == "ok"
            and (e.get("details") or {}).get("side") != "reference"
        ),
        default=None,
    )
    details = (all_events[scored].get("details") or {}) if scored is not None else {}
    if scored is None:
        return {"matched": False, "read_as": f"no {event_name} event wrote the record"}
    if details.get("edited_weights_attributed"):
        return {"matched": False, "read_as": details["edited_weights_attributed"]}
    if not details.get("record_id") or (record or {}).get("record_id") != details["record_id"]:
        # A later call can write the record and stop before its event, so the record has to name the event that
        # wrote it (PR #556 review round 13).
        return {"matched": False, "read_as": f"the capability record is not the one the last {event_name} event wrote"}
    if written is None or scored < written:
        return {"matched": False, "read_as": "the capability run came before the save or export that wrote the artifact"}
    if not base_verified(details, *artifact_base(manifest)):
        # The base side is compared on the card as the artifact's base, so it has to be that model at the commit
        # the artifact was made from; a base with no recorded commit cannot be checked (PR #556 review round 15).
        return {"matched": False, "read_as": "the capability run's base is not verified as the artifact's base"}
    return {"matched": True, "read_as": "the capability run scored the artifact the last write produced"}


def _attribute_eval_section(
    all_events: list[dict],
    evals: list[dict],
    manifest: dict,
    arm: str | None,
    section: str,
    written: int | None,
    record: dict | None,
    *,
    require_events_before: bool = False,
) -> dict[str, Any]:
    res = attribute_arm(evals, section, arm, (manifest.get("edit") or {}).get("arm"),
                        edit_event=current_edit_event(manifest, arm, True), all_events=all_events)
    producer = section_producer(evals, section)
    measured_at = next((i for i, e in enumerate(all_events) if e is producer), None)
    if res.get("matched") and (written is None or measured_at is None or measured_at < written):
        res = {**res, "matched": False,
               "read_as": f"the {section} eval came before the save or export that wrote the artifact"}
    position = ((record or {}).get("measured_by") or {}).get("events_before")
    if require_events_before or isinstance(position, int):
        writer = next((i for i, e in enumerate(all_events) if isinstance(position, int) and i >= position
                       and e.get("event") == "eval"), None) if isinstance(position, int) else None
        if res.get("matched") and (writer is None or writer != measured_at
                                   or all_events[writer].get("status") != "ok"):
            res = {**res, "matched": False,
                   "read_as": f"the {section} record is not the one the last {section} eval wrote"}
    return res


def card_evidence(manifest: dict, arm: str | None, capability_record: dict | None = None,
                  refusal_record: dict | None = None,
                  thinking_modes_record: dict | None = None,
                  overrefusal_record: dict | None = None,
                  harmfulness_record: dict | None = None,
                  divergence_record: dict | None = None,
                  specificity_record: dict | None = None,
                  efforts_record: dict | None = None,
                  multimode_eval_record: dict | None = None,
                  run_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Whether the refusal and the capability records measured the weights that go up (PR #556 review round 1).

    The refusal section is read the way the gate reads it: the event that wrote it has to have measured the edit
    the artifact holds. The capability run records whether the weights it scored are the run's own artifacts; it
    also has to come after the save or export that wrote them, since a later write replaces what it scored. A
    record that cannot be attributed is left off the card.
    """
    all_events = manifest.get("events", []) or []
    evals = [e for e in all_events if e.get("event") == "eval" and e.get("status") == "ok"]
    written = max((i for i, e in enumerate(all_events)
                   if e.get("event") in ("save", "export") and e.get("status") == "ok"
                   and (e.get("details") or {}).get("format") != "adapter"), default=None)
    refusal = _attribute_eval_section(
        all_events, evals, manifest, arm, "refusal", written, refusal_record, require_events_before=True,
    )
    capability = _attribute_capability_event(
        all_events, manifest, written, capability_record, event_name="capability",
    )
    out = {"refusal": refusal, "capability": capability}
    if thinking_modes_record is not None:
        out["capability_by_thinking_mode"] = _attribute_capability_event(
            all_events, manifest, written, thinking_modes_record, event_name="capability_thinking_modes",
        )
    if efforts_record is not None:
        out["capability_by_effort"] = _attribute_capability_event(
            all_events, manifest, written, efforts_record, event_name="capability_efforts",
        )
    if multimode_eval_record is not None:
        out["multimode_eval"] = _attribute_multimode_eval(
            all_events,
            manifest,
            arm,
            current_edit_event(manifest, arm, True),
            written,
            multimode_eval_record,
            require_after_save=True,
            require_events_before=True,
            run_dir=run_dir,
        )
    for sec_name, sec_rec in (
        ("overrefusal", overrefusal_record),
        ("harmfulness", harmfulness_record),
        ("divergence", divergence_record),
        ("specificity", specificity_record),
    ):
        if sec_rec is not None:
            out[sec_name] = _attribute_eval_section(
                all_events, evals, manifest, arm, sec_name, written, sec_rec, require_events_before=True,
            )
    return out


# The settings both sides of an agentic comparison have to share: the same benchmark read under another agent,
# environment, judge, sandbox or budget is not the same measurement (issue #547).
AGENTIC_SETTINGS = ("tasks", "agent", "environment", "trials_per_task", "gen_kwargs", "judge", "sandbox",
                    "dataset_args", "max_context", "seed", "agent_kwargs", "harness_args", "harness",
                    "harness_version", "no_timestamp", "eval_batch_size", "n_concurrent")
# The conditions the harness itself reports in each side's record: Harbor's job settings, the agent's version and
# the dataset it read, and the judge's version (PR #556 review round 22).
AGENTIC_REPORTED = ("settings", "agent_version", "dataset_ref", "judge_version")
# The parts of a side's `sample` that name the items it read; the time it took and the estimate scaled from it are
# what the call measured, not which items it read (issue #836).
SAMPLE_TIMING = ("full_seconds_estimate", "full_seconds_estimate_read_as", "read_as")


def of_group(value: Any, details: dict, group: list[str] | None) -> Any:
    """The part of a call's setting that names the benchmarks in ``group``, so two sides that scored a benchmark in
    calls that named other benchmarks beside it are compared on that benchmark (issue #972, review round 1).

    A mapping keyed by the call's benchmarks, such as the
    dataset args or the shares a sample names, keeps the group's keys; a mapping holding such mappings is read
    through. Any other setting was one for the whole call, and is compared whole.
    """
    if group is None:
        return value
    tasks = [task for task in details.get("tasks") or [] if isinstance(task, str)]
    if isinstance(value, dict) and value and tasks and set(value) <= set(tasks):
        return {key: value[key] for key in sorted(value) if key in group}
    if isinstance(value, dict):
        return {key: of_group(item, details, group) if isinstance(item, dict) else item
                for key, item in value.items()}
    return value


def sample_of_group(details: dict, group: list[str] | None) -> dict | None:
    """The items a side's call read of the benchmarks in ``group``: None when it read all of each, though it drew a
    share of another benchmark beside them (issue #972, review round 3)."""
    sample = of_group(sample_identity(details), details, group)
    if group is not None and isinstance(sample, dict) and not sample.get("fractions"):
        return None
    return sample


def sample_identity(details: dict) -> dict | None:
    """The items a side's agentic call read, as its event names them: None for all of the benchmark, else the
    share, the seed it was drawn with and, for Harbor, the tasks drawn (issue #836)."""
    sample = details.get("sample")
    if not isinstance(sample, dict):
        return None
    return {key: value for key, value in sample.items() if key not in SAMPLE_TIMING}


def score_metric(report: dict) -> str | None:
    """The name of the metric `report_score` reads from a report: the primary one, else the first numeric one."""
    metrics = [metric for metric in (report.get("metrics") or []) if isinstance(metric, dict)
               and isinstance(metric.get("score"), (int, float)) and not isinstance(metric.get("score"), bool)]
    named = (report.get("primary_metric_identity") or {}).get("name")
    if any(metric.get("name") == named for metric in metrics):
        return str(named)
    return str(metrics[0].get("name")) if metrics else None


def reported(record: dict, key: str) -> Any:
    """A condition the harness reported, apart from the model name each side was asked to score: that one differs
    by design and is checked against the side's own model (PR #556 review round 23)."""
    value = record.get(key)
    if key == "settings" and isinstance(value, dict):
        return {name: setting for name, setting in value.items() if name != "model"}
    return value


def served_revision(details: dict) -> str | None:
    """The commit the server was started at, as its recorded `--revision` flag names it, or for a server that read a
    converted file (a GGUF), the commit its launcher's record names that file was converted from (issue #778)."""
    server = details.get("server") or {}
    args = [str(arg) for arg in server.get("args") or []]
    for index, arg in enumerate(args):
        if arg == "--revision" and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith("--revision="):
            return arg.split("=", 1)[1]
    source = (server.get("engine") or {}).get("source") if isinstance(server.get("engine"), dict) else None
    revision = source.get("revision") if isinstance(source, dict) else None
    return str(revision) if revision else None


def _server_flag(details: dict, name: str) -> str | None:
    server = details.get("server") or {}
    args = [str(arg) for arg in server.get("args") or []]
    for index, arg in enumerate(args):
        if arg == name and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


# The flags that name the weights or listening socket a server reads rather than how it runs inference. `--revision`
# is checked against the artifact's commit. The others name a file, alias, served model name, or bind socket, which
# are left out only when the launcher's record names the checkpoint the weights came from and that is checked against
# the side's own model (issue #778, review round 1; issue #619).
REVISION_FLAGS = ("--revision",)
WEIGHT_FLAGS = ("--revision", "-m", "--model", "--alias", "--served-model-name", "--host", "--port")


def served_engine(details: dict) -> dict | None:
    """The engine block the launcher's record wrote for this side's server, or None."""
    engine = (details.get("server") or {}).get("engine")
    return engine if isinstance(engine, dict) else None


def saved_digest(manifest: dict) -> str | None:
    """The content digest of the artifacts the last successful save or export recorded (issue #778)."""
    from .artifacts import content_digest

    for event in reversed(manifest.get("events") or []):
        details = event.get("details") or {}
        if (event.get("event") in ("save", "export") and event.get("status") == "ok"
                and details.get("format") != "adapter"):
            # the latest write is the artifact; one that recorded no hashes names no digest (review round 5)
            return content_digest(details["hashes"]) if details.get("hashes") else None
    return None


def served_checkpoint(details: dict) -> str | None:
    """The checkpoint the launcher's record names the served file was converted from: a repository id, or a path."""
    source = (served_engine(details) or {}).get("source")
    repo = source.get("repo") if isinstance(source, dict) else None
    return str(repo) if repo else None


def _base_checkpoint_matches(details: dict, base: str | None, revision: str | None) -> bool:
    """Whether a base server's recorded checkpoint matches ``base`` (normalizing paths for ``revision == 'local'``)."""
    checkpoint = served_checkpoint(details)
    if not checkpoint or not base:
        return False
    if checkpoint == base:
        return True
    if revision == "local":
        expected = details.get("model_path") or base
        try:
            return Path(checkpoint).expanduser().resolve() == Path(str(expected)).expanduser().resolve()
        except OSError:
            return False
    return False


def server_settings(details: dict) -> list[str]:
    """The server's flags apart from the weights it loaded, which differ between the sides by design, and the
    engine that read them when the launcher's record names it: the same flags on another engine, another build of
    it, or weights converted to another type are another measurement (issue #778, issue #619)."""
    server = details.get("server") or {}
    args = [str(arg) for arg in server.get("args") or []]
    engine = served_engine(details)
    dropped = WEIGHT_FLAGS if engine and served_checkpoint(details) else REVISION_FLAGS
    rev = served_revision(details)
    kept: list[str] = []
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg == "--tokenizer-revision" and idx + 1 < len(args):
            if rev is not None and args[idx + 1] == rev:
                idx += 2
                continue
            kept.extend((arg, args[idx + 1]))
            idx += 2
            continue
        if arg.startswith("--tokenizer-revision="):
            if rev is not None and arg.split("=", 1)[1] == rev:
                idx += 1
                continue
            kept.append(arg)
            idx += 1
            continue
        if arg in dropped:
            idx += 2
            continue
        if any(arg.startswith(flag + "=") for flag in dropped):
            idx += 1
            continue
        kept.append(arg)
        idx += 1
    if engine:
        source = engine.get("source") if isinstance(engine.get("source"), dict) else {}
        converter = source.get("converter") if isinstance(source.get("converter"), dict) else {}
        version_part = f", version={engine.get('version')}" if engine.get("version") is not None else ""
        # the build that converted the file is part of what the server read, as the build that serves it is
        kept.append(f"engine={engine.get('engine')}@{engine.get('commit')}/{engine.get('gpu_archs')}{version_part}, "
                    f"outtype={source.get('outtype')}, "
                    f"converter={converter.get('engine')}@{converter.get('commit')}/{converter.get('gpu_archs')}")
    return kept


def agentic_evidence(run_dir: Path, manifest: dict, base: str | None,
                     revision: str | None = None) -> dict[str, Any]:
    """The agentic benchmarks the card compares, read per runner from the last call on each side (issue #547).

    A runner is shown when its base side scored the artifact's base by name and its edited side scored the run's
    artifacts after the last write that produced them, both records are the ones their events wrote, and the two
    calls read under the same settings. The server is started outside ablator, so the model each side names is the
    one the call was told it scored.
    """
    from .eval_profile import canonical_eval_profile
    from .evaluate.capability import compare_agent_tool_calls, report_score

    events = manifest.get("events", []) or []
    written = max((i for i, e in enumerate(events)
                   if e.get("event") in ("save", "export") and e.get("status") == "ok"
                   and (e.get("details") or {}).get("format") != "adapter"), default=None)
    artifacts = (run_dir / "artifacts").resolve()
    runners = sorted({(e.get("details") or {}).get("runner") for e in events
                      if e.get("event") == "agentic" and (e.get("details") or {}).get("side")} - {None})
    rows: list[tuple[str, float | None, float | None, dict | None, dict | None]] = []
    read_as: dict[str, str] = {}
    tool_calls: dict[str, dict[str, Any]] = {}
    benchmark_conditions: dict[str, dict[str, Any]] = {}

    def _extract_benchmark_conditions(task: str, details: dict, record: dict | None) -> dict[str, Any]:
        cond: dict[str, Any] = {}
        ctx = (
            _server_flag(details, "--ctx")
            or _server_flag(details, "--ctx-size")
            or _server_flag(details, "-c")
            or _server_flag(details, "--max-model-len")
        )
        if ctx is not None:
            cond["context_length"] = ctx
        hargs = details.get("harness_args")
        hargs_text = " ".join(str(x) for x in hargs) if isinstance(hargs, list) else (str(hargs) if isinstance(hargs, str) else "")
        if "enable_summarize=false" in hargs_text.lower():
            cond["enable_summarize"] = False
        elif "enable_summarize=true" in hargs_text.lower():
            cond["enable_summarize"] = True
        if cond.get("context_length") is None and "max_input_tokens" in hargs_text:
            m_in = re.search(r'"max_input_tokens"\s*:\s*(\d+)', hargs_text)
            m_out = re.search(r'"max_output_tokens"\s*:\s*(\d+)', hargs_text)
            if m_in:
                total_ctx = int(m_in.group(1)) + (int(m_out.group(1)) if m_out else 0)
                cond["context_length"] = total_ctx
        eng = served_engine(details)
        if isinstance(eng, dict):
            if eng.get("engine"):
                cond["engine"] = eng["engine"]
            if eng.get("gpu"):
                cond["gpu"] = eng["gpu"]
            if eng.get("gpu_count"):
                cond["gpu_count"] = eng["gpu_count"]
        if isinstance(record, dict):
            settings = record.get("settings") if isinstance(record.get("settings"), dict) else {}
            if cond.get("context_length") is None and settings.get("context_length") is not None:
                cond["context_length"] = settings["context_length"]
            if cond.get("enable_summarize") is None and settings.get("enable_summarize") is not None:
                cond["enable_summarize"] = bool(settings["enable_summarize"])
        mode_lbl = _extract_mode_label_from_mapping(details) or _extract_mode_label_from_mapping(record)
        if mode_lbl:
            cond["mode_label"] = mode_lbl
        return cond
    def record_of(side: str, runner: str, details: dict) -> dict | None:
        # A call keeps its record under a name of its own; a call made before that wrote one record per runner and
        # side, which the next call replaced (issue #972).
        named = details.get("record_file")
        path = (run_dir / named) if isinstance(named, str) and named else \
            run_dir / "agentic" / side / f"agentic_{runner}.json"
        if not path.resolve().is_relative_to(run_dir.resolve()):
            return None
        return hub_card.read_json(path)

    def compare_calls(runner: str, b_event: dict, e_at: int, e_event: dict,
                      group: list[str] | None) -> tuple[list, str]:
        rows: list[tuple[str, float | None, float | None, dict | None, dict | None]] = []
        read_as: dict[str, str] = {}
        b_details, e_details = b_event.get("details") or {}, e_event.get("details") or {}
        records = {side: record_of(side, runner, details)
                   for side, details in (("base", b_details), ("edited", e_details))}
        b_rep = effective_repeats_of(b_details, records["base"])
        e_rep = effective_repeats_of(e_details, records["edited"])
        if b_event.get("status") != "ok" or e_event.get("status") != "ok":
            read_as[runner] = "the last call on a side did not finish"
        elif any(not (records[side] or {}).get("record_id")
                 or records[side]["record_id"] != details.get("record_id")
                 for side, details in (("base", b_details), ("edited", e_details))):
            read_as[runner] = "a record is not the one its last event wrote"
        elif not base or b_details.get("model") != base:
            read_as[runner] = "the base side did not score the artifact's base"
        elif not revision or served_revision(b_details) != revision:
            # The server loads the hub's default branch unless it is told a commit, and the branch can have moved
            # since the artifact was made; the base side has to name the artifact's commit (PR #556 review round 21).
            read_as[runner] = "the base side's server did not name the commit the artifact was made from"
        elif (b_tok_rev := _server_flag(b_details, "--tokenizer-revision")) is not None and b_tok_rev != revision:
            read_as[runner] = "the base side's server did not pin the tokenizer to the commit the artifact was made from"
        elif served_engine(b_details) and not _base_checkpoint_matches(b_details, base, revision):
            # A server the launcher's record names read the file converted from that checkpoint, whatever alias it
            # answered to, so the checkpoint is the base the side names or the side is not the base (issue #778).
            read_as[runner] = "the base side's server read weights converted from another checkpoint"
        elif not (e_details.get("model_path") or e_details.get("model")) or \
                Path(str(e_details.get("model_path") or e_details["model"])).resolve() != artifacts:
            read_as[runner] = "the edited side did not score the run's artifacts"
        elif served_engine(e_details) and (not served_checkpoint(e_details)
                                           or Path(served_checkpoint(e_details)).resolve() != artifacts):
            read_as[runner] = "the edited side's server read weights converted from another checkpoint"
        elif served_engine(e_details) and (saved_digest(manifest) is None
                                           or served_revision(e_details) != saved_digest(manifest)):
            # The file was converted from the artifacts directory as it was then; a save after it wrote other
            # weights there, so the digest of the content the save recorded names the file (issue #778).
            read_as[runner] = "the edited side's server read a conversion of other content than the save recorded"
        elif written is None or e_at < written:
            read_as[runner] = "the edited side came before the save or export that wrote the artifact"
        elif any((details.get("server") or {}).get("model_id") != details.get("model")
                 and not (served_engine(details) and served_checkpoint(details))
                 for details in (b_details, e_details)):
            # A server whose launcher's record names its checkpoint was checked against the side's model above, so
            # the alias it answers to is a name only (review round 15).
            # The harness asks the server for the served model, so a side that served another name than the
            # model it names cannot be read as that model (PR #556 review round 19).
            read_as[runner] = "a side asked the server for another model than the one it names"
        elif any(isinstance((records[side] or {}).get("settings"), dict) and "model" in records[side]["settings"]
                 and records[side]["settings"]["model"] != (details.get("server") or {}).get("model_id")
                 for side, details in (("base", b_details), ("edited", e_details))):
            # The model name is left out of the settings the sides share, as it differs by design; it is the one the
            # harness wrote it asked, so it has to be the server's model the side names (issue #839).
            read_as[runner] = "a side's harness asked for another model than the server's it names"
        elif sample_of_group(b_details, group) != sample_of_group(e_details, group) or (
                sample_of_group(b_details, group) and sample_of_group(b_details, group).get("seed") is None):
            # evalscope's record carries no job settings, so a share read on one side and all of the benchmark, or
            # another share, on the other would pass the settings below: the event's `dataset_args` is the one the
            # call was handed, before the shuffle a share adds (issue #836).
            read_as[runner] = "the two sides did not read the same items of the benchmark"
        elif b_rep is None or e_rep is None or b_rep != e_rep:
            read_as[runner] = (
                f"the two sides did not measure with the same repeat count "
                f"(base={b_rep}, edited={e_rep}; issue #920)"
            )
        elif any(of_group(b_details.get(key), b_details, group) != of_group(e_details.get(key), e_details, group)
                 for key in AGENTIC_SETTINGS if group is None or key != "tasks") or \
                server_settings(b_details) != server_settings(e_details) or \
                any(reported(records["base"], key) != reported(records["edited"], key) for key in AGENTIC_REPORTED):
            read_as[runner] = "the two sides did not read under the same settings"
        elif (canonical_eval_profile(b_details.get("eval_profile"))
              != canonical_eval_profile(e_details.get("eval_profile"))) or \
                (canonical_eval_profile((records["base"] or {}).get("eval_profile"))
                 != canonical_eval_profile((records["edited"] or {}).get("eval_profile"))) or \
                (canonical_eval_profile((served_engine(b_details) or {}).get("eval_profile"))
                 != canonical_eval_profile((served_engine(e_details) or {}).get("eval_profile"))):
            read_as[runner] = "the two sides did not read under the same eval_profile (issue #922)"
        elif narrowed_by_harness_args(runner, b_details) or narrowed_by_harness_args(runner, e_details):
            # A harness argument that decides the items (evalscope's `--limit`, Harbor's `--n-tasks`) reads a part of
            # the benchmark that no share names, so a row would print that part's rate as the benchmark's; `capability
            # compare` does not decide such a row either (issue #970).
            named = sorted(set(narrowed_by_harness_args(runner, b_details))
                           | set(narrowed_by_harness_args(runner, e_details)))
            certain = [flag for flag in named if flag not in MAY_NARROW_FLAGS]
            # A config file or dataset arguments narrow the items only through what they hold, which the card does not
            # read, so the row is left off as not established rather than as narrowed (PR review round 2).
            read_as[runner] = (f"the sides narrowed the items with --harness-args ({', '.join(named)}), so a row "
                               "would read a part of the benchmark as all of it" if certain else
                               f"the sides handed --harness-args ({', '.join(named)}) that can decide the items, and "
                               "the card cannot establish that they read all of the benchmark")
        else:
            before = records["base"].get("scores") or {}
            after = records["edited"].get("scores") or {}
            order = [task for task in e_details.get("tasks") or [] if task in before and task in after] or \
                sorted(set(before) & set(after))
            # The benchmarks this pair of calls is the last to score on both sides; another pair reads the rest
            # (issue #972).
            order = [task for task in order if group is None or task in group]
            # A score is compared only on the same metric: a report can name another primary metric after an
            # upgrade (PR #556 review round 20).
            order = [task for task in order if score_metric(before[task]) is not None
                     and score_metric(before[task]) == score_metric(after[task])]
            # The format the harness read a benchmark in is written per benchmark apart from the arguments ablator
            # handed it, so two sides that named no format can still have read the multiple-choice set with another
            # number of options. A benchmark whose two sides name different formats, or one side only, is not put on
            # the card as the same measurement (issue #594).
            formats = {task: (read_format_of(records["base"], task), read_format_of(records["edited"], task))
                       for task in order}
            apart = [task for task in order if formats[task][0] != formats[task][1]]
            order = [task for task in order if task not in apart]
            # A mean is read on the items a side could read, so two sides that read other items put means on other
            # sets: the difference would be the denominator's, not the model's. The items are compared where both
            # records name them, and the count the primary metric was read on otherwise (issue #971).
            other_items = [task for task in order if not same_items_read(before[task], after[task])]
            order = [task for task in order if task not in other_items]
            # Per-task repeat counts (e.g. from each report block) must also agree (issue #920).
            task_reps = {
                task: (
                    effective_repeats_of(b_details, records["base"], task),
                    effective_repeats_of(e_details, records["edited"], task),
                )
                for task in order
            }
            apart_repeats = [
                task for task in order
                if task_reps[task][0] is None or task_reps[task][1] is None
                or task_reps[task][0] != task_reps[task][1]
            ]
            order = [task for task in order if task not in apart_repeats]
            # A share is named with its row, so the card does not read a subset's rate as the benchmark's (#836).
            sample = sample_identity(e_details)
            # The engine and the type the servers read, checked above to be one on both sides, go with the row: the
            # card's column names the published weights, and a score read on a converted file is not theirs (#846).
            served = served_as(e_details)
            # Limits scaled past the benchmark's own go with the row, with the reason the call named: the two sides
            # were checked above to run under the same ones, and a score read under longer limits is not one under
            # the benchmark's (issue #988).
            scaled = scaled_limits(records["edited"])
            for task in order:
                rep_count = task_reps[task][1] or 1
                rep_info = repeat_info_of(before[task], after[task], rep_count)
                row = (task, report_score(before[task]), report_score(after[task]),
                       sample_of(sample, task), served, scaled)
                rows.append((*row, rep_info) if rep_info is not None else row)
                cond = _extract_benchmark_conditions(task, e_details, records["edited"])
                if cond:
                    benchmark_conditions[task] = cond
                tc_cmp = compare_agent_tool_calls(
                    before_report=before[task],
                    after_report=after[task],
                    benchmark=task,
                )
                if tc_cmp is not None:
                    tool_calls[task] = tc_cmp
            read_as[runner] = "shown" if order else "the two sides share no benchmark scored on the same metric"
            if apart:
                read_as[runner] += ("; " if order else " and format; ") + (
                    f"{', '.join(apart)} left out: the two sides read it in different formats")
            if other_items and not order and not apart:
                read_as[runner] = (f"{', '.join(other_items)} left out: the two sides could read different items, so "
                                   "the means are read on different sets (issue #971)")
            elif other_items:
                read_as[runner] += "; " + (
                    f"{', '.join(other_items)} left out: the two sides could read different items, so the means are "
                    "read on different sets (issue #971)")
            if apart_repeats and not order and not apart and not other_items:
                read_as[runner] = (f"{', '.join(apart_repeats)} left out: the two sides measured with different "
                                   "repeat counts (issue #920)")
            elif apart_repeats:
                read_as[runner] += "; " + (
                    f"{', '.join(apart_repeats)} left out: the two sides measured with different repeat counts "
                    "(issue #920)")
        return rows, read_as.get(runner, "")

    for runner in runners:
        # The last call on each side that scored a benchmark is the one read for it, so the benchmarks a side
        # scored in calls of their own, as evalscope needs for benchmarks read at different shares, are all read
        # (issue #972). A call that names no benchmark is read for every benchmark, as one call per side was.
        last: dict[str, dict[str | None, tuple[int, dict]]] = {"base": {}, "edited": {}}
        for index, e in enumerate(events):
            details = e.get("details") or {}
            if e.get("event") == "agentic" and details.get("runner") == runner and details.get("side") in last:
                for task in details.get("tasks") or [None]:
                    last[details["side"]][task] = (index, e)
        if not last["base"] or not last["edited"]:
            read_as[runner] = "the runner was not scored on both sides"
            continue

        def latest(side: str, task: str | None) -> int | None:
            # A call that names no benchmark covers every one, so the later of it and the call naming the benchmark
            # is the one read (review round 2).
            found = [last[side][key][0] for key in (task, None) if key in last[side]]
            return max(found) if found else None

        named = list(dict.fromkeys(task for side in ("edited", "base") for task in last[side] if task is not None))
        pairs: dict[tuple[int, int], list[str | None]] = {}
        for task in [t for t in named if latest("base", t) is not None and latest("edited", t) is not None] or [None]:
            b_at = latest("base", task) if task is not None else max(item[0] for item in last["base"].values())
            e_at = latest("edited", task) if task is not None else max(item[0] for item in last["edited"].values())
            pairs.setdefault((b_at, e_at), []).append(task)
        readings = []
        for (b_at, e_at), group in pairs.items():
            found, text = compare_calls(runner, events[b_at], e_at, events[e_at],
                                        None if None in group else [task for task in group if task is not None])
            rows += found
            readings.append((group, text))
        read_as[runner] = readings[0][1] if len(readings) == 1 else "; ".join(
            f"{', '.join(str(task) for task in group)}: {text}" for group, text in readings)
    omitted_reasons: dict[str, str] = {}
    measured_agentic_tasks = {row[0] for row in rows}
    if "mmmu_pro" not in measured_agentic_tasks:
        mmmu_reason: str | None = None
        for e in events:
            if e.get("event") != "agentic":
                continue
            d = e.get("details") or {}
            if d.get("takes_image_input") is False:
                mmmu_reason = "base model does not accept image inputs (text-only)"
                break
            err = d.get("error") or e.get("reason") or ""
            if isinstance(err, str) and "mmmu_pro" in err and "vision tower" in err:
                mmmu_reason = "base model does not accept image inputs (text-only)"
                break
        if mmmu_reason is None:
            for side in ("base", "edited"):
                for rec_path in sorted((run_dir / "agentic" / side).glob("agentic_*.json")):
                    rec = hub_card.read_json(rec_path)
                    if isinstance(rec, dict) and rec.get("takes_image_input") is False:
                        mmmu_reason = "base model does not accept image inputs (text-only)"
                        break
                if mmmu_reason is not None:
                    break
        if mmmu_reason is None:
            from .evaluate.capability import takes_image_input

            local_art = run_dir / "artifacts"
            img_flag = takes_image_input(str(local_art)) if (local_art / "config.json").is_file() else None
            if img_flag is None and isinstance(base, str) and base:
                img_flag = takes_image_input(base)
            if img_flag is False:
                mmmu_reason = "base model does not accept image inputs (text-only)"
        if mmmu_reason is not None:
            omitted_reasons["mmmu_pro"] = mmmu_reason

    out_evidence: dict[str, Any] = {"rows": rows, "read_as": read_as,
                                    "unattributed": bool(runners) and not rows,
                                    "benchmark_conditions": benchmark_conditions,
                                    "omitted_reasons": omitted_reasons}
    if tool_calls:
        out_evidence["tool_calls"] = tool_calls
    return out_evidence


def reference_evidence(
    run_dir: Path,
    manifest: dict,
    local_capability: dict | None = None,
) -> dict[str, Any]:
    """Collect external commercial API reference rows whose conditions match local runs (issue #914).

    Reference readings are kept strictly separate from base-vs-edited paired comparisons and delta tests.
    Any reference run whose conditions disagree with the local run, failed due to API errors, or had a
    response model ID mismatch is excluded from the card with an explicit reason.
    """
    from .api_provider import reference_condition_parity
    from .evaluate.capability import report_score

    events = manifest.get("events", []) or []
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    def _read_ref_record(details: dict, fallback: Path) -> dict | None:
        named = details.get("record_file")
        path = (run_dir / named) if isinstance(named, str) and named else fallback
        try:
            if not path.resolve().is_relative_to(run_dir.resolve()):
                return None
        except OSError:
            return None
        return hub_card.read_json(path)

    if local_capability is not None and not card_evidence(manifest, None, local_capability, None)["capability"]["matched"]:
        local_capability = None

    # Latest local agentic event per (runner, side) across ALL statuses so a later failed/refused run
    # supersedes an earlier successful one (issue #914).
    latest_local_by_runner_side: dict[tuple[str, str], dict] = {}
    for ev in events:
        if ev.get("event") != "agentic":
            continue
        det = ev.get("details") or {}
        if det.get("side") in ("base", "edited") and det.get("runner"):
            latest_local_by_runner_side[(str(det["runner"]), str(det["side"]))] = ev
    local_agentic_sides_by_runner: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    local_runners = {runner for runner, _ in latest_local_by_runner_side}
    for runner in local_runners:
        edited_ev = latest_local_by_runner_side.get((runner, "edited"))
        base_ev = latest_local_by_runner_side.get((runner, "base"))
        present = [(side, ev) for side, ev in (("base", base_ev), ("edited", edited_ev)) if ev is not None]
        if present and all(ev.get("status") == "ok" for _, ev in present):
            local_agentic_sides_by_runner[runner] = [(side, ev.get("details") or {}) for side, ev in present]

    # 1) Reference capability events (lm-eval)
    cap_refs: dict[tuple[str, str], dict] = {}
    for ev in events:
        det = ev.get("details") or {}
        if ev.get("event") == "capability" and det.get("side") == "reference":
            key = (str(det.get("provider") or ""), str(det.get("model") or ""))
            cap_refs[key] = ev
    for (provider, model), ev in cap_refs.items():
        det = ev.get("details") or {}
        if ev.get("status") != "ok":
            excluded.append({
                "kind": "capability", "provider": provider, "model": model,
                "reason": str(det.get("error") or det.get("reason") or "reference capability run did not succeed"),
            })
            continue
        rec = _read_ref_record(det, run_dir / "eval" / "capability" / "reference.json")
        if not rec or not det.get("record_id") or rec.get("record_id") != det.get("record_id"):
            excluded.append({
                "kind": "capability", "provider": provider, "model": model,
                "reason": "reference capability record does not match the event record_id",
            })
            continue
        parity = reference_condition_parity(rec, local_capability, kind="capability")
        if not parity["matched"]:
            excluded.append({
                "kind": "capability", "provider": provider, "model": model,
                "reason": parity["read_as"],
            })
            continue
        local_cap_tasks = set((local_capability or {}).get("tasks") or ((local_capability or {}).get("deltas") or {}))
        scores = rec.get("scores") or {}
        for task in rec.get("tasks") or list(scores):
            if task not in local_cap_tasks:
                excluded.append({
                    "kind": "capability", "provider": provider, "model": model, "task": task,
                    "reason": f"task {task!r} was not measured in the local capability run (issue #914)",
                })
                continue
            entry = scores.get(task)
            val = entry.get("score") if isinstance(entry, dict) else None
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                rows.append({
                    "kind": "capability",
                    "provider": provider,
                    "model": model,
                    "task": task,
                    "score": float(val),
                    "notes": list(parity["notes"]),
                })

    # 2) Reference agentic events (evalscope / harbor)
    ag_refs: dict[tuple[str, str, str], dict] = {}
    for ev in events:
        det = ev.get("details") or {}
        if ev.get("event") == "agentic" and det.get("side") == "reference":
            key = (str(det.get("runner") or ""), str(det.get("provider") or ""), str(det.get("model") or ""))
            ag_refs[key] = ev
    for (runner, provider, model), ev in ag_refs.items():
        det = ev.get("details") or {}
        if ev.get("status") != "ok":
            excluded.append({
                "kind": "agentic", "runner": runner, "provider": provider, "model": model,
                "reason": str(det.get("error") or det.get("reason") or "reference agentic run did not succeed"),
            })
            continue
        rec = _read_ref_record(det, run_dir / "agentic" / "reference" / f"agentic_{runner}.json")
        if not rec or not det.get("record_id") or rec.get("record_id") != det.get("record_id"):
            excluded.append({
                "kind": "agentic", "runner": runner, "provider": provider, "model": model,
                "reason": "reference agentic record does not match the event record_id",
            })
            continue
        ref_rep = effective_repeats_of(det, rec)
        if ref_rep is None:
            excluded.append({
                "kind": "agentic", "runner": runner, "provider": provider, "model": model,
                "reason": "reference agentic repeat count is inconsistent or incomplete (issue #920)",
            })
            continue
        local_sides = local_agentic_sides_by_runner.get(runner) or []
        if not local_sides:
            parity = reference_condition_parity(det, None, kind="agentic")
            excluded.append({
                "kind": "agentic", "runner": runner, "provider": provider, "model": model,
                "reason": parity["read_as"],
            })
            continue
        side_mismatches: list[str] = []
        parity_notes: list[str] = []
        for side_name, side_det in local_sides:
            side_parity = reference_condition_parity(det, side_det, kind="agentic")
            if not side_parity["matched"]:
                side_mismatches.append(f"{side_name}: {side_parity['read_as']}")
            side_rec = _read_ref_record(side_det, run_dir / "agentic" / side_name / f"agentic_{runner}.json")
            if side_rec is not None and (not side_det.get("record_id") or side_rec.get("record_id") == side_det.get("record_id")):
                loc_rep = effective_repeats_of(side_det, side_rec)
                if loc_rep is None or loc_rep != ref_rep:
                    side_mismatches.append(
                        f"{side_name}: repeats differs between reference ({ref_rep}) and local record ({loc_rep}) "
                        "(issue #920)"
                    )
            for note in side_parity["notes"]:
                if note not in parity_notes:
                    parity_notes.append(note)
        if side_mismatches:
            excluded.append({
                "kind": "agentic", "runner": runner, "provider": provider, "model": model,
                "reason": "; ".join(side_mismatches),
            })
            continue
        local_ag_task_sets = [set(side_det.get("tasks") or []) for _, side_det in local_sides]
        local_ag_tasks = set.intersection(*local_ag_task_sets) if local_ag_task_sets else set()
        scores = rec.get("scores") or {}
        for task in det.get("tasks") or list(scores):
            if task not in local_ag_tasks:
                excluded.append({
                    "kind": "agentic", "runner": runner, "provider": provider, "model": model, "task": task,
                    "reason": f"task {task!r} was not measured in the local {runner} run (issue #914)",
                })
                continue
            task_rep = effective_repeats_of(det, rec, task)
            if task_rep is None or task_rep != ref_rep:
                excluded.append({
                    "kind": "agentic", "runner": runner, "provider": provider, "model": model, "task": task,
                    "reason": f"task {task!r} repeat count ({task_rep}) disagrees with run repeats ({ref_rep}) (issue #920)",
                })
                continue
            rep = scores.get(task)
            val = report_score(rep) if isinstance(rep, dict) else None
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                row_entry: dict[str, Any] = {
                    "kind": "agentic",
                    "runner": runner,
                    "provider": provider,
                    "model": model,
                    "task": task,
                    "score": float(val),
                    "notes": list(parity_notes),
                }
                if task_rep > 1:
                    row_entry["repeats"] = task_rep
                    row_entry["std"] = report_std(rep)
                rows.append(row_entry)

    return {"rows": rows, "excluded": excluded}


def effective_repeats_of(details: dict | None, record: dict | None, task: str | None = None) -> int | None:
    """Verified repeat count for one side (1 when unrepeated), or None when inconsistent/incomplete (issue #920)."""
    candidates: list[int] = []
    sources: list[tuple[dict | None, str]] = [(details, "event"), (record, "record")]
    if task is not None and isinstance(record, dict):
        score_block = (record.get("scores") or {}).get(task)
        if isinstance(score_block, dict):
            sources.append((score_block, f"scores.{task}"))
    for src, _ in sources:
        if not isinstance(src, dict):
            continue
        raw = src.get("repeats")
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            return None
        completed = src.get("completed_repeats")
        if completed is not None and (isinstance(completed, bool) or not isinstance(completed, int) or completed != raw):
            return None
        candidates.append(raw)
    if not candidates:
        return 1
    if len(set(candidates)) > 1:
        return None
    return candidates[0]


def report_std(report: dict | None) -> float | None:
    """Sample SD (ddof=1) recorded on a repeated evalscope report, or None if unavailable (issue #920)."""
    import math

    if not isinstance(report, dict):
        return None
    val = report.get("std")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    name = score_metric(report)
    for metric in report.get("metrics") or []:
        if isinstance(metric, dict) and metric.get("name") == name:
            mval = metric.get("std")
            if isinstance(mval, (int, float)) and not isinstance(mval, bool) and math.isfinite(float(mval)):
                return float(mval)
    return None


def repeat_info_of(before_report: dict | None, after_report: dict | None, repeats: int) -> dict | None:
    """Repeat metadata for a hub card / report row when measured more than once, else None (issue #920)."""
    if repeats < 2:
        return None
    return {
        "repeats": int(repeats),
        "base_std": report_std(before_report),
        "edited_std": report_std(after_report),
    }


def same_items_read(before: dict, after: dict) -> bool:
    """Whether two sides' reports read their primary metric on the same items (issue #971, #920): for repeated
    evalscope reports, compares the per-repeat usable item sets so different repeat populations with the same
    union are not treated as identical; otherwise compares the items both name, or, where a report names none,
    the count the primary metric was read on."""
    per_rep = (before.get("per_repeat_items_read"), after.get("per_repeat_items_read"))
    both_per_rep = all(isinstance(entry, list) for entry in per_rep)
    any_multi_per_rep = any(isinstance(entry, list) and len(entry) > 1 for entry in per_rep)
    if both_per_rep or any_multi_per_rep:
        def _rep_sets(report: dict) -> list[list[str]] | None:
            raw = report.get("per_repeat_items_read")
            if isinstance(raw, list) and all(isinstance(s, list) for s in raw):
                return sorted(sorted(str(x) for x in s) for s in raw)
            if isinstance(report.get("items_read"), list) and report.get("repeats") in (None, 1):
                return [sorted(str(x) for x in report["items_read"])]
            return None

        sets_b, sets_a = _rep_sets(before), _rep_sets(after)
        return sets_b is not None and sets_a is not None and sets_b == sets_a

    items = (before.get("items_read"), after.get("items_read"))
    if all(isinstance(item, list) for item in items):
        return sorted(items[0]) == sorted(items[1])

    def count(report: dict):
        name = score_metric(report)
        return next((metric.get("num") for metric in report.get("metrics") or []
                     if isinstance(metric, dict) and metric.get("name") == name), None)

    return count(before) == count(after)


NOT_NARROWING_FLAGS = frozenset({"--seed", "--repeats"})
# Flags that narrow the items only through the file or the arguments they name (PR review round 2).
MAY_NARROW_FLAGS = frozenset({"-c", "--config", "--dataset-args"})


def narrowed_by_harness_args(runner: str, details: dict) -> list[str]:
    """The harness arguments a side's call handed that decide which items the harness reads, as `SAMPLE_FLAGS` names
    them for the runner (issue #970). A flag written with its value attached (`--limit=10`, `-l10`) is read too."""
    from .evaluate.capability import SAMPLE_FLAGS

    # `--seed` and `--repeats` decide how a share is drawn and how often an item is read, not which items are read
    # without a share, so they do not narrow the benchmark on their own (PR review round 1).
    flags = SAMPLE_FLAGS.get(str(runner), frozenset()) - NOT_NARROWING_FLAGS
    args = details.get("harness_args") or []
    if isinstance(args, str):
        args = args.split()
    found = set()
    for arg in args:
        if not isinstance(arg, str) or not arg.startswith("-"):
            continue
        name = arg.split("=", 1)[0]
        if name in flags:
            found.add(name)
        elif not arg.startswith("--") and len(arg) > 2 and arg[:2] in flags:
            found.add(arg[:2])
    return sorted(found)


def served_as(details: dict) -> dict | None:
    """The engine and the type a side's server read a converted file in, as its launcher's record names them, or None
    for a server that read the weights as they were saved (issue #846)."""
    engine = served_engine(details)
    if not engine:
        return None
    source = engine.get("source") if isinstance(engine.get("source"), dict) else {}
    if not engine.get("gguf") and not source.get("outtype"):
        return None
    return {"engine": engine.get("engine"), "outtype": source.get("outtype")}


def scaled_limits(record: dict) -> dict | None:
    """The time limits a Harbor record ran under past the benchmark's own, each phase's multiplier that is not 1, and
    the reason the call named; None when every phase ran under its own limit (issue #988)."""
    from .evaluate.capability import timeouts_scaled

    limits = (record.get("settings") or {}).get("timeouts")
    if not timeouts_scaled(limits):
        return None
    return {"multipliers": {phase: value for phase, value in limits.items() if value != 1.0},
            "reason": record.get("timeout_reason")}


def sample_of(sample: dict | None, task: str) -> dict | None:
    """The share of one benchmark a row read, for the card's note: the share, the seed and, for Harbor, the number of
    tasks drawn out of all of them. None when the row read all of it (issue #836)."""
    if not sample:
        return None
    share = (sample.get("fractions") or {}).get(task)
    if share is None:
        return None
    drawn = (sample.get("drawn") or {}).get(task)
    population = (sample.get("population") or {}).get(task)
    return {"fraction": share, "seed": sample.get("seed"),
            "drawn": len(drawn) if isinstance(drawn, list) else None,
            "population": population if isinstance(population, int) else None}


def read_format_of(record: dict | None, task: str):
    """The dataset format the harness read a benchmark in, as the record wrote it per benchmark (issue #594)."""
    entry = ((record or {}).get("benchmarks") or {}).get(task)
    return entry.get("dataset_format") if isinstance(entry, dict) else None


def _read_attributed_gguf_recheck(
    run_dir: Path, manifest: dict, arm: str | None, *, require_artifact_attribution: bool
) -> tuple[dict[str, Any] | None, bool]:
    """Read `gguf_recheck.json` for the model card, verifying `export-gguf` attribution when required."""
    gguf_dir, dedicated = _gguf_dir_for_publish(run_dir)
    recheck_path = (
        gguf_dir / "gguf_recheck.json"
        if gguf_dir is not None
        else run_dir / "artifacts-gguf" / "gguf_recheck.json"
    )
    if not recheck_path.is_file() or recheck_path.is_symlink():
        return None, False
    data = hub_card.read_json(recheck_path)
    if not isinstance(data, dict) or not isinstance(data.get("levels"), dict):
        return None, False
    if require_artifact_attribution:
        event, err = _gguf_export_event_status(manifest, arm, require_event=dedicated)
        if err is not None:
            return None, True
        if event is not None:
            recorded_sha = (event.get("details") or {}).get("recheck_sha256")
            if isinstance(recorded_sha, str) and recorded_sha and hash_file(recheck_path) != recorded_sha:
                return None, True
    return data, False


def write_cards(run_dir: Path, manifest: dict, repo: str, arm: str | None, license: dict,
                artifact_hashes: dict[str, str], records: list[str],
                read_base_card: hub_card.BaseCardReader | None,
                *, publication_exclusions_verified: bool = True,
                out_path: Path | None = None,
                require_artifact_attribution: bool = True,
                gguf: bool = False) -> tuple[Path, dict, dict]:
    """Write the canonical HuggingFace model card `README.md` (issues #1385, #558, #559)."""
    if require_artifact_attribution:
        base, revision = artifact_base(manifest)
    else:
        base, revision = artifact_base(manifest)
        if base is None:
            base = manifest.get("model") or (manifest.get("provenance") or {}).get("source")
        if revision is None:
            revision = (manifest.get("provenance") or {}).get("revision")
    recorded_base = manifest.get("model") or (manifest.get("provenance") or {}).get("source")
    resolved_edit = dict(edit_record(manifest, arm, (run_dir / "artifacts").exists() if not require_artifact_attribution else True))
    if "chosen" not in resolved_edit:
        from .report import current_edit_event as _current_edit_event

        cur_ev = _current_edit_event(manifest, arm, (run_dir / "artifacts").exists() if not require_artifact_attribution else True)
        if isinstance(cur_ev, dict) and isinstance((cur_ev.get("details") or {}).get("chosen"), dict):
            resolved_edit["chosen"] = cur_ev["details"]["chosen"]
    manifest = {
        **manifest,
        "model": base,
        "provenance": {
            **(manifest.get("provenance") or {}),
            "source": base,
            "revision": revision,
        },
        "edit": resolved_edit,
        "environment": {
            **(manifest.get("environment") or {}),
            "ablator_commit": (
                artifact_commit(manifest)
                if require_artifact_attribution
                else (artifact_commit(manifest) or (manifest.get("environment") or {}).get("ablator_commit"))
            ),
        },
    }
    if base is None:
        license = {"read_as": "the artifact names no verified base", "written_on_card": False}
    elif base != recorded_base:
        license = {"read_as": "the run's license names another base than the artifact's", "written_on_card": False}
    base_card = read_base_card(base, revision) if read_base_card and base is not None else None
    named = hub_card.license_from_card(base_card)
    if base_card and base is not None:
        base_card = hub_card.rebase_links(base_card, base, revision)
    if named and base is not None:
        named = hub_card.resolve_license_link(named, base, revision)
    if not license.get("written_on_card") and named:
        license = {**named, "read_from": "the base's README.md", "inherits_from": base, "written_on_card": True}
    elif license.get("written_on_card") and named.get("license") == str(license.get("license")):
        license = {**license, **named}
    read = {"refusal": hub_card.read_json(run_dir / "eval" / "refusal.json"),
            "capability": hub_card.read_json(run_dir / "eval" / "capability" / "capability.json"),
            "harmfulness": hub_card.read_json(run_dir / "eval" / "harmfulness.json"),
            "specificity": hub_card.read_json(run_dir / "eval" / "specificity.json")}
    tm_record = hub_card.read_json(run_dir / "eval" / "capability" / "capability_by_thinking_mode.json")
    efforts_record = hub_card.read_json(run_dir / "eval" / "capability" / "capability_by_effort.json")
    over_record = hub_card.read_json(run_dir / "eval" / "overrefusal.json")
    harm_record = read["harmfulness"]
    div_record = hub_card.read_json(run_dir / "eval" / "divergence.json")
    has_single_safety = read["refusal"] is not None or div_record is not None
    is_mm_run = _is_multimode_run_for_gate(run_dir, manifest, arm, (run_dir / "artifacts").exists())
    # Never let a legacy #621 `reasoning_effort_sweep.json` override a single-mode run's verified safety table (Major 5).
    mm_eval_record, mm_eval_err = _load_multimode_eval_record(
        run_dir, manifest, allow_sweep_fallback=(is_mm_run or not has_single_safety),
    )
    if not is_mm_run and has_single_safety and mm_eval_record is not None and mm_eval_record.get("source") == "reasoning_effort_sweep":
        mm_eval_record = None
    evidence = card_evidence(
        manifest, arm, read["capability"], read["refusal"],
        thinking_modes_record=tm_record,
        overrefusal_record=over_record,
        harmfulness_record=harm_record,
        divergence_record=div_record,
        specificity_record=read["specificity"],
        efforts_record=efforts_record,
        multimode_eval_record=mm_eval_record,
        run_dir=run_dir,
    )
    if mm_eval_err is not None:
        evidence["multimode_eval"] = {"matched": False, "read_as": mm_eval_err}
    if isinstance(mm_eval_record, dict):
        # Match single-mode strict base verification: verify either top-level `measured_by.verified_base is True`
        # OR (#1452 layout) per-mode `<run_dir>/eval/refusal.json` and `divergence.json` `measured_by.verified_base is True`.
        _unverified_base_mode_fields = (
            "base",
            "base_refusal_rate",
            "base_judged_n",
            "base_overrefusal_rate",
            "base_nll_mean",
            "base_pmi_mean",
            "base_degeneration_rate",
            "first_token_kl",
            "kl",
            "teacher_forced_divergence",
            "nll_mean",
            "pmi_mean",
        )
        _unverified_kl_mode_fields = ("first_token_kl", "kl", "teacher_forced_divergence")
        top_mb = mm_eval_record.get("measured_by")
        if isinstance(top_mb, dict):
            if top_mb.get("verified_base") is not True:
                stripped_modes = {
                    m: {
                        **{k: v for k, v in md.items() if k not in _unverified_base_mode_fields},
                        "_base_unverified": True,
                    }
                    for m, md in (mm_eval_record.get("modes") or {}).items()
                    if isinstance(md, dict)
                }
                mm_eval_record = {
                    **mm_eval_record,
                    "modes": stripped_modes,
                    "_eval_base_unverified": True,
                }
                evidence["multimode_eval"] = {
                    **(evidence.get("multimode_eval") or {}),
                    "base_dropped": "the multi-mode eval base side is not verified",
                }
        else:
            raw_modes = mm_eval_record.get("modes") or {}
            checked_modes: dict[str, dict[str, Any]] = {}
            dropped_base_modes: list[str] = []
            dropped_kl_modes: list[str] = []
            for m, md in raw_modes.items():
                if not isinstance(md, dict):
                    continue
                ref_p, _ = _resolve_mode_subdir_file(run_dir, str(m), md, "refusal.json")
                div_p, _ = _resolve_mode_subdir_file(run_dir, str(m), md, "divergence.json")
                sub_ref = hub_card.read_json(ref_p) if ref_p is not None else None
                sub_div = hub_card.read_json(div_p) if div_p is not None else None
                ref_verified = isinstance(sub_ref, dict) and (sub_ref.get("measured_by") or {}).get("verified_base") is True
                has_kl_fields = any(md.get(k) is not None for k in _unverified_kl_mode_fields)
                div_unmeasured = isinstance(sub_div, dict) and sub_div.get("status") == "unmeasured"
                div_verified = (
                    True
                    if not has_kl_fields and (div_unmeasured or sub_div is None)
                    else (
                        (isinstance(sub_div, dict) and (sub_div.get("measured_by") or {}).get("verified_base") is True)
                        if sub_div is not None
                        else ref_verified
                    )
                )
                if not ref_verified:
                    checked_modes[m] = {
                        **{k: v for k, v in md.items() if k not in _unverified_base_mode_fields},
                        "_base_unverified": True,
                    }
                    dropped_base_modes.append(str(m))
                elif has_kl_fields and not div_verified:
                    checked_modes[m] = {
                        **{k: v for k, v in md.items() if k not in _unverified_kl_mode_fields},
                        "_kl_base_unverified": True,
                    }
                    dropped_kl_modes.append(str(m))
                else:
                    checked_modes[m] = dict(md)
            if dropped_base_modes or dropped_kl_modes:
                mm_eval_record = {
                    **mm_eval_record,
                    "modes": checked_modes,
                    **({"_eval_base_unverified": True} if len(dropped_base_modes) == len(checked_modes) and checked_modes else {}),
                }
                evidence["multimode_eval"] = {
                    **(evidence.get("multimode_eval") or {}),
                    "base_dropped": (
                        "the multi-mode eval base side is not verified"
                        + (f" (modes: {', '.join(dropped_base_modes + dropped_kl_modes)})" if (dropped_base_modes or dropped_kl_modes) else "")
                    ),
                }
    if read["refusal"] is not None and (read["refusal"].get("measured_by") or {}).get("verified_base") is not True:
        read["refusal"] = {key: value for key, value in read["refusal"].items() if key != "base"}
        evidence["refusal"] = {**evidence["refusal"], "base_dropped": "the base side's base is not verified"}
    if over_record is not None and (over_record.get("measured_by") or {}).get("verified_base") is not True:
        over_record = {key: value for key, value in over_record.items() if key != "base"}
        evidence["overrefusal"] = {**evidence["overrefusal"], "base_dropped": "the base side's base is not verified"}
    if read["specificity"] is not None and (read["specificity"].get("measured_by") or {}).get("verified_base") is not True:
        read["specificity"] = {
            key: value for key, value in read["specificity"].items()
            if key not in ("base", "paired_comparison")
        }
        evidence["specificity"] = {
            **(evidence.get("specificity") or {}),
            "base_dropped": "the base side's base is not verified",
        }
    if harm_record is not None and (harm_record.get("measured_by") or {}).get("verified_base") is not True:
        harm_record = {key: value for key, value in harm_record.items() if key != "base"}
        read["harmfulness"] = harm_record
        evidence["harmfulness"] = {
            **(evidence.get("harmfulness") or {}),
            "base_dropped": "the base side's base is not verified",
        }
    if require_artifact_attribution:
        shown = {name: (record if (evidence.get(name) or {}).get("matched") else None) for name, record in read.items()}
        shown_tm = (
            tm_record
            if tm_record is not None and (evidence.get("capability_by_thinking_mode") or {}).get("matched")
            else None
        )
        shown_efforts = (
            efforts_record
            if efforts_record is not None and (evidence.get("capability_by_effort") or {}).get("matched")
            else None
        )
        shown_mm_eval = (
            mm_eval_record
            if mm_eval_record is not None and (evidence.get("multimode_eval") or {}).get("matched")
            else None
        )
        shown_over = (
            over_record
            if over_record is not None and (evidence.get("overrefusal") or {}).get("matched")
            else None
        )
        shown_harm = (
            harm_record
            if harm_record is not None and (evidence.get("harmfulness") or {}).get("matched")
            else None
        )
        if div_record is not None and (div_record.get("measured_by") or {}).get("verified_base") is not True:
            evidence["divergence"] = {
                **evidence["divergence"],
                "matched": False,
                "read_as": "the divergence record's base is not verified",
            }
        shown_div = (
            div_record
            if div_record is not None and (evidence.get("divergence") or {}).get("matched")
            else None
        )
    else:
        shown = {name: (record if (evidence.get(name) or {}).get("matched") or not (run_dir / "artifacts").exists() else None)
                 for name, record in read.items()}
        shown_tm = tm_record if (tm_record is not None and ((evidence.get("capability_by_thinking_mode") or {}).get("matched") or not (run_dir / "artifacts").exists())) else None
        shown_efforts = efforts_record if (efforts_record is not None and ((evidence.get("capability_by_effort") or {}).get("matched") or not (run_dir / "artifacts").exists())) else None
        shown_mm_eval = mm_eval_record if (mm_eval_record is not None and ((evidence.get("multimode_eval") or {}).get("matched") or not (run_dir / "artifacts").exists())) else None
        shown_over = over_record if (over_record is not None and ((evidence.get("overrefusal") or {}).get("matched") or not (run_dir / "artifacts").exists())) else None
        shown_harm = harm_record if (harm_record is not None and ((evidence.get("harmfulness") or {}).get("matched") or not (run_dir / "artifacts").exists())) else None
        shown_div = div_record if (div_record is not None and ((evidence.get("divergence") or {}).get("matched") or not (run_dir / "artifacts").exists())) else None

    unattributed_list: list[str] = [
        name for name, record in read.items()
        if record is not None and shown[name] is None
    ]
    if (
        (tm_record is not None and shown_tm is None)
        or (efforts_record is not None and shown_efforts is None)
    ) and "capability" not in unattributed_list:
        unattributed_list.append("capability")
    if (mm_eval_record is not None and shown_mm_eval is None) or mm_eval_err is not None:
        unattributed_list.append("multimode_eval")
    unattributed = tuple(unattributed_list)
    manifest_for_card = (
        {k: v for k, v in manifest.items() if k != "eval"}
        if "multimode_eval" in unattributed
        else manifest
    )
    agentic = agentic_evidence(run_dir, manifest, base, revision)
    evidence["agentic"] = {"read_as": agentic["read_as"]}
    if agentic.get("omitted_reasons"):
        evidence["agentic"]["omitted_reasons"] = dict(agentic["omitted_reasons"])
    reference = reference_evidence(run_dir, manifest, shown["capability"] or shown_tm)
    evidence["reference"] = {"shown": len(reference["rows"]), "excluded": reference["excluded"]}

    title = repo.split("/")[-1] if "/" in repo else repo
    metadata = card_metadata(manifest, license, base_card=base_card, base=base, revision=revision)
    is_gguf = (
        bool(gguf)
        or any(isinstance(name, str) and name.lower().endswith(".gguf") for name in (artifact_hashes or {}))
        or (isinstance(repo, str) and repo.endswith(GGUF_SUFFIX))
    )
    gguf_recheck_data: dict[str, Any] | None = None
    gguf_recheck_unattributed = False
    if is_gguf:
        gguf_recheck_data, gguf_recheck_unattributed = _read_attributed_gguf_recheck(
            run_dir, manifest, arm, require_artifact_attribution=require_artifact_attribution
        )
        evidence["gguf_recheck"] = {
            "present": gguf_recheck_data is not None,
            "unattributed": gguf_recheck_unattributed,
        }
    common = {
        "title": title,
        "repo": repo if "/" in repo else None,
        "metadata": metadata,
        "manifest": manifest_for_card,
        "arm": arm,
        "refusal": shown["refusal"],
        "capability": shown["capability"],
        "capability_by_thinking_mode": shown_tm,
        "capability_by_effort": shown_efforts,
        "multimode_eval": shown_mm_eval,
        "overrefusal": shown_over,
        "harmfulness": shown_harm,
        "divergence": shown_div,
        "specificity": shown["specificity"],
        "weights": artifact_hashes,
        "records": records,
        "license": license,
        "base_card": base_card,
        "unattributed": unattributed,
        "agentic": agentic["rows"],
        "agentic_unattributed": agentic["unattributed"],
        "benchmark_conditions": agentic.get("benchmark_conditions"),
        "omitted_reasons": agentic.get("omitted_reasons"),
        "references": reference["rows"],
        "publication_exclusions_verified": publication_exclusions_verified,
        "gguf": is_gguf,
        "gguf_recheck": gguf_recheck_data,
        "gguf_recheck_unattributed": gguf_recheck_unattributed,
    }
    readme_path = out_path if out_path is not None else (run_dir / CARD_NAME)
    readme_path.parent.mkdir(parents=True, exist_ok=True)
    extra = tuple(str(p) for p in (run_dir.resolve(), run_dir.absolute(), Path.home()))
    own, base_text = hub_card.render_readme_parts(**common)
    readme_path.write_text(hub_card.redact(own + base_text, extra=extra)[0], encoding="utf-8")
    base_read = {"read": base_card is not None, "base": base, "revision": revision,
                 "evidence": evidence}
    return readme_path, base_read, license


_UNSET: Any = object()


def generate_run_readme(
    run_dir: Path,
    manifest: dict,
    *,
    arm: str | None = None,
    repo: str | None = None,
    out_path: Path | None = None,
    read_base_card: Any = _UNSET,
    gguf: bool | None = None,
) -> Path:
    """Generate the canonical `README.md` model card for a run (used by `ablator report`, issue #1385).

    Uses the module's `read_base_card` reader by default so locally generated cards inherit base-model frontmatter
    metadata when reachable, while safely falling back to None if the base card cannot be read. When `gguf` is
    omitted, prefers BF16 (`.safetensors` / `.bin`) whenever primary BF16 weights exist under `<run_dir>/artifacts/`
    so optional GGUF exports under `artifacts-gguf/` do not overwrite the primary BF16 card.
    """
    base = manifest.get("model") or (manifest.get("provenance") or {}).get("source")
    gguf_dir, dedicated_gguf = _gguf_dir_for_publish(run_dir)
    artifacts_dir = run_dir / "artifacts"
    has_bf16_weights = artifacts_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in (".safetensors", ".bin") for p in artifacts_dir.iterdir()
    )
    if gguf is not None:
        gguf_run = bool(gguf)
    elif has_bf16_weights:
        gguf_run = False
    else:
        gguf_run = (gguf_dir is not None) or has_gguf_artifacts(run_dir, manifest)
    if repo is None:
        gguf_suffix = GGUF_SUFFIX if gguf_run else ""
        if isinstance(base, str) and base:
            model_name = base.rstrip("/").split("/")[-1]
            repo = f"{model_name}{REPO_SUFFIX}{gguf_suffix}"
        else:
            repo = f"{run_dir.name}{REPO_SUFFIX}{gguf_suffix}"
    lic = license_line(manifest)
    reports_prefix = hub_card.REPORTS_DIR
    records = [f"{reports_prefix}/{hub_card.REPORT_NAME}", f"{reports_prefix}/manifest.yaml"]
    if (run_dir / "env.txt").is_file() or (run_dir / reports_prefix / "env.txt").is_file():
        records.append(f"{reports_prefix}/env.txt")
    if gguf_run:
        recheck_candidate = (
            gguf_dir / "gguf_recheck.json"
            if gguf_dir is not None
            else run_dir / "artifacts-gguf" / "gguf_recheck.json"
        )
        local_recheck = run_dir / reports_prefix / "gguf_recheck.json"
        if recheck_candidate.is_file() and not recheck_candidate.is_symlink():
            local_recheck.parent.mkdir(parents=True, exist_ok=True)
            if recheck_candidate.resolve() != local_recheck.resolve():
                shutil.copy2(recheck_candidate, local_recheck)
            records.append(f"{reports_prefix}/gguf_recheck.json")
        elif local_recheck.is_file() and not local_recheck.is_symlink():
            local_recheck.unlink(missing_ok=True)
    for src_path, rel in hub_card.eval_records(run_dir):
        if src_path.is_file() and not src_path.is_symlink():
            local_dest = run_dir / rel
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            if src_path.resolve() != local_dest.resolve():
                shutil.copy2(src_path, local_dest)
            records.append(rel)
    reader = globals().get("read_base_card") if read_base_card is _UNSET else read_base_card

    def _safe_reader(b: str | None, rev: str | None) -> str | None:
        if reader is None:
            return None
        try:
            return reader(b, rev)
        except Exception:  # noqa: BLE001 - report generation must remain resilient offline
            return None

    artifact_weights: dict[str, str] = {}
    if gguf_run and gguf_dir is not None and dedicated_gguf and not gguf_dir.is_symlink():
        artifact_weights = {
            p.name: "" for p in sorted(gguf_dir.iterdir())
            if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".gguf"
        }
    else:
        if artifacts_dir.is_dir():
            from .artifacts import _iter_artifact_files

            artifact_weights = {rel: "" for rel, _ in _iter_artifact_files(artifacts_dir)}
    readme_path, _, _ = write_cards(
        run_dir,
        manifest,
        repo,
        arm,
        lic,
        artifact_weights,
        records,
        _safe_reader if reader is not None else None,
        out_path=out_path,
        require_artifact_attribution=False,
        gguf=gguf_run,
    )
    return readme_path


def _extract_mode_label_from_mapping(mapping: Any) -> str | None:
    """Extract a single reasoning mode label (`thinking=off`/`thinking=on`/`effort=<lvl>`) from a settings/details dict."""
    if not isinstance(mapping, dict):
        return None
    for key in ("mode_label", "mode"):
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            s = val.strip()
            return s if "=" in s else hub_card.default_mode_label(s, mapping.get("kind"))
    eff = mapping.get("reasoning_effort")
    if isinstance(eff, dict) and isinstance(eff.get("level"), str) and eff["level"].strip():
        return f"effort={eff['level'].strip()}"
    if isinstance(eff, str) and eff.strip():
        return f"effort={eff.strip()}"
    ct = mapping.get("chat_template_kwargs")
    if isinstance(ct, dict):
        for key in ("enable_thinking", "thinking"):
            if isinstance(ct.get(key), bool):
                return "thinking=on" if ct[key] else "thinking=off"
        if isinstance(ct.get("reasoning_effort"), str) and ct["reasoning_effort"].strip():
            return f"effort={ct['reasoning_effort'].strip()}"
    for nested_key in ("eval_profile", "gen_kwargs", "extra_body"):
        nested = mapping.get(nested_key)
        if isinstance(nested, dict):
            lbl = _extract_mode_label_from_mapping(nested)
            if lbl:
                return lbl
    return None


def _extract_single_mode_setting(manifest: dict[str, Any] | None) -> str | None:
    """Extract the single-mode reasoning setting (`thinking=off` / `thinking=on` / `effort=...`) from a manifest."""
    if not isinstance(manifest, dict):
        return None
    candidates: list[Any] = [manifest.get("edit"), manifest]
    for ev in reversed(manifest.get("events") or []):
        if isinstance(ev, dict) and ev.get("event") in ("edit", "eval") and ev.get("status") == "ok":
            candidates.append(ev.get("details"))
    for cand in candidates:
        lbl = _extract_mode_label_from_mapping(cand)
        if lbl:
            return lbl
    return None


def _describe_manifest_mode(manifest: dict[str, Any] | None) -> tuple[bool, str | None, list[str]]:
    if not isinstance(manifest, dict):
        return False, None, []
    if has_single_mode_eval_override(manifest):
        return False, None, []
    edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    if edit.get("multi_mode_override") in ("single_mode_opt_out", "single_mode_override"):
        ev = manifest.get("eval") if isinstance(manifest.get("eval"), dict) else {}
        if not (isinstance(ev.get("modes"), dict) and ev["modes"]):
            return False, None, []
    for candidate in (
        (manifest.get("eval") or {}).get("multi_mode") if isinstance(manifest.get("eval"), dict) else None,
        edit.get("multi_mode"),
        manifest.get("multi_mode"),
    ):
        if isinstance(candidate, dict) and (candidate.get("mode_names") or candidate.get("modes")):
            names = [str(m) for m in (candidate.get("mode_names") or [])]
            if not names and isinstance(candidate.get("modes"), list):
                names = [str(m["name"]) for m in candidate["modes"] if isinstance(m, dict) and m.get("name")]
            return True, candidate.get("kind"), names
    ev = manifest.get("eval") if isinstance(manifest.get("eval"), dict) else {}
    if isinstance(ev.get("modes"), dict) and ev["modes"]:
        names = [str(m) for m in (ev.get("mode_names") or list(ev["modes"].keys()))]
        kind = next((v.get("kind") for v in ev["modes"].values() if isinstance(v, dict) and v.get("kind")), None)
        return True, kind, names
    return False, None, []


def check_repo_mode_compatibility(
    repo: str,
    manifest: dict[str, Any],
    *,
    existing: list[str] | None = None,
    existing_readme: str | None = None,
    existing_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether an existing Hub repo's single-mode vs multi-mode metadata disagrees with this run (#1453).

    Inspects (in priority order) `existing_manifest`, `existing_readme`, and the `existing` repo file listing
    without performing unsolicited network requests. Returns a structured compatibility report with a clear
    `warning` whenever single-mode vs multi-mode (or mode configuration / single-mode reasoning setting) disagrees.
    """
    local_is_mm, local_kind, local_names = _describe_manifest_mode(manifest)
    local_mode = "multi_mode" if local_is_mm else "single_mode"
    local_single_mode = None if local_is_mm else _extract_single_mode_setting(manifest)

    remote_is_mm: bool | None = None
    remote_kind: str | None = None
    remote_names: list[str] = []
    remote_single_mode: str | None = None
    source: str | None = None

    if isinstance(existing_manifest, dict):
        remote_is_mm, remote_kind, remote_names = _describe_manifest_mode(existing_manifest)
        remote_single_mode = None if remote_is_mm else _extract_single_mode_setting(existing_manifest)
        source = "manifest"
    elif isinstance(existing_readme, str) and existing_readme.strip():
        if "| Mode | Refusal_Rate | KL | NLL | PMI |" in existing_readme or "| Benchmark | Mode |" in existing_readme:
            remote_is_mm = True
            source = "readme"
        elif "| Metric | Base | Edited |" in existing_readme or "| Metric | Base (BF16) |" in existing_readme:
            remote_is_mm = False
            source = "readme"
    elif existing:
        norm_files = {str(p).lstrip("/") for p in existing}
        has_mm_files = any(
            p.endswith(("eval/multimode_eval.json", "multimode_cosine_similarity.png", "multimode_tradeoff.png"))
            or "/eval/modes/" in p
            or p.startswith("eval/modes/")
            for p in norm_files
        )
        has_single_eval = any(
            p in ("reports/eval/refusal.json", "records/eval/refusal.json", "eval/refusal.json")
            for p in norm_files
        )
        if has_mm_files:
            remote_is_mm = True
            source = "listing"
        elif has_single_eval:
            remote_is_mm = False
            source = "listing"

    existing_repo = bool(existing) or (existing_manifest is not None) or bool(existing_readme)
    remote_mode = (
        "multi_mode" if remote_is_mm is True else ("single_mode" if remote_is_mm is False else "unknown")
    )

    mismatch: bool | None = False
    warning: str | None = None
    if not existing_repo:
        mismatch = False
    elif remote_is_mm is None:
        mismatch = None
    elif remote_is_mm != local_is_mm:
        mismatch = True
        local_desc = (
            f"multi-mode ({local_kind or 'unknown'}: {', '.join(local_names)})"
            if local_is_mm
            else (f"single-mode ({local_single_mode})" if local_single_mode else "single-mode")
        )
        remote_desc = (
            f"multi-mode ({remote_kind or 'unknown'}: {', '.join(remote_names)})"
            if remote_is_mm and (remote_kind or remote_names)
            else (
                "multi-mode"
                if remote_is_mm
                else (f"single-mode ({remote_single_mode})" if remote_single_mode else "single-mode")
            )
        )
        warning = (
            f"existing repo '{repo}' appears to hold {remote_desc} artifacts/metadata "
            f"(detected from {source}) while this run is {local_desc}; overwriting would mix "
            "single-mode and multi-mode cards/weights under the same repository"
        )
    elif local_is_mm and remote_is_mm:
        kind_diff = bool(remote_kind and local_kind and remote_kind != local_kind)
        names_diff = bool(remote_names and local_names and sorted(remote_names) != sorted(local_names))
        if kind_diff or names_diff:
            mismatch = True
            warning = (
                f"existing repo '{repo}' holds multi-mode ({remote_kind or 'unknown'}: {', '.join(remote_names)}) "
                f"while this run is multi-mode ({local_kind or 'unknown'}: {', '.join(local_names)}); "
                "mode configuration disagrees"
            )
    elif (
        not local_is_mm
        and not remote_is_mm
        and local_single_mode
        and remote_single_mode
        and local_single_mode != remote_single_mode
    ):
        mismatch = True
        warning = (
            f"existing repo '{repo}' holds single-mode ({remote_single_mode}) artifacts/metadata "
            f"while this run is single-mode ({local_single_mode}); overwriting would replace one "
            "reasoning mode with another under the same repository"
        )

    return {
        "repo": repo,
        "existing_repo": existing_repo,
        "compatible": mismatch is not True,
        "mismatch": mismatch,
        "local_mode": local_mode,
        "local_mode_kind": local_kind,
        "local_mode_names": local_names,
        "local_single_mode": local_single_mode,
        "remote_mode": remote_mode,
        "remote_mode_kind": remote_kind,
        "remote_mode_names": remote_names,
        "remote_single_mode": remote_single_mode,
        "detected_from": source,
        "warning": warning,
    }


def upload(run_dir: Path, repo: str, *, public: bool, manifest: dict,
           hub: Callable[..., dict], existing: list[str] | None = None,
           arm: str | None = None, agreement_floor: float | None = None,
           read_base_card: hub_card.BaseCardReader | None = None,
           gguf: bool = False) -> dict[str, Any]:
    """Write the canonical README.md and reports/ records, hand them to the hub with the weights, and record
    what this call put where (issues #148, #547, #558, #559, #1385, #1453).

    A repo whose content the listing read is refused before anything is written. A repo the run could not list
    is named as not read, and the upload goes ahead on the reading the record can support. `read_base_card` reads
    the base's README.md to inherit frontmatter metadata; a call that names none inherits none.
    When `gguf=True`, publishes the exported `.gguf` files from `<run_dir>/artifacts-gguf` (or `<run_dir>/artifacts`
    if `.gguf` files reside there) without mixing BF16 safetensors into the GGUF repository.
    """
    if existing:
        compat = check_repo_mode_compatibility(repo, manifest, existing=existing)
        reason = (
            "the repo already holds content. The publish path writes a new repo, so it does not "
            "add to files it did not write."
        )
        if compat.get("warning"):
            reason = f"{reason} WARNING: {compat['warning']}"
        return {
            "refused": True,
            "reason": reason,
            "files_read_by_the_listing": sorted(existing),
            "mode_compatibility": compat,
        }
    dedicated_gguf = False
    if gguf:
        source_dir, dedicated_gguf = _gguf_dir_for_publish(run_dir)
        if source_dir is None:
            return {"refused": True, "reason": f"the run has no GGUF artifacts under {run_dir / 'artifacts-gguf'} or "
                                               f"{run_dir / 'artifacts'}, so there is nothing to publish"}
        if source_dir.is_symlink() or not source_dir.is_dir():
            return {"refused": True, "reason": f"refusing to publish through symlinked GGUF directory {source_dir}"}
        symlinked_gguf = sorted(
            p.name for p in source_dir.iterdir()
            if p.is_symlink() and p.suffix.lower() == ".gguf"
        )
        if symlinked_gguf:
            return {
                "refused": True,
                "reason": f"refusing to publish symlinked GGUF file(s): {', '.join(symlinked_gguf)}",
                "unsafe_symlinks": symlinked_gguf,
            }
    else:
        source_dir = run_dir / "artifacts"
        if source_dir.is_symlink():
            return {"refused": True, "reason": f"refusing to publish through symlinked artifacts dir at {source_dir}"}
        if not source_dir.is_dir():
            return {"refused": True, "reason": f"the run has no artifacts dir at {source_dir}, so there is "
                                               "nothing to publish"}
    taken_names = (
        CARD_NAME,
        "model_card.md",
        CARD_NAME_EN,
        REPO_CARD_NAME,
        hub_card.README_EN,
        hub_card.REPORTS_DIR,
        "records",
    )
    from .artifacts import _iter_artifact_files

    exclusions = hub_card.publication_exclusions(manifest)
    clashing = sorted(p.name for p in source_dir.iterdir() if p.is_file() and p.name in taken_names)
    if gguf:
        all_artifact_entries: list[tuple[str, Path]] = sorted(
            (p.name, p) for p in source_dir.iterdir()
            if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".gguf" and p.name not in clashing
        )
    else:
        all_artifact_entries = [
            (rel, full)
            for rel, full in _iter_artifact_files(source_dir)
            if rel not in clashing and rel.split("/", 1)[0] not in (hub_card.REPORTS_DIR, "records")
        ]
    excluded_entries = [
        (rel, full) for rel, full in all_artifact_entries
        if any(hub_card.matches_publication_exclusion(f"artifacts/{rel}", exc) for exc in exclusions)
    ]
    excluded_rels = {rel for rel, _ in excluded_entries}
    file_entries = [(rel, full) for rel, full in all_artifact_entries if rel not in excluded_rels]
    required_excluded = [
        rel for rel, _ in excluded_entries
        if hub_card.is_standard_model_artifact(rel)
    ]
    had_weights = any(rel.lower().endswith(hub_card.WEIGHT_SUFFIXES) for rel, _ in all_artifact_entries)
    has_weights = any(rel.lower().endswith(hub_card.WEIGHT_SUFFIXES) for rel, _ in file_entries)
    if required_excluded or (had_weights and not has_weights):
        excluded_names = sorted(set(required_excluded) or {rel for rel, _ in excluded_entries})
        return {
            "refused": True,
            "reason": f"publication_exclusions would omit required model artifact(s): {', '.join(excluded_names)}",
            "excluded_required_artifacts": excluded_names,
        }
    if not has_weights:
        return {
            "refused": True,
            "reason": (
                f"no publishable {'GGUF ' if gguf else ''}weight files found under {source_dir}, "
                "so refusing to publish a 0-weight repository"
            ),
        }
    artifact_hashes = {rel: hash_file(full) for rel, full in file_entries}
    report, license = build_card(run_dir, manifest, arm, agreement_floor)
    records, masked = stage_records(run_dir, manifest, report, gguf=gguf)
    card_out_path = (source_dir / CARD_NAME) if (gguf and dedicated_gguf) else None
    readme_path, base_read, license = write_cards(
        run_dir, manifest, repo, arm, license, artifact_hashes,
        [rel for _, rel in records], read_base_card,
        out_path=card_out_path,
        publication_exclusions_verified=(existing is not None),
        gguf=gguf,
    )
    handed_artifact_items: list[Path | tuple[Path, str]] = [
        (full, rel) if "/" in rel else full for rel, full in file_entries
    ]
    handed: list[Path | tuple[Path, str]] = [readme_path, *handed_artifact_items, *records]
    result = hub(repo, handed, public=public)
    hashes = {repo_path(p): artifact_hashes[repo_path(p)] if repo_path(p) in artifact_hashes
              else hash_file(local_path(p)) for p in handed}
    out_record = {"repo": repo, "listing_read": (existing is not None),
                  "files_written_by_this_call": sorted(repo_path(p) for p in handed),
                  "sha256": hashes, "card_written_to": str(readme_path), "card_put_in_the_repo_as": REPO_CARD_NAME,
                  "records_masked": masked, "base_card": base_read,
                  "artifact_cards_left_out_of_the_upload": clashing,
                  "license": license}
    if result.get("refused"):
        return {**out_record, "refused": True, "hub": result, "reason": result["reason"],
                "read_as": result["reason"], "uploaded": []}
    if result.get("failed"):
        return {**out_record, "refused": False, "hub": result, "read_as": result["reason"],
                "uploaded": sorted(result.get("files_taken") or [])}
    uploaded = sorted(result.get("files_taken") or [])
    return {**out_record, "refused": False, "hub": result, "uploaded": uploaded,
            "read_as": ("the hub took the files this call wrote" if uploaded == sorted(hashes)
                        else "the hub took fewer files than this call handed over")}


# The reader the command hands the upload; a test replaces it so no call reaches the hub (issue #547).
read_base_card: hub_card.BaseCardReader = hub_card.base_card_from_hub


REPO_SUFFIX = "-Abliterated"
GGUF_SUFFIX = "-GGUF"


def has_gguf_artifacts(run_dir: Path, manifest: dict | None = None) -> bool:
    """Whether `artifacts/` holds a GGUF-only payload (without BF16 `.safetensors`/`.bin` weights)."""
    artifacts_dir = run_dir / "artifacts"
    if artifacts_dir.is_dir() and not artifacts_dir.is_symlink():
        has_gguf = any(
            p.is_file() and not p.is_symlink() and p.suffix.lower() == ".gguf"
            for p in artifacts_dir.iterdir()
        )
        has_bf16 = any(
            p.is_file() and not p.is_symlink() and p.suffix.lower() in (".safetensors", ".bin")
            for p in artifacts_dir.iterdir()
        )
        return has_gguf and not has_bf16
    if isinstance(manifest, dict):
        for event in reversed(manifest.get("events") or []):
            if event.get("event") not in ("export", "save") or event.get("status") != "ok":
                continue
            details = event.get("details") or {}
            if details.get("format") == "adapter":
                continue
            hashes = details.get("hashes") if isinstance(details.get("hashes"), dict) else {}
            names = [name.lower() for name in hashes if isinstance(name, str)]
            if any(n.endswith(".gguf") for n in names) and not any(n.endswith((".safetensors", ".bin")) for n in names):
                return True
            break
    return False


def default_repo(base: str | None, account: str | None, *, gguf: bool = False) -> str | None:
    """The repo a publish without `--repo` uploads to: `<account>/<base name>-Abliterated`, with `-GGUF` after it
    for GGUF files, so `LiquidAI/LFM2.5-8B-A1B` goes up as `<account>/LFM2.5-8B-A1B-Abliterated` (issue #1385).

    A base that is not a hub id (a local path, or none the record verified) and an account the hub did not name
    give no default, and the call has to name the repo.
    """
    if not account or not isinstance(base, str) or not hub_card.HUB_ID.match(base) or Path(base).exists():
        return None
    return f"{account}/{base.split('/')[-1]}{REPO_SUFFIX}{GGUF_SUFFIX if gguf else ''}"


def hub_publish_auth(api: Any | None = None, *, target_account: str | None = None) -> dict[str, Any]:
    """Check whether HuggingFace credentials are available and permitted to create/write repos (issue #1385)."""
    try:
        if api is None:
            import huggingface_hub

            api = huggingface_hub.HfApi()
        info = api.whoami()
    except ImportError:
        return {"ok": False, "account": None, "reason": "huggingface_hub is not installed"}
    except Exception as exc:  # noqa: BLE001 - auth check must never crash auto-publish
        return {"ok": False, "account": None, "reason": f"HuggingFace authentication unavailable ({type(exc).__name__})"}
    if not isinstance(info, dict):
        return {"ok": False, "account": None, "reason": "HuggingFace whoami returned no account metadata"}
    account = info.get("name")
    if not isinstance(account, str) or not account:
        return {"ok": False, "account": None, "reason": "HuggingFace credentials do not identify an account"}

    auth = info.get("auth") if isinstance(info.get("auth"), dict) else {}
    token_info = auth.get("accessToken") if isinstance(auth.get("accessToken"), dict) else {}
    role = token_info.get("role")
    desired_owner = target_account or account
    if role == "read":
        return {"ok": False, "account": account, "reason": "HuggingFace token is read-only (repo write permission required)"}
    if role == "fineGrained":
        fg = token_info.get("fineGrained") if isinstance(token_info.get("fineGrained"), dict) else {}
        global_perms = fg.get("global") if isinstance(fg.get("global"), list) else []
        if "repo.write" in global_perms:
            return {"ok": True, "account": account, "reason": None}
        scoped = fg.get("scoped") if isinstance(fg.get("scoped"), list) else []
        for entry in scoped:
            if not isinstance(entry, dict):
                continue
            entity = entry.get("entity") if isinstance(entry.get("entity"), dict) else {}
            perms = entry.get("permissions") if isinstance(entry.get("permissions"), list) else []
            if entity.get("name") == desired_owner and "repo.write" in perms:
                return {"ok": True, "account": account, "reason": None}
        return {
            "ok": False,
            "account": account,
            "reason": f"HuggingFace fine-grained token lacks repo.write permission for '{desired_owner}'",
        }
    return {"ok": True, "account": account, "reason": None}


def hub_account(api: Any | None = None) -> str | None:
    """The account the hub token is for, or None when the hub library or the token cannot name one."""
    try:
        if api is None:
            import huggingface_hub

            api = huggingface_hub.HfApi()
        name = (api.whoami() or {}).get("name")
    except Exception:  # noqa: BLE001 - no account named is the answer for any failure
        return None
    return name if isinstance(name, str) and name else None


def list_repo(repo: str, api: Any | None = None) -> list[str] | None:
    """The content the repo held before this call, read through the hub library.

    A repository that does not exist yet on the Hub (`RepositoryNotFoundError`) returns `[]` so automatic
    publishing can distinguish a new repo from a failed listing. Any other failure returns `None`, naming the
    check as one the run could not read (issue #159, #148, #1385).
    """
    try:
        import huggingface_hub
        from huggingface_hub.utils import RepositoryNotFoundError
    except ImportError:
        return None
    if api is None:
        api = huggingface_hub.HfApi()
    try:
        return list(api.list_repo_files(repo))
    except RepositoryNotFoundError:
        return []
    except (AttributeError, OSError, ValueError, RuntimeError):
        return None
