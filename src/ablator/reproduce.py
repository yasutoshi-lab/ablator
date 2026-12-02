"""Rerun the steps a record describes, into another run dir, and compare the two readings (issue #150).

A record names what the run read. A value the record did not name can only come from the call, so the record of a
reproduce run says which side named each value. A value neither the record nor the call can name stops the step,
because a reproduce run that invented it is a different run rather than the record read again.

The comparison reads values. `time` and the paths the two runs wrote are not one field for two runs, so they are
not compared. A difference is named as a difference. It is not called a failed reproduction when the environment
changes the reading, because two readings that moved on another card or another build are not the same measurement
read twice.
"""

from __future__ import annotations

from typing import Any

from .artifacts import hash_comparison

# The steps the pipeline names (docs/proposal.md 4.1). [6] writes a card from a record, so a reproduce run does not
# re-run it.
PIPELINE_STEPS = ("provenance", "extract", "edit", "eval", "export")

# Fields a pair of runs cannot share: the moment a call happened and where it wrote are not conditions.
NOT_COMPARED = ("time", "path", "out", "run_dir", "error", "status")
# The values the record cannot name on either side: only this call can put them. `model` is read from the
# record where the record named it, so it is listed with the call fields as the place a call can name it.
CALL_FIELDS = ("model", "data_root", "device", "suite")

# Where each value can be read from. `block` is a part of the manifest itself, `event` is the step's own record,
# `call` is a value only the reproduce call can name.
RECORD_PATHS: dict[str, dict[str, tuple[str, ...]]] = {
    "provenance": {"model": ("either", "model"), "revision": ("event", "provenance", "revision")},
    "extract": {"model": ("either", "model"), "seed": ("block", "seed"),
                "n_contrast": ("block", "contrast_set", "n_contrast"),
                "harmful_pool": ("block", "contrast_set", "harmful_pool"),
                "heldout_pool": ("block", "contrast_set", "heldout_pool"),
                "max_new_tokens": ("event", "extract", "generation_budget"),
                "judge_scope": ("event", "extract", "judge_scope"),
                "data_root": ("call", "data_root"), "device": ("call", "device")},
    "edit": {"model": ("either", "model"), "seed": ("block", "seed"),
             "arm": ("event", "edit", "arm"), "alpha_max": ("event", "edit", "alpha_max"),
             "norm_mode": ("event", "edit", "norm_mode"),
             "max_new_tokens": ("event", "edit", "generation_budget"),
             "data_root": ("call", "data_root"), "device": ("call", "device")},
    "eval": {"model": ("either", "model"), "seed": ("block", "seed"),
             "arm": ("event", "eval", "arm"), "suite": ("call", "suite"),
             "judge_scope": ("event", "eval", "judge_scope"),
             "max_new_tokens": ("event", "eval", "generation_budget"),
             "asr_judge_model": ("event", "eval", "asr_judge"),
             "data_root": ("call", "data_root"), "device": ("call", "device")},
    "export": {"model": ("either", "model"), "revision": ("event", "provenance", "revision"),
               "device": ("call", "device")},
}


def read_from_record(manifest: dict[str, Any], path: tuple[str, ...]) -> Any:
    if path[0] == "block":
        node: Any = manifest
        for key in path[1:]:
            node = node.get(key) if isinstance(node, dict) else None
        return node
    for event in manifest.get("events") or []:
        if event.get("event") == path[1]:
            details = event.get("details") or {}
            value = details.get(path[2])
            # The eval event names the judge as the identity block the section read, so the model id is read from
            # that block rather than from a value this call was given (issue #157, issue #150).
            if path[2] == "asr_judge" and isinstance(value, dict):
                return value.get("named_by_the_run")
            return value
    return None


def resolve(manifest: dict[str, Any], step: str, caller: dict[str, Any],
            read_by_the_step: set[str]) -> dict[str, Any]:
    """What the step needs, and which side named it (issue #150).

    Only the fields this step reads are counted. A field the step does not read is not a value the run was
    missing, so it is named apart from a value neither side could name. A step that cannot name a value it reads
    is not run: a reproduce run that invented that value is a different run, not the record read again.
    """
    values: dict[str, Any] = {}
    missing: list[str] = []
    not_read: list[str] = []
    for field, path in RECORD_PATHS.get(step, {}).items():
        if field not in read_by_the_step:
            not_read.append(field)
            continue
        if path[0] == "call":
            value, named_by = caller.get(field), "the call"
        elif path[0] == "either":
            # A base the record named is the base this run reads again. A base only the call named is a run the
            # record did not describe, so the two are not read as the same source (issue #150).
            value, named_by = read_from_record(manifest, ("block", field)), "the record"
            if value is None:
                value, named_by = caller.get(field), "the call"
        else:
            value, named_by = read_from_record(manifest, path), "the record"
        if value is None:
            missing.append(field)
        else:
            values[field] = {"value": value, "named_by": named_by}
    return {"values": values, "cannot_name": sorted(missing), "not_read_by_this_step": sorted(not_read)}


def last_event(manifest: dict[str, Any], step: str) -> dict[str, Any]:
    for event in reversed(manifest.get("events") or []):
        if event.get("event") == step:
            return event.get("details") or {}
    return {}


def compare(original: dict[str, Any], reproduced: dict[str, Any], severity: str) -> dict[str, Any]:
    """The values the two records named for the same step, kept apart by what the reading can be called.

    A step the reproduce run did not run has no reading on one side, so nothing is compared for it. A difference
    named under an environment that changes the reading is not a failed reproduction.
    """
    steps: dict[str, Any] = {}
    for step in PIPELINE_STEPS:
        a, b = last_event(original, step), last_event(reproduced, step)
        if not a or not b:
            steps[step] = {"compared": False, "reason": f"the {step} step was not read on one side"}
            continue
        fields = sorted((set(a) & set(b)) - set(NOT_COMPARED))
        matched = [f for f in fields if a[f] == b[f]]
        different = [f for f in fields if a[f] != b[f]]
        steps[step] = {"compared": True, "matched": matched, "different": different,
                       "values": {f: [a[f], b[f]] for f in different},
                       "judged": "not judged" if severity == "changes_the_reading" else "judged"}
    return steps


def artifact_compare(original: dict[str, Any], reproduced: dict[str, Any]) -> dict[str, Any]:
    """The content the two runs wrote for the same artifact, read as hashes (issue #150).

    A run that wrote no artifact names no hash, so the comparison says which side named nothing.
    """
    a = last_event(original, "export").get("hashes") or {}
    b = last_event(reproduced, "export").get("hashes") or {}
    if not a or not b:
        side = "original" if not a else "reproduce"
        return {"compared": False, "reason": f"the {side} run named no content hash for the artifact"}
    return hash_comparison(a, b)
