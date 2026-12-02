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

from .artifacts import expected_artifact, hash_comparison

# The steps the pipeline names (docs/proposal.md 4.1). [6] writes a card from a record, so a reproduce run does not
# re-run it.
PIPELINE_STEPS = ("provenance", "extract", "edit", "eval", "export")

# Fields a pair of runs cannot share: the moment a call happened and where it wrote are not conditions.
NOT_COMPARED = ("time", "path", "out", "run_dir", "error", "status")
# The values the record cannot name on either side: only this call can put them. `model` is read from the
# record where the record named it, so it is listed with the call fields as the place a call can name it.
CALL_FIELDS = ("model", "data_root", "device", "suite")

# A field the parser requires has no default that can stand for it, so a run that cannot name it is not a
# reproduction of the record.
MANDATORY = ("model",)

# The names the record puts for values a step's flag carries. A record names the generation budget, not the flag
# that asked for it, so the two are read as the same condition only through this mapping.
ALIASES = {"max_new_tokens": "generation_budget", "asr_judge_model": "asr_judge"}

# The blocks a condition value can be read from, apart from the step's own event.
BLOCKS = ("contrast_set", "provenance", "edit")

UNSET = object()

# The fields the record put as the value a flag carried. A name the event writes from `args` is an input the next
# call can be given again. A name the event writes from the search's answer is a measurement, so it is not
# restored: the edit event's `rank` is the rank the search chose, and `shape_trials` is the list of trials it ran,
# not the count the call asked for (issue #150, PR #161 review rounds 2 and 3).
INPUTS: dict[str, set[str]] = {
    "provenance": {"model", "revision", "device", "seed", "layer", "judge_scope", "max_new_tokens", "budget_margin"},
    "extract": {"model", "seed", "n_contrast", "harmful_pool", "harmless_pool", "heldout_pool", "layer",
                "judge_scope", "max_new_tokens", "data_root", "device"},
    "edit": {"model", "seed", "arm", "layer", "data_root", "device", "max_new_tokens",
            "alpha_max", "energy_budget", "norm_mode", "iterations", "n_harmless_kl", "overrefusal_gate",
            "degeneration_gate", "m_tests", "multi_start", "stable_core", "search_sampler", "tpe_trials",
            "capability_gate", "capability_pool", "capability_n"},
    "eval": {"model", "seed", "arm", "suite", "judge_scope", "max_new_tokens", "asr_judge_model", "asr_judge_b",
            "data_root", "device", "edited_device"},
    "export": {"model", "revision", "device", "data_root"},
}


def read_field(manifest: dict[str, Any], step: str, field: str) -> tuple[Any, str, str]:
    """The value the record put for this field, where it put it, and what the record put it as.

    A null the record put is a value the record named. It is not a missing input, because the original run read
    nothing there and the reproduce run has to read nothing there too (issue #150, PR #161 review round 1).

    `kind` is `input` when the field is a value a call can be given again, and `measurement` when the record put
    what the run read. A chosen rank and a list of trials are not counts the next call can be given (issue #150,
    PR #161 review round 3).
    """
    key = ALIASES.get(field, field)
    kind = "input" if field in INPUTS.get(step, set()) else "measurement"
    details = last_event(manifest, step)
    if key in details:
        value = details[key]
        # The eval event names the judge as the identity block the section read, so the model id is read from that
        # block rather than from a value this call was given (issue #157, issue #150).
        if key == "asr_judge" and isinstance(value, dict):
            return value.get("named_by_the_run"), f"the {step} event", kind
        return value, f"the {step} event", kind
    for block in BLOCKS:
        node = manifest.get(block)
        if isinstance(node, dict) and key in node:
            return node[key], f"the {block} block", kind
    if key in manifest:
        return manifest[key], "the manifest", kind
    return UNSET, "", kind


def resolve(manifest: dict[str, Any], step: str, caller: dict[str, Any],
            read_by_the_step: set[str]) -> dict[str, Any]:
    """What the step needs, and which side named it (issue #150).

    A field the record put as a value a call can be given again is restored from the record, even when the record
    put null there. A field the record put as a measurement is named as that and not restored, because a reproduce
    run that takes the chosen rank as the next call's cap runs a different search while claiming to read the same
    conditions. A field neither side named is read as the parser's default and named as that.
    """
    values: dict[str, Any] = {}
    defaults: list[str] = []
    measurements: list[str] = []
    cannot_name: list[str] = []
    for field in sorted(read_by_the_step):
        value, source, kind = read_field(manifest, step, field)
        if value is not UNSET:
            if kind == "measurement":
                measurements.append(field)
                continue
            # A required field cannot be satisfied by a null the record put. The record read nothing there, so the
            # call has to name it (issue #150, PR #161 review round 2).
            if field in MANDATORY and value is None:
                if caller.get(field) is None:
                    cannot_name.append(field)
                    continue
                values[field] = {"value": caller[field], "named_by": "the call",
                                  "read_from": "the call, because the record put null for a required field"}
                continue
            values[field] = {"value": value, "named_by": "the record", "read_from": source}
            continue
        if caller.get(field) is not None:
            values[field] = {"value": caller[field], "named_by": "the call"}
            continue
        if field in MANDATORY:
            cannot_name.append(field)
        else:
            defaults.append(field)
    return {"values": values, "read_the_parser_default": sorted(defaults), "cannot_name": sorted(cannot_name),
            "named_by_the_record_as_a_measurement": sorted(measurements)}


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
    # An export that reused an artifact wrote no event of its own, so the record that names the content is the
    # event that wrote the artifact on each side, not the event named `export` (issue #150, PR #161 review
    # round 1).
    a, b = expected_artifact(original), expected_artifact(reproduced)
    if not a or not b:
        side = "original" if not a else "reproduce"
        return {"compared": False, "reason": f"the {side} run named no record for the artifact"}
    return hash_comparison((a.get("details") or {}).get("hashes") or {},
                           (b.get("details") or {}).get("hashes") or {},
                           {"original": a.get("event"), "reproduce": b.get("event")})
