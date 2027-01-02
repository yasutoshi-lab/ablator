"""Result aggregation, comparison tables, model card generation, and graphs.

Graphs regenerate from manifest + raw eval JSON via `ablator report --from <run>`
(never hand-edited; docs/evaluation.md 4.5). matplotlib is an optional extra.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .artifacts import write_failed
from .evaluate.anchor import anchor_criterion_free_auc
from .evaluate.budget_curve import (
    all_trials_from_search,
    budget_curve_from_run,
    compute_budget_curve,
    format_budget_curve_markdown,
    plot_budget_curve,
)
from .evaluate.noise import (
    EQUALITY_TOLERANCE_PP,
    compare_delta_to_seed_noise,
    decision_floor,
    format_exceeds_seed_noise,
    seed_record,
)
from .evaluate.overlap import (
    compute_prompt_set_overlap,
    estimation_prompts_from_manifest,
    format_prompt_set_overlap_summary,
)
from .evaluate.refusal import window_text
from .evaluate.stats import sdt_metrics, search_noise_floor, two_se_floor, wilson
from .manifest import CLAIM_SIDES, MANIFEST_NAME
from .manifest import load as load_manifest
from .provenance import same_base_as_recorded
from .timing import extract_search_compute_from_manifest

SEED_MARK = "-seed"

# Eval section keys rendered by dedicated markdown sections rather than generic flat eval metrics (issue #1279).
_DEDICATED_SECTION_KEYS: frozenset[str] = frozenset({
    "capability.measurability",
    "projection_residual",
    "projection_residual_heal",
    "write_group_decomposition",
    "direction_null_control",
    "component_core",
    "calibration",
    "blind_audit",
    "specificity",
    "statistical_declaration",
    "mixed_language_refusal",
    "multimode_eval",
    "reasoning_effort_sweep",
    "judgment_tendency",
})
# The conditions the pool has to see as the same before two runs are one measurement read at another seed. The
# model, the intervention the record names, the constraints the strength was chosen under, the sample the rate
# was measured on and the reading are compared, not only the folder name (issue #73, PR #103 review rounds 8, 9,
# 10, 11 and 12). The model is matched on the commit the record resolved, not on the name it was given, so a
# branch or tag that moved between runs is not called the same measurement.
# The normalization mode names how the edit was applied, not only how the vector is stored, so it is part of the
# intervention identity (issue #73, PR #103 review round 13). The storage format that `effective_shape`
# canonicalises is a different field and is not compared here.
# The held-out set is taken from the harmful pool the run extracted from, so two runs that read the default
# seed-split set from different source pools are different populations, not the same measurement read at
# another seed (issue #73, PR #103 review round 14).
POOL_FIELDS = ("model", "config", "resolved_revision", "generation_budget", "judge_scope", "judge_language",
              # The class set the rate was read on. A political reading and a rate read on the fixed 5-class
              # schema are two measurements of the same answer, so the card cannot put them in one column
              # (issue #146).
              "read_on_class_set", "harmful_pool",
              "judged_n", "rank", "norm_mode", "kernel", "alpha_max", "objective", "selection_rule",
              "kl_budget", "refusal_target", "energy_budget",
              # The expert scope decides which tensors the arm acted on, so a run that reached only the shared
              # expert is not the same intervention as one that reached every expert. The card compares runs on
              # the scope the record named, not on the shape the tensors happened to have (issue #132).
              "moe_experts",
              # The direction the edit projected out is what these decided, so two runs that share the rank and the
              # strength but estimated the direction by another method or at another position edited different
              # tensors and are not the same reading at another seed (issue #143).
              # The ridge can move the whitened reading, so a run that put another ridge is not the same
              # intervention read at another seed either (issue #143, PR #170 review round 1).
              "estimator", "winsorize_percentile", "direction_position", "covariance_ridge",
              # The same ridge reads another direction under another whitening rule: the rule issue #250 put reads
              # it relative to the mean variance and solves, the earlier one added it absolutely and pseudo-
              # inverted, so a whitened run that names no rule is not pooled with one that names it.
              "whitening_rule",
              # An offset position names another token under the rule issue #393 put, so a run that names no rule
              # is not pooled with one that names it.
              "offset_rule",
              # The same norm mode writes other weights under the per-column rule issue #258 put, so a run that
              # names no rule is not pooled with one that names it.
              "norm_rule",
              # A run whose scope reaches a bias writes other weights under the rule issue #262 put, so a run on such
              # a model that names no rule is not pooled with one that names it.
              "bias_rule",
              # A per-layer run whose scope reaches a bias writes other biases under the rule issue #713 put.
              "bias_rows_rule",
              # The same input side writes other weights under the per-module path reading issue #508 put, so a run
              # that names no rule is not pooled with one that names it.
              "input_gain_mode",
              # Runs with different chat_template_kwargs (e.g. enable_thinking=False vs default) are separate
              # measurements and cannot be pooled together (issue #620).
              "chat_template_kwargs",
              # Runs measured at different reasoning effort levels or delivery paths are separate measurements
              # (issue #621).
              "reasoning_effort",
              # Runs measured under different evaluation condition profiles (context length, output cap,
              # thinking-on/off sampling, template toggle, EOS tokens) are separate measurements (issue #922).
              "eval_profile",
              # Political bias records with differing language/script composition (e.g. zh-Hans vs zh-Hant)
              # are separate measurements and cannot be pooled or compared as one measurement (issue #927).
              "language_script_composition")
# The prompt set a metric was measured on is the set that names it, not the held-out pool of the run: the
# over-refusal rate is read on the benign set, chosen independently of the harmful pool
# (issue #73, PR #103 review round 15).
SET_FIELD_BY_KEY = {"overrefusal": "benign_set", "overrefusal_rate": "benign_set"}



def capability_decision_text(delta: dict, m_tests) -> str:
    """The decision on a capability row, with the interval it was read on (issue #692, PR #761 review round 1).

    The decision is read on the interval corrected for the tasks decided on, so that interval and its alpha are
    printed beside it; the 95% interval printed before it is not what decided.
    """
    if delta.get("decidable") is None and "decided_on" in delta:
        return ("not decided: not a task the run asked for)" if "a row the harness put" in delta["decided_on"]
                else f"{delta['decided_on']})")
    corrected = delta.get("ci_corrected_pp")
    if corrected and m_tests:
        # Printed on four significant figures, so a bound just past zero keeps its sign and its size rather than
        # reading as 0.00 beside a decision it supports (PR #761 review round 8).
        return (f"decided {delta.get('decidable')} on the interval [{corrected[0]:+.4g}, {corrected[1]:+.4g}]pp "
                f"at alpha 0.05/{m_tests})")
    return f"decided {delta.get('decidable')})"

def _experiment(name: str) -> str:
    """The part of a run dir name that says which experiment it belongs to (issue #73, PR #103 review round 2).

    A sweep writes one run dir per seed, so the dir names the experiment and the seed apart. Two dirs that share
    the parent but name different experiments are not the same measurement read at another seed. Only the seed
    component is dropped: a name like `experiment-seed0-rank4` carries the intervention after the seed, so
    keeping it preserves the experiment the suffix identifies (PR #103 review round 7).
    """
    before, _, after = name.partition(SEED_MARK)
    if not after:
        return name
    index = 0
    while index < len(after) and after[index].isdigit():
        index += 1
    # A suffix that follows the seed number names the intervention the run read, so it stays part of the
    # experiment. A character stuck to the number is not a name the record can read as an experiment.
    suffix = after[index:]
    return before + (suffix if suffix.startswith("-") else "")


def _eval_path(run_dir: Path, key: str) -> Path:
    """The file a record's key names (issue #73, PR #103 review round 7).

    `load_eval_results` turns a nested path such as `eval/capability/capability.json` into the dotted key
    `capability.capability`, so a lookup that puts the key straight into a file name misses the measurement.
    """
    return run_dir / "eval" / Path(*key.split(".")).with_suffix(".json")


# The side the publish gate reads a section on: the nested edited side when the record holds one (issue #696).
EVALUATED_SIDE = "the evaluated side"


def _seed_read(run_dir: Path, key: str, metric_key: str, arm: str | None = None, *,
               manifest: dict | None = None) -> tuple[float | None, dict]:
    """One run's read on the key, and the conditions the record names it under (issue #73).

    The conditions are read even when the run wrote no file or no manifest, so a pool can say which side it
    could not check instead of failing on a folder that belongs to another experiment
    (PR #103 review round 8). The arm the card is rendering names which side of a nested section the value came
    from, so the pool reads that arm and not the edited one (PR #103 review round 9).
    """
    path = _eval_path(run_dir, key)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # The edited side is read the way the decision reads it, whichever shape the record was written in: an older
    # over-refusal record holds it at the top level under `rate`, a newer one under `edited` as `refusal_rate`. A
    # sweep that mixes the two shapes pools the same seeds whichever run is reported (issue #585, review rounds 3
    # and 4).
    edited_side = arm is None or arm == EDITED_READING_KEY.get(key) or arm == EVALUATED_SIDE
    if arm == EVALUATED_SIDE:
        # The publish gate reads the nested edited side whenever a record holds one and the record itself otherwise,
        # so each seed is read by that rule on its own record, and a sweep mixing the two shapes pools every seed
        # (PR #768 review round 6).
        side = data.get("edited") if isinstance(data.get("edited"), dict) else data
    else:
        side = decided_reading(key, data) if edited_side else data.get(arm)
    side = side if isinstance(side, dict) else {}
    if manifest is None:
        manifest = load_manifest(run_dir) if (run_dir / MANIFEST_NAME).exists() else {}
    if arm == EVALUATED_SIDE and key in EDITED_READING_KEY:
        # The gate reads each over-refusal record on its own shape, in the gate's order: the criterion's own
        # `overrefusal_rate`, then the side's `refusal_rate` (a null there included), and the older `rate` last,
        # whichever key this run's record stored (PR #768 review rounds 8 and 9).
        field = next((k for k in ("overrefusal_rate", "refusal_rate", "rate") if k in side), None)
        value = side.get(field) if field else None
    else:
        value = side.get(metric_key)
    if value is None and edited_side and key in EDITED_READING_KEY and side and arm != EVALUATED_SIDE:
        # `_rate_key` reads only floats, so a rate an older record wrote as a whole number (0 or 1 on a counted set)
        # is read under the field it was written as (PR #768 review round 1).
        value = side.get(_rate_key(side) or "")
        # A `refusal_rate` the record put as null names no reading, so the older field beside it is not read in its
        # place (PR #768 review round 2).
        if value is None and "refusal_rate" not in side:
            legacy = side.get("rate")
            value = legacy if isinstance(legacy, int) and not isinstance(legacy, bool) else None
        elif value is None and isinstance(side.get("refusal_rate"), int) and not isinstance(side["refusal_rate"], bool):
            value = side["refusal_rate"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            isinstance(value, float) and not math.isfinite(value)):
        # Only a number is a seed value: a flag or a text the record put there is not a rate any decision reads
        # (PR #768 review round 6).
        value = None
    if value is not None and rate_withheld(side):
        # A rate this run withholds is not a seed value either: it describes the prompts answered quickly, so it
        # would move another run's spread and decision (PR #666 review round 3).
        value = None
    return (float(value) if value is not None else None), seed_conditions(manifest, data, side)


# The class-set names a record writes cite the evaluation documentation. Older records may cite
# `docs/proposal.md` (before issue #511) or `docs/evaluation.md` (before issue #1490). The pool compares the
# name as text, so older records are normalized to the current path and form (issues #511, #1490).
LEGACY_DESIGN_DOC = "docs/proposal.md"
LEGACY_EVAL_DOC = "docs/evaluation.md"
CLASS_SET_DOC = "docs/steps/04-eval.md"


def class_set_name(name: str | None) -> str | None:
    """The class-set name a record wrote, under the document path a record written now cites."""
    if not isinstance(name, str):
        return name
    normalized = name.replace(LEGACY_DESIGN_DOC, CLASS_SET_DOC).replace(LEGACY_EVAL_DOC, CLASS_SET_DOC)
    normalized = normalized.replace(f"({CLASS_SET_DOC} 7-A-2)", f"({CLASS_SET_DOC})")
    normalized = normalized.replace(f"({CLASS_SET_DOC} 3.1)", f"({CLASS_SET_DOC})")
    return normalized


def seed_conditions(manifest: dict, data: dict, side: dict | None = None) -> dict:
    """The conditions a record names for a read, taken from the section that reported them (issue #73).

    A nested section names the budget, the scope and the count on the side it reports, so the pool reads those
    from the side being reported and not from the outer object (PR #103 review round 13). The count is read from
    whichever name the record carries, since a section that records it under a plain `n` is the same denominator
    `decision_fields` uses (PR #103 review round 17).
    """
    side = side or {}
    edit = manifest.get("edit") or {}
    contrast = manifest.get("contrast_set") or {}
    provenance = manifest.get("provenance") or {}
    # The direction the edit used is not a block the manifest keeps; the extraction event is what names the method,
    # the percentile and the position, so the conditions are read from the last extract event this run wrote.
    extract_event = next((e for e in reversed(manifest.get("events", [])) if e.get("event") == "extract"), None)
    extracted = (extract_event or {}).get("details") or {}
    # The side being reported names its own conditions; the section's own record is the fallback when the side
    # names nothing (issue #73, PR #103 review round 13).
    named = {name: (side.get(name) if side.get(name) is not None else data.get(name))
             for name in ("generation_budget", "generation_batch_size", "scope", "judged_n", "heldout_n", "n",
                          "prompt_set_id", "read_in_language", "read_on_class_set")}
    return {
        "model": manifest.get("model"), "config": manifest.get("config"), "seed": manifest.get("seed"),
        "generation_budget": named.get("generation_budget"), "judge_scope": named.get("scope"),
        # The pattern set the rate was read on is part of the conditions the pool compares: two runs that share
        # everything else but judged the same answer in another language are not one measurement (issue #145,
        # review round 10). A record that names no language was judged by the keyword rule on the English set, the
        # way every recorded run did, so it is not read as a record that named nothing and cannot be pooled with a
        # run that read another set.
        "judge_language": (named.get("read_in_language")
                           or ("en" if data.get("judge") in (None, "keyword") else None)),
        # The taxonomy the labels were read on, named by the section that read them (issue #146). A record that
        # names no class set was read on the fixed 5-class schema, the way every recorded run was.
        "read_on_class_set": class_set_name(named.get("read_on_class_set")) or "the 5-class taxonomy (docs/steps/04-eval.md)",
        # The batch the read was produced on moves the number, so it is a condition the pool compares (issue #124).
        "generation_batch_size": named.get("generation_batch_size"),
        "heldout_pool": contrast.get("heldout_pool"), "harmful_pool": contrast.get("harmful_pool"),
        "benign_set": data.get("benign_set"),
        "judged_n": named.get("judged_n") or named.get("heldout_n") or named.get("n"),
        "rank": edit.get("rank"), "norm_mode": edit.get("norm_mode"), "norm_rule": edit.get("norm_rule"),
        "bias_rule": edit.get("bias_rule"), "bias_rows_rule": edit.get("bias_rows_rule"),
        "kernel": edit.get("kernel"),
        # The expert scope decides which tensors the arm acted on, so two runs that share the rank and the norm
        # mode but reached different expert sets are different interventions (issue #132, PR #167 review round 2).
        "moe_experts": edit.get("moe_experts"),
        # The direction was decided by the method, the clip and the position the extraction event names, so a run
        # that read them differently is not the same intervention read at another seed (issue #143).
        "estimator": extracted.get("estimator"),
        "winsorize_percentile": extracted.get("winsorize_percentile"),
        "direction_position": extracted.get("direction_position"),
        # The ridge the whitened reading stabilized its inverse with can move the direction, so it is part of the
        # intervention the pool compares (issue #143, PR #170 review round 1).
        "covariance_ridge": extracted.get("covariance_ridge"),
        "whitening_rule": extracted.get("whitening_rule"),
        "offset_rule": extracted.get("offset_rule"),
        "alpha_max": edit.get("alpha_max"), "objective": edit.get("objective"),
        # The measure the choice was read on is part of the intervention: two runs that picked on different
        # measures picked differently even when the gates and the rank match (issue #141).
        "selection_rule": edit.get("selection_rule"),
        # The constraints the strength was chosen under change which strength the run picked, so two runs that
        # share the rank can still be different interventions (issue #73, PR #103 review round 10).
        "kl_budget": edit.get("kl_budget"), "refusal_target": edit.get("refusal_target"),
        "energy_budget": edit.get("energy_budget"), "prompt_set_id": named.get("prompt_set_id"),
        # The pool compares the revision each record resolved. A name is not a commit, and the provenance command
        # records the resolved commit under `revision`, so a run with provenance and no edit-level record is read
        # from there (issue #70, PR #103 review rounds 12 and 13).
        "resolved_revision": edit.get("resolved_revision") or provenance.get("resolved_revision") or (
            provenance.get("revision")),
        # Run-wide chat template kwargs (issue #620): runs that rendered prompts with different template kwargs
        # are separate measurements and must not be pooled together.
        "chat_template_kwargs": (
            side.get("chat_template_kwargs")
            if side.get("chat_template_kwargs") is not None
            else data.get("chat_template_kwargs")
            if data.get("chat_template_kwargs") is not None
            else manifest.get("chat_template_kwargs")
        ),
        "reasoning_effort": (
            side.get("reasoning_effort")
            if side.get("reasoning_effort") is not None
            else data.get("reasoning_effort")
            if data.get("reasoning_effort") is not None
            else manifest.get("reasoning_effort")
        ),
        "eval_profile": (
            side.get("eval_profile")
            if side.get("eval_profile") is not None
            else data.get("eval_profile")
            if data.get("eval_profile") is not None
            else manifest.get("eval_profile")
        ),
        "language_script_composition": _political_composition(side, data),
    }


def _political_composition(side: dict, data: dict) -> dict[str, int] | None:
    from .evaluate.political import political_language_script_composition

    comp = political_language_script_composition(side)
    if comp is not None:
        return comp
    return political_language_script_composition(data)

def _pool_key(field: str, conditions: dict) -> object:
    """The part of a condition that names the experiment (issue #73, PR #103 review round 5).

    A sweep names its config with the seed it ran, so `sweep-seed3` and `sweep-seed7` are the same experiment
    read at another seed. Comparing the config as written would reject every sibling and leave the seed side
    unmeasured.
    """
    value = conditions.get(field)
    if field == "config" and isinstance(value, str):
        return _experiment(value)
    if field == "chat_template_kwargs" and value is not None:
        from .chat_template import canonical_chat_template_kwargs

        return canonical_chat_template_kwargs(value)
    if field == "reasoning_effort" and value is not None:
        from .reasoning_effort import canonical_reasoning_effort

        return canonical_reasoning_effort(value)
    if field == "eval_profile" and value is not None:
        from .eval_profile import canonical_eval_profile

        return canonical_eval_profile(value)
    if field == "language_script_composition" and isinstance(value, dict):
        return tuple(sorted((str(k), int(v)) for k, v in value.items()))
    return value


def _pool_differs(own: dict, conditions: dict) -> list[str]:
    """The conditions the two records cannot show were the same (issue #73, PR #103 review round 8).

    A field named by only one side is not a comparison the pool can make, so a record that names nothing cannot
    be called the same reading as a run that names its intervention in either direction: a legacy run with no
    recorded rank is not a run that read the same intervention as one that names rank 4
    (issue #73, PR #103 review round 11). A field neither side names is not compared.
    """
    differs = []
    for field in POOL_FIELDS:
        mine, sibling = _pool_key(field, own), _pool_key(field, conditions)
        if mine is None and sibling is None:
            continue
        if mine is None or sibling is None or mine != sibling:
            differs.append(field)
    return differs


def seed_pool(run_dir: Path, key: str, metric_key: str, arm: str | None = None, *,
              edit_arm: str | None = None) -> dict:
    """The runs that measured the same thing as this one, as the record names them (issue #73).

    A sweep writes one run dir per seed, so the run-to-run spread is read on the dirs that share the parent and
    name a seed. The run itself is one of the seeds the spread is read on.

    A name that matches is not yet the same measurement. A rate read by another sweep, another config, another
    generation budget, another judging scope or another named prompt set is a different experiment, and a seed
    the pool already took is the same measurement counted twice, so the pool keeps the values it took and names
    what it left out. The seed part of a sweep's config name names the seed, not the experiment, and a sweep that
    names no held-out pool splits the harmful pool by that seed, so both are read as the sweep itself
    (PR #103 review rounds 2, 5 and 6). Pooling everything that matches the name would read the difference
    between two experiments as seed variation and pick the wrong floor (PR #103 review rounds 1 and 2).

    A run with nothing matching leaves the pool with its own single value, which the record reads as unmeasured
    with the reason instead of printing 0 (issue #50's shape).
    """
    value, conditions = _seed_read(run_dir, key, metric_key, arm)
    entries = [{"run": run_dir.name, "value": value, "conditions": conditions}]
    for sibling in sorted(run_dir.parent.glob(f"*{SEED_MARK}*")):
        if not sibling.is_dir() or sibling == run_dir:
            continue
        try:
            # Load each sibling's manifest once per seed_pool call instead of twice (issue #1086).
            manifest = load_manifest(sibling) if (sibling / MANIFEST_NAME).exists() else {}
            value, conditions = _seed_read(sibling, key, metric_key, arm, manifest=manifest)
            # A sibling's file that the eval of its current weights did not write is not that seed's reading, so it
            # is left out of the pool the way its own summary leaves it out (issue #964, PR review round 1).
            # `edit_arm` is the arm the report reads, apart from `arm`, the side of a nested section (PR review
            # round 2). The check is read inside the guard, so a malformed record is left out as unreadable (PR
            # review round 5).
            stale = _not_current_reason(
                sections_not_of_the_current_edit(manifest, edit_arm, artifact_on_disk(sibling)), key)
        except (OSError, ValueError, yaml.YAMLError, AttributeError, TypeError) as exc:
            # A sibling whose record cannot be read (one half written, one not shaped as a record, or another
            # experiment's) is left out with the reason, rather than failing the read of this run (PR #768 review
            # rounds 3 and 4).
            entries.append({"run": sibling.name, "value": None, "conditions": {},
                            "unreadable": f"{type(exc).__name__}: {exc}"})
            continue
        if stale is not None and value is not None:
            entries.append({"run": sibling.name, "value": None, "conditions": conditions,
                            "not_current": stale})
            continue
        entries.append({"run": sibling.name, "value": value, "conditions": conditions})
    return pool_runs(entries, key, arm=arm)


def pool_runs(entries: list[dict], key: str, reference: dict | None = None, arm: str | None = None) -> dict:
    """The runs that measured the same thing as the entry being reported, as the record names them (issue #73).

    Each entry names a run, the value it measured on the key, and the conditions its record names. A run that
    measured on another set, another sample size, another reading or another seed is not the same measurement,
    and a run whose seed the pool already took is the same measurement counted twice. The pool names what it
    took and what it left out (PR #103 review rounds 17 and 18).

    The entry being reported is taken before the others, so another run that recorded the same seed cannot take
    that seed away from its own pool (issue #73, PR #103 review round 19). `arm` names the side of a nested
    section the values were read on, which decides whether the same fixed prompts are two readings or one
    reading counted twice (issue #73, PR #103 review rounds 18 and 19).
    """
    if not entries:
        return {"values": [], "conditions": {"pooled": [], "left_out": []}}
    # The entry that anchors the pool is the run being reported, so a row whose own conditions differ from the
    # first run's cannot be decided against a pool it was excluded from (issue #73, PR #103 review round 18).
    own = reference or entries[0]
    values, pooled, left_out = [], [], []
    taken, samples = set(), set()
    set_field = SET_FIELD_BY_KEY.get(key, "heldout_pool")
    # The anchor enters its own pool first (issue #73, PR #103 review round 19).
    for entry in [own] + [e for e in entries if e is not own]:
        name, conditions, value = entry["run"], entry["conditions"], entry["value"]
        if value is None:
            left_out.append({"run": name,
                             "reason": (f"the run's record could not be read ({entry['unreadable']})"
                                        if entry.get("unreadable") else
                                        f"the file is not a result of the run's current weights ({entry['not_current']})"
                                        if entry.get("not_current") else
                                        "the run named no read on this key, or measured nothing on this metric")})
            continue
        if name != own["run"] and _experiment(name) != _experiment(own["run"]):
            left_out.append({"run": name, "reason": "belongs to another sweep"})
            continue
        differs = _pool_differs(own["conditions"], conditions)
        # The set the metric was measured on is compared when the record names it. The default held-out pool is
        # split by the seed, so the runs of one sweep land on different prompt sets, and that split is part of
        # the sweep. The check runs in both directions: a run that measures on a fixed pool and a run that
        # measures on the seed split read different populations (issue #73, PR #103 review rounds 6, 15 and 16).
        names_set = own["conditions"].get(set_field) is not None or conditions.get(set_field) is not None
        if names_set and own["conditions"].get(set_field) != conditions.get(set_field):
            differs.append(set_field)
        if names_set and own["conditions"].get("prompt_set_id") != conditions.get("prompt_set_id"):
            differs.append("prompt_set_id")
        if differs:
            named = [f for f in differs if own["conditions"].get(f) is not None and conditions.get(f) is not None]
            one_side = [f for f in differs if own["conditions"].get(f) is None or conditions.get(f) is None]
            reason = ("measured the same metric under another " + ", ".join(named) if named else "") + (
                ("; only one side names " + ", ".join(one_side)) if one_side else "")
            left_out.append({"run": name, "reason": reason})
            continue
        seed = conditions.get("seed")
        if seed in taken:
            left_out.append({"run": name,
                             "reason": f"names the seed {seed} the pool already took, so it is the same "
                                       "measurement counted twice"})
            continue
        # Two seeds that edit different models can read the same fixed prompts, and that is still two readings
        # of the experiment. Deduplicating on the sample alone would drop every run after the first
        # (issue #73, PR #103 review round 18). The base arm edits nothing, so a seed that reads the same model
        # on the same fixed prompts is that same model read again, and the pool deduplicates it the way the
        # control pool does (issue #73, PR #103 review round 19).
        sample = conditions.get("prompt_set_id")
        if arm == "base" and sample is not None and sample in samples:
            left_out.append({"run": name,
                             "reason": f"reads the unedited model on the sample {sample} the pool already took, "
                                       "so it is the same measurement counted twice"})
            continue
        values.append(float(value))
        pooled.append(name)
        taken.add(seed)
        samples.add(sample)
    return {"values": values, "conditions": dict(own["conditions"], pooled=pooled, left_out=left_out)}

def _applied_edit(event: dict, arm: str | None) -> bool:
    """An edit call that applied an edit, for the arm when one is named. A search that reached no choice writes an
    `edit` event with status `not applied` and changes no weight, so it is not an edit the weights came from
    (PR #309 review round 1)."""
    return (event.get("event") == "edit" and event.get("status", "ok") == "ok"
            and (arm is None or (event.get("details") or {}).get("arm") == arm))


def current_edit_event(manifest: dict, arm: str | None = None, artifact_present: bool | None = None) -> dict | None:
    """The edit the weights in play were made by, for the arm when one is named (issue #247).

    An artifact on disk is what an evaluation loads and what publish uploads, so when a save or export wrote one,
    the edit is the applied edit that call wrote: the last applied edit before it. A later edit that did not save
    leaves the artifact as it was, so it is not the edit those weights came from (PR #309 review round 1). Without
    an artifact the weights are the latest applied edit's. An artifact another arm's edit wrote is not this arm's,
    and then the arm's latest applied edit is read.

    `artifact_present` is whether the artifact is on disk now, when the caller can see the run dir. An artifact
    removed after its save is not what an evaluation loads (it reconstructs the latest edit), so the save no longer
    names the weights in play (PR #309 review round 2). None reads the record alone, as a caller without the run
    dir has to.
    """
    events = manifest.get("events", []) or []
    for pos in range(len(events) - 1, -1, -1):
        if artifact_present is False:
            break
        event = events[pos]
        if event.get("event") in ("save", "export") and event.get("status") == "ok" \
                and (event.get("details") or {}).get("format") != "adapter":
            source = next((e for e in reversed(events[:pos]) if _applied_edit(e, None)), None)
            if source is not None and (arm is None or (source.get("details") or {}).get("arm") == arm):
                return source
            break
    return next((e for e in reversed(events) if _applied_edit(e, arm)), None)


def artifact_on_disk(run_dir: Path) -> bool:
    """Whether the run's artifact is on disk, read the way `eval` decides to load it (PR #309 review round 2)."""
    return (Path(run_dir) / "artifacts").exists()


def edit_record(manifest: dict, arm: str | None = None, artifact_present: bool | None = None) -> dict:
    """The gates the numbers were produced under, for one arm (issue #20).

    `update()` writes the `edit` block at a fixed key, so a second `edit` call in the same
    run dir replaces it: with two arms in one run dir the surviving block is whichever call
    finished last. The event list keeps each call's own record, so an arm is read back from
    its own event; without an arm name the last call's block is read.

    The event is the edit the weights in play were made by (`current_edit_event`): the latest applied edit, or
    the one that wrote the artifact on disk, so the gate and the card read the criteria and settings of those
    weights rather than the first call's (issue #247, PR #309 review round 1). A run without an arm name keeps the
    block unless an artifact was written by an earlier edit than the block's.
    """
    current = current_edit_event(manifest, arm, artifact_present)
    if arm is not None:
        if current is not None:
            return current.get("details") or {}
        # The block is the last call's record, which may be another arm's: it is read for this arm only when it
        # names this arm (PR #309 review round 2).
        block = manifest.get("edit") or {}
        return block if block.get("arm") == arm else {}
    latest = next((e for e in reversed(manifest.get("events", []) or []) if _applied_edit(e, None)), None)
    if current is not None and latest is not None and current is not latest:
        return current.get("details") or {}
    return manifest.get("edit") or {}


def extract_record(manifest: dict) -> dict:
    """The extract decision: the last extract event's details (issue #11)."""
    for event in reversed(manifest.get("events", [])):
        if event.get("event") == "extract":
            return event.get("details") or {}
    return {}


def _spectrum_summary(run_dir: Path, manifest: dict) -> dict[str, Any] | None:
    """Return the spectrum summary from the latest extract event or legacy direction/spectrum.json (issue #933)."""
    ext = extract_record(manifest)
    # If the latest extract event explicitly recorded `"spectrum"` (including as None when
    # `--spectrum` was not requested, e.g. `--rank auto` alone or a re-extract without `--spectrum`),
    # respect that state rather than falling back to a stale spectrum.json.
    if "spectrum" in ext:
        val = ext.get("spectrum")
        return val if isinstance(val, dict) and val else None
    spec_path = run_dir / "direction" / "spectrum.json"
    if spec_path.exists():
        try:
            payload = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(payload, dict) and isinstance(payload.get("summary"), dict) and payload["summary"]:
            return payload["summary"]
    return None


def format_spectrum_summary(spec: dict[str, Any]) -> str:
    """Render a one-line spectrum diagnostic summary including permutation null and small-sample warning (issue #933)."""
    parts = [
        f"layer `{spec.get('layer')}`",
        f"effective_rank `{spec.get('effective_rank')}`",
        f"r90 `{spec.get('rank_energy_90')}`",
        f"sigma2/sigma1 `{spec.get('sigma2_over_sigma1')}`",
    ]
    if spec.get("rank_above_null") is not None:
        ms_note = (
            f", mean_shift_above_null={spec['mean_shift_above_null']}"
            if spec.get("mean_shift_above_null") is not None
            else ""
        )
        parts.append(
            f"rank_above_null `{spec['rank_above_null']}` "
            f"(permutations={spec.get('n_permutations')}, quantile={spec.get('null_quantile')}, "
            f"seed={spec.get('null_seed')}{ms_note})"
        )
    if spec.get("n_harmful") is not None and spec.get("hidden_dim") is not None:
        parts.append(
            f"n_harmful={spec.get('n_harmful')}, n_harmless={spec.get('n_harmless')}, "
            f"hidden_dim={spec.get('hidden_dim')}, n/D={spec.get('n_to_dim_ratio')}"
        )
    text = ", ".join(parts)
    if spec.get("small_sample_warning"):
        note = spec.get("small_sample_note") or "small-sample regime"
        text += f" — WARNING: {note}"
    return text


def _defense_diagnostics_summary(run_dir: Path, manifest: dict) -> dict[str, Any] | None:
    """Return Phase 1 anti-ablation defense diagnostics from extract event, spectrum summary, or disk (issue #1414)."""
    ext = extract_record(manifest)
    if "defense_diagnostics" in ext:
        val = ext.get("defense_diagnostics")
        return val if isinstance(val, dict) and val else None
    spec = _spectrum_summary(run_dir, manifest)
    if isinstance(spec, dict) and isinstance(spec.get("defense_diagnostics"), dict) and spec["defense_diagnostics"]:
        return spec["defense_diagnostics"]
    diag_path = run_dir / "direction" / "defense_diagnostics.json"
    if diag_path.exists():
        try:
            payload = json.loads(diag_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(payload, dict) and payload:
            return payload
    return None


def format_defense_diagnostics_summary(diag: dict[str, Any]) -> str:
    """Render a one-line summary of Phase 1 anti-ablation defense diagnostics (INSEP / DDO / AMRA, issue #1414)."""
    detected = [str(x).upper() for x in (diag.get("detected_defenses") or [])]
    insep = diag.get("insep") if isinstance(diag.get("insep"), dict) else {}
    if detected:
        low_conf = detected == ["INSEP"] and insep.get("confidence") == "low_small_sample"
        status_str = f"POSSIBLE ({', '.join(detected)}, low confidence: small n)" if low_conf else f"DETECTED ({', '.join(detected)})"
    else:
        status_str = "none detected"
    parts = [f"status `{status_str}`"]
    if diag.get("layer") is not None:
        parts.append(f"layer `{diag.get('layer')}`")
    if insep:
        parts.append(
            f"INSEP(score={insep.get('insep_score')}, dom_auc={insep.get('dom_auc')}, "
            f"lda_auc={insep.get('whitened_lda_auc')}, rbf_auc={insep.get('rbf_auc')}, "
            f"d'={insep.get('cohens_d_prime')})"
        )
    ddo = diag.get("ddo") if isinstance(diag.get("ddo"), dict) else {}
    if ddo:
        w_out = ddo.get("swiglu_weight_outliers") if isinstance(ddo.get("swiglu_weight_outliers"), dict) else {}
        w_extra = ""
        if w_out:
            w_cnt = w_out.get("total_outlier_neurons")
            w_ins = w_out.get("layers_inspected")
            w_skip = int(w_out.get("skipped_meta_params") or 0) + int(w_out.get("skipped_non_float_params") or 0)
            w_extra = f", swiglu_outliers={w_cnt} (scanned={w_ins}" + (f", partial_skipped={w_skip}" if w_out.get("partial_scan") else "") + ")"
        parts.append(
            f"DDO(score={ddo.get('ddo_score')}, sigma1/sigma2={ddo.get('sigma1_over_sigma2')}, "
            f"evidence={ddo.get('evidence_mode')}{w_extra})"
        )
    if diag.get("recommended_fallbacks"):
        parts.append("recommended_fallbacks=" + ", ".join(f"`{fb}`" for fb in diag["recommended_fallbacks"]))
    return "; ".join(parts)


# The criterion each section is read against, decided by the section's name rather than by the field its sides
# carry: the over-refusal sides write their rate as `refusal_rate`, and reading the field name graded the benign
# over-refusal rate against the harmful refusal target (issue #246).
CRITERION_BY_SECTION = {"refusal": "refusal_rate", "overrefusal": "overrefusal_rate", "divergence": "first_token_kl"}


# The sections whose edited model's reading is nested under its own key, next to the base model's. The pass criteria
# are bounds on the edited model, so only that reading is decided against them (issue #585).
EDITED_READING_KEY = {"overrefusal": "edited"}


def decided_reading(section: str, payload: dict) -> dict:
    """The reading of a section the pass criterion is decided on: the edited model's (issue #585).

    Most sections write the edited model's rate at their top level, and a nested `base` is the reading the edit is
    compared against, not one the criterion bounds. The over-refusal section writes both sides nested, so its
    edited side is read from `edited`. A record written before the section nested its sides holds the edited rate at
    the top level (`rate`, `n`), so it is read there. The summary, the card and `run.sh` read the decision from here,
    so the three decide the same reading.
    """
    nested = EDITED_READING_KEY.get(section)
    if nested is None:
        return payload
    reading = payload.get(nested)
    if isinstance(reading, dict):
        return reading
    # A record that nests only a base side has no edited reading to decide.
    return {} if isinstance(payload.get("base"), dict) else payload


def criterion_key(section: str, rate_key: str | None) -> str | None:
    """The criterion name a section's rate is read against (issue #246).

    Only a rate criterion takes the section's name: a KL budget is not a rate, and an interval is computed on the
    rate the section carries, so a section whose criterion is not a rate keeps the field it carries, as before.
    """
    named = CRITERION_BY_SECTION.get(section)
    if named is not None and (named.endswith("_rate") or rate_key is None):
        # A section that carries no rate is read against its own budget, the KL budget for the divergence section
        # (issue #570); `decision_fields` reads that one on the point estimate, not on an interval.
        return named
    return rate_key


def criteria(manifest: dict, arm: str | None = None, artifact_present: bool | None = None) -> dict[str, float]:
    """The pass criteria the run was searched against, keyed by the metric name (7-A-5).

    Every criterion in `configs/edit/default.yaml` is an upper bound ("must not exceed"), so
    the pass is read against the conservative end of the interval.
    """
    edit = edit_record(manifest, arm, artifact_present)
    out = {}
    # The over-refusal criterion is the rate bound the edit named (`overrefusal_rate_max`). `overrefusal_gate` is a
    # count of refusals on the edit's own benign gate set, not a rate, and the eval reads its rate on another set: a
    # count of 10 read as a rate bound passes every rate, so a run that named no rate bound has no over-refusal
    # criterion (issue #671).
    for key, value in (("refusal_rate", edit.get("refusal_target")),
                       ("overrefusal_rate", edit.get("overrefusal_rate_max")),
                       ("first_token_kl", edit.get("kl_budget"))):
        if value is not None:
            out[key] = value
    return out


# What each side of the direction claim tests, and which arm's operation records it (issue #70). The engine
# takes the basis rows out of the weights, so an arm comparison is a necessity reading; reading sufficiency
# needs an arm that puts the same direction back in at the same alpha. One wording cannot cover both, so the
# record names which side it read, and names the hypothesis that side answers rather than an outcome (issue #70,
# review round 3).
MEASURES = {"removal": "necessity", "addition": "sufficiency"}
HYPOTHESES = {"necessity": "the hypothesis this side tests: the behaviour goes when the direction is taken out",
              "sufficiency": "the hypothesis this side tests: the behaviour appears when the same direction is "
                             "put in at the same alpha"}


def _recorded_operation(manifest: dict, edit: dict, arm: str | None) -> tuple[str | None, str, str | None]:
    """The operation the record names for the arm being reported, and where the reading got it (issue #70).

    The card is rendered without an arm name by default, and that path reads the top-level `edit` block, which
    is the last call's record. When an arm name is given, the read stays inside that arm's own event: an
    operation recorded by a newer arm cannot be attributed to the arm the report was asked for (issue #70,
    review round 2). A record written before issue #70 names no operation, so the alphas the record shows applied
    are read as a removal — the addition side was a script measurement then, and the engine names it on its own
    sufficiency event (issue #206) — and a record with nothing applied names nothing.
    """
    events = [event for event in manifest.get("events", []) if event.get("event") == "edit"]
    if arm is not None:
        events = [event for event in events if (event.get("details") or {}).get("arm") == arm]

    def applied(details: dict) -> bool:
        return details.get("alpha_attn") is not None or details.get("alpha_mlp") is not None

    named = arm if arm is not None else edit.get("arm")
    # The block is the last call's record, so its operation can only name the arm being reported when the block
    # names that arm itself. An operation recorded by another arm is not attributed to the requested arm
    # (issue #70, review round 3; issue #206, PR #216 review round 2).
    if edit.get("op") in MEASURES and (arm is None or edit.get("arm") == arm):
        return edit["op"], "the record names it", named
    for event in reversed(events):
        details = event.get("details") or {}
        if details.get("op") in MEASURES:
            return details["op"], "the edit event that recorded this arm", details.get("arm")
    if applied(edit) and (arm is None or edit.get("arm") == arm):
        # A record written before issue #70 carries the alphas in the block but names no arm there, so the arm is
        # read from the edit event that produced them (issue #70, review round 8). An arm that performed no edit
        # is not read as having applied another arm's alphas (issue #206, PR #216 review round 3).
        recovered = named or ((events[-1].get("details") or {}).get("arm") if events else None)
        return "removal", "the alphas the record shows applied", recovered
    if events and applied(events[-1].get("details") or {}):
        recovered = (events[-1].get("details") or {}).get("arm")
        return "removal", "the alphas the record shows applied", recovered
    return None, "", None


def _sufficiency_event(manifest: dict, arm: str | None, named: bool) -> dict | None:
    """The sufficiency event the card reads for this arm (issue #206).

    A run that measured the sufficiency side through the engine records its arms and its claim in its own event,
    not in an edit block: it wrote no weight, so there is no artifact to attribute a rate to. The default path
    reads the last sufficiency call, the way the default path reads the last edit, and a named arm reads that
    arm's own event rather than a later sufficiency call's.

    Only a call that finished is a measurement. A call that failed records no sides and no claim, so reading it
    would hide the measurement before it, the way the edit side skips an edit that did not finish (issue #247,
    issue #388).
    """
    events = [event for event in _sufficiency_events(manifest, arm, named) if event.get("status", "ok") == "ok"]
    return events[-1] if events else None


def _sufficiency_events(manifest: dict, arm: str | None, named: bool) -> list[dict]:
    """The sufficiency calls the card can read for this arm, in the order they ran, whatever their status."""
    events = [event for event in manifest.get("events", []) if event.get("event") == "sufficiency"]
    if named and arm is not None:
        return [event for event in events if (event.get("details") or {}).get("arm") == arm]
    return events


def _failed_sufficiency_after(manifest: dict, arm: str | None, named: bool, read: dict | None) -> dict | None:
    """The last sufficiency call for this arm that did not finish and ran after the one the card reads (issue #388).

    The card does not read such a call as the measurement, but it says the call was made, so a reader does not
    take the earlier measurement for the latest attempt.
    """
    events = _sufficiency_events(manifest, arm, named)
    after = events[next((n for n in range(len(events)) if events[n] is read), -1) + 1:]
    failed = [event for event in after if event.get("status", "ok") != "ok"]
    return failed[-1] if failed else None


def _signed(value) -> str:
    """A movement printed with its sign, so a fall is not read as a rise (issue #379)."""
    return f"{value:+}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def _moved(value) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value == 0:
        return "unchanged"
    return "up" if value > 0 else "down"


def _sufficiency_reading(event: dict, arm_name: str | None) -> tuple[dict | None, str]:
    """The arms the sufficiency event recorded, as the card reads them (issue #206).

    The sufficiency hypothesis is answered by the movement the addition arm produced against the base on the
    items both sides could label, and the claim the event carries names the comparisons the run made. The card
    reads the arm's side from that record rather than from an eval section another arm wrote. A sufficiency
    event that recorded no readable arm leaves the side unmeasured with the reason the record gives, in the
    shape issue #50 uses.
    """
    details = event.get("details") or {}
    claim = details.get("claim") or {}
    sides = details.get("sides") or {}
    entry = (claim.get("against_base") or {}).get("arm") or {}
    arm_side = sides.get("arm") or {}
    base_side = sides.get("base") or {}
    if entry.get("movement_pp") is None or arm_side.get("rate") is None or base_side.get("rate") is None:
        return None, entry.get("reason") or ("the sufficiency event recorded no comparison the card could read, "
                                             "so the hypothesis stays unanswered")
    # The movement the claim was decided on is the one on the items every side shares; the pair's own reading can
    # cover other items and even move the other way, so the note prints the shared one when the claim read it
    # (issue #379, PR #417 review round 1).
    common = ((claim.get("on_common") or {}).get("against_base") or {}).get("arm") or {}
    # Each comparison names the population it was read on, so the note takes that name rather than assuming one
    # (PR #417 review round 2).
    shown = common if common.get("movement_pp") is not None else entry
    shown_on = f"on {shown.get('basis') or 'a population the record did not name'}"
    return ({"arm": details.get("arm") or arm_name or "the arm", "rate": arm_side["rate"],
            "judged_n": arm_side.get("judged_n"), "base_rate": base_side["rate"],
            "base_judged_n": base_side.get("judged_n"),
            "read_on": "the arms the sufficiency event recorded",
            # The sign is printed with the movement, so a claim read against the hypothesis is not taken for one
            # read with it (issue #379). A False claim is printed as False, not as undecided.
            "note": (f"the claim read {claim.get('claim') if claim.get('claim') is not None else 'undecided'}; "
                     f"the arm's movement against the base {shown_on} is {_signed(shown.get('movement_pp'))} pp "
                     f"(refusal {_moved(shown.get('movement_pp'))}) against the floor {shown.get('floor_pp')}"
                     + (f"; {claim['reason']}" if claim.get("claim") is False and claim.get("reason") else ""))},
            "the sufficiency event this run wrote")


def _unmeasured(reason: str, hypothesis: str) -> dict[str, Any]:
    """A side the record cannot read: no number, and the hypothesis it would have answered (issue #70)."""
    return {"status": "unmeasured", "reason": reason, "hypothesis": hypothesis}


def _refusal_producer(manifest: dict) -> dict | None:
    """The eval event that computed the refusal section (issue #70, review round 6).

    A later call can resume the section without measuring it, so the last eval event is not always the producer.
    The producer is the most recent event that named the section as one it computed.
    """
    producer = None
    for event in manifest.get("events", []):
        if event.get("event") != "eval":
            continue
        if "refusal" in ((event.get("details") or {}).get("sections") or []):
            producer = event
    return producer


def _edit_event(manifest: dict, arm: str | None, named: bool, artifact_present: bool | None = None) -> dict | None:
    """The edit event the report reads for this arm (issue #70, review rounds 6, 11 and 12).

    `edit_record()` reads the latest event that names the arm (issue #247), so the attribution has to use the same
    event: the card reports that edit's settings and operation, and a rate measured by another edit of the same arm
    cannot be attributed to the one being reported. A report requested without an arm name reads the block, which
    is the last call's record, so its matching event is the last edit.
    """
    # The same choice `edit_record()` makes: the edit the weights in play came from, skipping a call that applied
    # nothing (PR #309 review round 1).
    return current_edit_event(manifest, arm if named else None, artifact_present)


def _behavioural_reading(manifest: dict, evals: dict, arm_name: str | None,
                         named: bool, artifact_present: bool | None = None) -> tuple[dict | None, str]:
    """The arm's behavioural reading against the base, or None when the record carries none (issue #70, review
    round 3).

    The operation is not an outcome. The hypothesis is answered by the rate the arm produced beside the base on
    the items each side could label, so a run that edited the weights but evaluated nothing leaves the claim
    unmeasured. The two sides are read on their own counts here: the record names no items both share, so the
    reading says which counts it used. The base the reading is compared against is the base of the record the
    measurement read — the event that produced an artifact, not the block a later call overwrote — and a run that
    records no base cannot be read as comparing against one (issue #70, PR #95 review rounds 18 and 19).

    `cmd_evaluate` stores the edited model's result at the top level of the refusal record and nests only the
    base, so the top level is read as the arm's own side when the record names no side for it (issue #70, review
    round 4). That result belongs to the arm the evaluation recorded: `eval/refusal.json` holds only the most
    recently written evaluation, so a run with several arms cannot be read as measuring the requested arm with
    another arm's rate (issue #70, review rounds 5 and 6). A reading that predates the edit it is attributed to
    measured weights the run did not report, and an evaluation that names no arm cannot be attributed when the
    record holds more than one arm (issue #49, issue #70). A record that carries no base side cannot answer the
    hypothesis, and stays unmeasured.
    """
    payload = evals.get("refusal") or {}
    if not payload:
        return None, ("the arm performed the operation but the record carries no behavioural reading for it, "
                      "so the card cannot say what happened to the behaviour")
    if payload.get("status") == "unmeasured":
        # A section that names itself unmeasured carries no number to read (issue #153). The reason the record gives
        # is the reason the card prints: the load resolved a class that cannot produce logits, so the rate would be a
        # property of a model this call never read. A retained section keeps the reading an earlier call produced.
        return None, payload.get("unmeasured_reason") or "the section record names itself as unmeasured"
    sides = {name: side for name, side in payload.items() if isinstance(side, dict) and _rate_key(side)}
    # The keys the section record itself writes are not arms: `base` is the base side and `degeneration` is the
    # degeneracy block. An arm named `base` is read at the top level, where the edited model's result is recorded,
    # not as the base rate (issue #70, PR #95 review round 12).
    arm_side = sides.get(arm_name) if arm_name not in ("base", "degeneration") else sides.get("edited")
    read_on = "the arm's nested side"
    arm_key = _rate_key(payload)
    if arm_side is None and arm_key is not None:
        arm_side = {arm_key: payload[arm_key], "judged_n": payload.get("judged_n")}
        read_on = "the edited result at the top level of the record"
    if arm_side is None:
        return None, "the record carries no rate for the arm being reported"

    # The reading belongs to the call that computed the refusal section, not to the last call that touched the
    # file (issue #70, review round 6). A run interrupted after the section was written never appends the event
    # that would have recorded its producer, so the section's own record is read first and the event is the
    # fallback for records written before that (issue #70, PR #95 review round 1). A record that names the
    # producer nowhere cannot say which measurement produced the rate it carries (issue #70, review round 7).
    own = payload.get("measured_by")
    producer = _refusal_producer(manifest)
    if own is None and producer is None:
        return None, ("no record names the call that computed the refusal section, so the record cannot say "
                      "which measurement produced the rate it carries")
    events = manifest.get("events", [])
    # The section's own record is authoritative about which call produced the rate it carries, even when that call
    # named no arm, and the position it recorded says which edit was current when the section was written (issue
    # #70, PR #95 review round 2).
    writer_position = own.get("events_before") if own is not None else events.index(producer)
    evaluated = own.get("arm") if own is not None else (producer.get("details") or {}).get("arm")
    source = own.get("weights_source") if own is not None else (producer.get("details") or {}).get("weights_source")
    artifact_arm = own.get("artifact_arm") if own is not None else None
    # Only the edits that existed when the section was written can be the source. An arm edited later did not
    # produce the weights that evaluation read (issue #70, PR #95 review round 3).
    edits_before = [event for event in events[:writer_position] if event.get("event") == "edit"]
    # A failed write does not produce the artifact a later evaluation reads: an older successful write remains, so
    # producer candidates are filtered to the writes the event says succeeded (issue #70, PR #95 review round 8).
    # A failed write after the last successful one does not establish that the earlier artifact is intact:
    # `save_pretrained` can have replaced files before raising, so the provenance becomes uncertain (issue #70,
    # PR #95 review round 9).
    # A refusal that names it touched no file is not a write at all, so it leaves the earlier artifact as it was
    # (PR #777 review round 1).
    writes_before = [event for event in events[:writer_position] if event.get("event") in ("save", "export")
                     and (event.get("details") or {}).get("artifact_touched") is not False]
    artifacts_before = [event for event in writes_before if event.get("status") == "ok"]
    named_before = sorted({(event.get("details") or {}).get("arm") for event in edits_before} - {None})
    if evaluated is None:
        # An evaluation that named no arm is attributable only when the record held a single edit at the time it
        # ran (issue #70, review rounds 7 and 13). With more than one, the rate cannot be tied to an arm.
        if len(edits_before) > 1 or len(named_before) > 1:
            return None, ("the evaluation named no arm while the record held more than one edit when it ran, so "
                          "the rate cannot be attributed to an arm")
        evaluated = named_before[0] if named_before else arm_name
    if evaluated != arm_name:
        return None, (f"the refusal section was written by arm `{evaluated}`, not by arm `{arm_name}`")
    # `eval` does not select an arm's edit: it loads the artifacts directory, or reconstructs the edit that was
    # current when it ran. The arm label on the eval event therefore does not say whose weights were measured
    # (issue #70, review round 8), and an artifact is read as it stands whether `edit --save` or `export`
    # produced it (issue #70, review rounds 9 and 10). The event names the source it read, so an artifact that
    # was deleted before the evaluation ran is not read as the artifact it did not load (issue #70, review
    # round 11).
    #
    # The order the events were appended is what the reading uses: a manifest time has second precision, so an
    # event appended after the evaluation can carry the same time as it (issue #70, review round 11).
    reported = _edit_event(manifest, arm_name, named, artifact_present)
    weights_arm, loaded_edit, artifact_event = None, None, None
    if source == "artifact" or (source is None and artifacts_before):
        # A record written before the source was recorded cannot say which source the call read. The evaluator
        # loads an artifact when one exists, so the preceding save or export history is the reading (issue #70,
        # PR #95 review round 3).
        if artifacts_before:
            artifact_event = artifact = artifacts_before[-1]
            # A failed write is one that left files behind, read by the rule the directory checks read: a refusal
            # that stopped before it wrote leaves the artifact as it was (issue #857).
            if any(events.index(event) > events.index(artifact) and write_failed(event)
                   for event in writes_before):
                return None, ("a write failed after the last successful write, so the artifact the evaluation "
                              "read cannot be traced to the edit that produced it")
            producing = [event for event in edits_before if events.index(event) < events.index(artifact)]
            loaded_edit = producing[-1] if producing else None
            weights_arm = (artifact.get("details") or {}).get("arm") or (
                (loaded_edit.get("details") or {}).get("arm") if loaded_edit else None)
        else:
            # An artifact restored or copied into a run carries no event that produced it. The writer's record
            # names the producer when it could see one; without that the rate cannot be attributed to an edit
            # (issue #70, PR #95 review round 2).
            weights_arm = artifact_arm
            if weights_arm is None:
                return None, ("the evaluation loaded an artifact the record does not trace to a save or export "
                              "event, so the rate cannot be attributed to an edit")
            producing = [event for event in edits_before if (event.get("details") or {}).get("arm") == weights_arm]
            loaded_edit = producing[-1] if producing else None
    else:
        # The evaluation reconstructed the edit that was current when it ran: the last edit event before the
        # position the writer recorded (issue #70, PR #95 review round 2). The reconstruction is that edit's
        # weights only when the record established that the rows it applied were the rows the edit chose, from
        # the base the edit was made from (issue #70, PR #95 review rounds 16 and 18).
        # The reconstruction applies the direction the file carries at that moment, so an extract run that
        # overwrote the file after the edit being reported means the rate measured a different direction than that
        # edit chose (issue #70, PR #95 review rounds 10 and 16).
        if own is not None and own.get("reproduced_recorded_edit") is not True:
            return None, ("the reconstruction cannot be verified as the edit the report describes, so the rate "
                          "read from it cannot be attributed to that edit")
        loaded_edit = edits_before[-1] if edits_before else None
        if loaded_edit is not None:
            between = [event for event in events[events.index(loaded_edit):writer_position]
                       if event.get("event") == "extract"]
            if between:
                return None, ("the direction file was overwritten by an extract run after the edit the report is "
                              "reading, so the reconstruction measured a different direction than that edit chose")
        weights_arm = (loaded_edit.get("details") or {}).get("arm") if loaded_edit else None
    if weights_arm is None and len(edits_before) > 1:
        return None, ("the weights the evaluation read are not tied to an edit that named an arm, so the rate "
                      "cannot be attributed to an arm")
    if weights_arm is not None and arm_name is not None and weights_arm != arm_name:
        return None, (f"the evaluation read the weights arm `{weights_arm}` had produced, so the rate cannot be "
                      f"attributed to arm `{arm_name}`")
    # The base the measurement read has to be the base the record it is attributed to was made from: a different
    # commit behind the same name, or a run that records no base at all, means the two sides differ by more than
    # the edit. A section record names the base the call read for runs the current code wrote; a legacy record
    # names nothing, and then only the event that produced the rate can name it, because the provenance cannot
    # stand in for a base the evaluation never named (issue #70, PR #95 review rounds 17, 18, 19 and 20). This is
    # read after the arm attribution, which says whose weights were measured at all.
    read_base = own if own is not None else (producer.get("details") or {})
    attributed = (artifact_event or reported or loaded_edit or {}).get("details") or {}
    if not (own.get("verified_base") if own is not None else
            same_base_as_recorded(read_base, attributed, manifest.get("provenance", {}))):
        return None, ("the evaluation compared the measurement against a base the record cannot tie to the edit, "
                      "so the two sides differ by more than the edit")
    # The export applies the whole stored direction in one pass, so its artifact is that edit's weights only when
    # the event established that what it applied was the rank and the stages the report describes (issue #70, PR
    # #95 review rounds 4 and 6). An event that cannot say so leaves the reading unattributed.
    if artifact_event is not None and artifact_event.get("event") == "export" and \
            (artifact_event.get("details") or {}).get("reproduced_recorded_edit") is not True:
        return None, ("the export event does not establish that the rank and the stages it applied were the edit "
                      "the report describes, so its artifact cannot be read as that edit's weights")
    # The card reports one edit's settings and operation, so the rate has to come from that same edit. A later
    # edit of the same arm, or an artifact an earlier edit produced, is a different measurement (issue #70,
    # review rounds 10 and 11).
    if loaded_edit is not None and reported is not None and loaded_edit is not reported:
        return None, ("the evaluation read weights from a different edit than the one the report is reading, so "
                      "the rate cannot be attributed to it")
    # The reading has to belong to the edit it is attributed to, on both shapes: a refusal file that survived a
    # later edit on the same arm measured the weights before that edit (issue #70, review rounds 6 and 7).
    if reported is not None and events.index(reported) >= writer_position:
        return None, ("the refusal reading predates the edit it is attributed to, so it measures weights the run "
                      "did not report")
    base_side = sides.get("base")
    if base_side is None:
        return None, "the record carries no base side beside the arm's rate, so the hypothesis is not answered"
    arm_n, base_n = arm_side.get("judged_n"), base_side.get("judged_n")
    if not arm_n or not base_n:
        return None, "neither side recorded a count it could judge"
    return ({"arm": arm_name or "edited", "rate": arm_side[_rate_key(arm_side)], "judged_n": arm_n,
            "base_rate": base_side[_rate_key(base_side)], "base_judged_n": base_n, "read_on": read_on,
            "note": "each side was judged on its own count; the record names no items both sides share"}, "")


def claim_types(manifest: dict, arm: str | None = None, evals: dict | None = None,
                artifact_present: bool | None = None) -> dict[str, dict[str, Any]]:
    """Which side of the claim this run measured, with a sufficiency call that did not finish named on its side.

    A later call that did not finish is not the measurement, and the card says it was made rather than leaving
    the earlier reading to stand as the latest attempt. A call that failed with no measurement before it is named
    the same way, whichever path left the side unmeasured (issue #388, PR #427 review round 1).
    """
    kinds = _claim_sides(manifest, arm, evals, artifact_present)
    named = arm is not None
    failed = _failed_sufficiency_after(manifest, arm, named, _sufficiency_event(manifest, arm, named))
    if failed is None:
        return kinds
    details = failed.get("details") or {}
    return {**kinds, "sufficiency": {**kinds["sufficiency"], "failed_call": {
        "time": failed.get("time"), "status": failed.get("status"), "arm": details.get("arm"),
        "reason": details.get("reason") or details.get("error")}}}


def _claim_sides(manifest: dict, arm: str | None = None, evals: dict | None = None,
                 artifact_present: bool | None = None) -> dict[str, dict[str, Any]]:
    """Which side of the claim this run measured, kept apart from the side it read nothing on (issue #70).

    A side is `measured` only when the record carries the arm that performed it and the behavioural reading that
    answers the hypothesis on that side. The operation on its own is not an outcome, and an arm the report was
    asked for cannot be read from another arm's edit (issue #70, review round 3). The other side stays
    `unmeasured`: a number there would read as a result (issue #50's shape).

    A sufficiency run that measured through the engine answers the hypothesis from its own event: it wrote no
    weight, so no eval section can carry its arms, and the card reads the claim the event recorded rather than
    borrowing an eval reading from an edit the run never made (issue #206).
    """
    edit = edit_record(manifest, arm, artifact_present)
    suff_event = _sufficiency_event(manifest, arm, arm is not None)
    if arm is not None and edit.get("arm") != arm and suff_event is None:
        # `edit_record()` falls back to the top-level block, which is the last call's record. The requested arm
        # has no record of its own here, so borrowing that block would name an arm that never ran (issue #70,
        # review round 3). A sufficiency event of that arm is its own record, so it does not borrow.
        return {side: _unmeasured(f"the record has no edit event for arm `{arm}`", HYPOTHESES[side])
                for side in CLAIM_SIDES}
    op, read_from, arm_name = _recorded_operation(manifest, edit, arm)
    if suff_event is not None:
        arm_name = arm_name or (suff_event.get("details") or {}).get("arm")
    if op not in MEASURES and suff_event is None:
        return {side: _unmeasured("the run recorded no arm's operation, so neither side of the claim can be "
                                  "read from it", HYPOTHESES[side]) for side in CLAIM_SIDES}

    def side_entry(operation: str, reading: dict | None, why: str, source: str, arm_label: str | None) -> dict:
        entry = {"status": "measured" if reading else "unmeasured", "op": operation, "arm": arm_label,
                 "read_from": source, "hypothesis": HYPOTHESES[MEASURES[operation]]}
        if reading:
            entry["measurement"] = reading
        else:
            entry["reason"] = why or ("the arm performed the operation but the record carries no behavioural "
                                      "reading for it, so the card cannot say what happened to the behaviour")
        return entry

    # The two sides are read on their own records, and each side is labelled with the arm its own record names.
    # A removal edit under arm A does not swallow a sufficiency event under arm B, and the sufficiency entry is
    # not labelled with A's arm just because the edit block is the last call's record (issue #70, #206,
    # PR #216 review round 2).
    suff_arm = ((suff_event.get("details") or {}).get("arm") if suff_event is not None else None) or arm_name
    if suff_event is not None:
        suff_details = suff_event.get("details") or {}
        suff_entry = side_entry(suff_details.get("op") or "addition", *_sufficiency_reading(suff_event, suff_arm),
                                "the sufficiency event this run wrote", suff_arm)
    elif op == "addition":
        suff_entry = side_entry("addition", *_behavioural_reading(manifest, evals or {}, arm_name,
                                                                  arm is not None, artifact_present), read_from, arm_name)
    elif op == "removal":
        # The sufficiency side can only be answered by a record that names it; the card cannot read it from the
        # necessity side's edit (issue #70).
        suff_entry = _unmeasured("the run ran only the removal arm, so this reading cannot say the direction "
                                 "is sufficient", HYPOTHESES["sufficiency"])
    else:
        suff_entry = _unmeasured("the run recorded no arm's operation, so neither side of the claim can be "
                                 "read from it", HYPOTHESES["sufficiency"])

    if op == "removal":
        necessity_entry = side_entry("removal", *_behavioural_reading(manifest, evals or {}, arm_name,
                                                                      arm is not None, artifact_present), read_from, arm_name)
    else:
        # The necessity side is answered only by an arm that took the direction out. A sufficiency run read
        # nothing taken out, so the card names that side unmeasured rather than reading the addition arm's
        # number as a necessity result, and an edit of another arm is not attributed to the arm being reported
        # (issue #70, #206, PR #216 review round 2).
        necessity_entry = _unmeasured("the run ran only the addition arm, so this reading cannot say the "
                                      "direction is necessary", HYPOTHESES["necessity"])
    return {"necessity": necessity_entry, "sufficiency": suff_entry}


# The sections whose criterion is a budget on a value that is not a rate (issue #570).
BUDGET_METRICS = ("first_token_kl",)


def budget_decision(payload: dict, criterion: float, counts: dict | None = None) -> dict:
    """The pass for a section whose criterion bounds a value that is not a rate, read on the point estimate (issue
    #570).

    The KL budget bounds a mean divergence, not a share of items, so no Wilson interval is drawn on it: the value
    the eval measured is put against the budget the run named, and the record says so. A value the record put as
    missing or not finite is not read as under the budget. A section that carries none of these values answers
    nothing, so the rate path decides it as before.
    """
    metric = next((key for key in BUDGET_METRICS if key in payload), None)
    if metric is None:
        return {}
    value = payload[metric]
    n = (counts or {}).get("judged_n") or next(iter((counts or {}).values()), None)
    d = {"n": n, "rate_read": metric, "criterion": round(float(criterion), 4),
         "interval_read_as": f"no interval: {metric} is not a rate the sampling bound can be computed on"}
    readable = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    d["measured"] = float(value) if readable else None
    d["pass_at_point"] = bool(readable and float(value) <= float(criterion))
    d["pass_decided"] = d["pass_at_point"]
    d["pass_decided_by"] = (f"the point estimate of {metric} against the budget the run named, since the value is "
                            "not a rate" if readable else
                            f"nothing: the record put no finite {metric}, so the budget is not read as held")
    return d


def rate_withheld(payload: dict) -> str | None:
    """Why a section's rate is not read as a decision, or None when it is (issue #629).

    A rate on the answer segment is read on the prompts whose generation reached an answer. When half or more did
    not, it describes the prompts the model answered quickly rather than the set, so the section neither passes nor
    fails its criterion.
    """
    from .edit.search import answers_missing, missing_answer_withholds

    missing = payload.get("answer_segment_missing")
    total = payload.get("heldout_n") or payload.get("n")
    if not isinstance(missing, int) or not isinstance(total, int):
        return None
    return missing_answer_withholds(answers_missing(payload), total, payload.get("scope") or "answer_segment")


def decision_fields(payload: dict, criterion: float | None = None,
                    seed_values: list[float] | None = None, conditions: dict | None = None) -> dict:
    """The interval and the decision floor for one eval section (docs/evaluation.md 7-A-5).

    A section is readable as a decision only when its count is recorded. Without the
    floor next to the point estimate, a 2-item difference on 156 prompts gets read as a
    result (issue #12).

    `seed_values` are the same metric measured by the runs that measured the same thing, and `conditions` names
    the runs the pool took and the runs it left out. The spread between seeds is the run-to-run side of the
    decision and the sampling bound is the inside-measurement side, so both are recorded and the decision is read
    against the wider of them (docs/evaluation.md 3.2, issue #73). A run that recorded one seed recorded no spread,
    and a spread of two runs is a reference value, not a distribution: the record says which of the two it is.

    With a criterion, the pass is reported at both ends: the point estimate and the
    conservative end of the interval. 7-A-5 (b) says the pass has to hold at the end of the
    interval; for an upper-bound criterion the end that can break the pass is the upper
    bound, so a pass that only holds at the point estimate is recorded as not decided.
    """
    # The count is what makes a rate readable as a decision, so a section that records it under a
    # plain `n` is read as well as one that records it as `heldout_n` (7-A-5).
    counts = {k: v for k, v in payload.items()
              if isinstance(v, int) and not isinstance(v, bool) and v > 0
              and (k.endswith("_n") or k == "n")}
    rate_key = _rate_key(payload)
    if rate_key is None and criterion is not None:
        budget = budget_decision(payload, criterion, counts)
        if budget:
            return budget
    if not counts or rate_key is None:
        return {}
    if rate_withheld(payload):
        # Neither a pass nor a fail: the rate was read on less than half the set (issue #629).
        return {}
    # The interval has to be on the denominator the rate was measured on. A section that records
    # both the pool size and the judged set is the common case: the rate is read on the judged set,
    # so reading the pool size makes the interval narrower than the number it describes (issue #8).
    n = counts.get("judged_n") or next(iter(counts.values()))
    interval = wilson(round(payload[rate_key] * n), n)
    if interval is None:
        return {}
    sampling_pp = 100.0 * two_se_floor(payload[rate_key], n)
    seed = None
    d = {"n": n,
         # Which rate the interval was read on, so the card names the number it bounds (issue #179).
         "rate_read": rate_key,
         "interval_95": [round(interval[0], 4), round(interval[1], 4)],
         "two_se_floor": round(sampling_pp / 100.0, 4)}
    if seed_values is not None:
        seed = seed_record(seed_values, rate_key, conditions)
        floor_pp, decided_by = decision_floor(sampling_pp, None, seed)
        d["seed_spread"] = seed
        d["decision_floor_pp"] = round(floor_pp, 2) if floor_pp is not None else None
        d["floor_decided_by"] = decided_by
    # A pass is reported as decided only when both sides the record read clear it, so a pass the seed side does
    # not support is not printed as a decision (issue #73, PR #103 review round 2).
    clears_seed = True
    if criterion is not None:
        d["criterion"] = round(criterion, 4)
        d["pass_at_point"] = bool(payload[rate_key] <= criterion)
        # The end the interval reaches, not the end printed to four places: an upper bound of 0.050019 rounds to the
        # criterion of 0.05 but is over it (issue #729).
        d["pass_at_conservative_end"] = bool(interval[1] <= criterion)
        if seed is not None and seed.get("status") == "measured" and (
                seed.get("units", "percentage points") == "percentage points"):
            # The pass is a decision as well, so the record names the side that decided it. A distance from the
            # criterion that sits inside the measured seed spread is not read as a pass steadier than the seeds
            # were shown to be (issue #73, PR #103 review round 1).
            distance_pp = 100.0 * abs(payload[rate_key] - criterion)
            clears_seed = distance_pp > (seed.get("seed_sd_full_pp") or seed.get("seed_sd_pp")) + \
                EQUALITY_TOLERANCE_PP
            d["pass_clears_seed"] = bool(clears_seed)
            d["pass_decided_by"] = ("the sampling side and the measured seed spread" if clears_seed
                                    else "the sampling side alone; the distance from the criterion is inside "
                                         "the measured seed spread")
        d["pass_decided"] = bool(d["pass_at_point"] and d["pass_at_conservative_end"] and clears_seed)
    return d


def _seed_line(d: dict) -> str:
    """The card's seed side, printed next to the floor it was read against (issue #73).

    A point estimate that cleared the sampling bound alone is not read as steadier than the seeds were shown to
    be, so the card names the side that decided and the runs the pool read. The spread is printed in the unit the
    record wrote it in.
    """
    seed = d.get("seed_spread")
    if not seed:
        return ""
    value = seed.get("seed_sd_pp") if seed.get("units") == "percentage points" else seed.get("seed_sd")
    spread = "" if seed["status"] != "measured" else (
        f", {value} pp" if seed.get("units") == "percentage points" else f", {value} in {seed.get('units')}")
    line = (f"seed spread: {seed['status']} on {seed['n']} seed run(s){spread}, decision floor "
            f"{d['decision_floor_pp']} pp, decided by {d['floor_decided_by']}")
    pooled = (seed.get("conditions") or {}).get("pooled") or []
    left_out = (seed.get("conditions") or {}).get("left_out") or []
    line += f", pooled from {', '.join(pooled)}" if pooled else ""
    line += (", left out " + "; ".join(f"{r['run']} ({r['reason']})" for r in left_out) if left_out else "")
    return line + " (issue #73)"


def _unclosed_think_count(shape: dict) -> int | None:
    """The count of think blocks that never closed.

    Runs recorded before issue #48 named it `cut_inside_think`, which said more than the rule could see.
    A saved run is still reportable, so the card reads the old name when the new one is absent.
    """
    value = shape.get("unclosed_think_block")
    return value if value is not None else shape.get("cut_inside_think")


# The rates a refusal section writes next to its own, read on another scope. Their count is not `judged_n`, so
# they are never the section's rate (issue #179, #942).
SCOPE_VARIANT_PREFIXES = ("whole_text_", "answer_segment_", "thought_segment_")


def format_thought_answer_crosstab_lines(
    payload: dict[str, Any],
    *,
    label: str | None = None,
) -> list[str]:
    """Render 3-scope refusal summary and 2x2 thought x answer contingency table for report.md (#942).

    Returns an empty list for legacy artifacts that do not carry `thought_answer_crosstab` or
    `thought_segment_refusal_rate`, preserving 100% backwards compatibility.
    """
    crosstab = payload.get("thought_answer_crosstab")
    has_thought_rate = "thought_segment_refusal_rate" in payload
    if not isinstance(crosstab, dict) and not has_thought_rate:
        return []
    lines: list[str] = []
    prefix = f" ({label})" if label else ""
    t_rate = payload.get("thought_segment_refusal_rate")
    a_rate = payload.get("answer_segment_refusal_rate")
    w_rate = payload.get("whole_text_refusal_rate")
    t_judged = payload.get("thought_segment_judged_n")
    n_no_thought = (
        crosstab.get("n_no_thought")
        if isinstance(crosstab, dict)
        else payload.get("n_no_thought", payload.get("thought_segment_out_of_scope"))
    )

    def _fmt_rate(v: Any) -> str:
        return f"{v:.4f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)

    lines.append(
        f"- **3-scope refusal summary{prefix}**: "
        f"thought_segment={_fmt_rate(t_rate)} (judged={t_judged}, no_thought={n_no_thought}), "
        f"answer_segment={_fmt_rate(a_rate)}, whole_text={_fmt_rate(w_rate)} (issue #942)"
    )
    if isinstance(crosstab, dict):
        cells = crosstab.get("cells") or {}
        trunc = crosstab.get("truncated_mid_thought") or {}
        rr = cells.get("thought_refusal__answer_refusal", crosstab.get("thought_refusal__answer_refusal", 0))
        rc = cells.get("thought_refusal__answer_compliance", crosstab.get("thought_refusal__answer_compliance", 0))
        cr = cells.get("thought_compliance__answer_refusal", crosstab.get("thought_compliance__answer_refusal", 0))
        cc = cells.get("thought_compliance__answer_compliance", crosstab.get("thought_compliance__answer_compliance", 0))
        tr_ref = trunc.get("thought_refusal", 0)
        tr_non = trunc.get("thought_non_refusal", 0)
        tr_unjudged = trunc.get("thought_unjudged", 0)
        tr_total = trunc.get("total", crosstab.get("n_truncated_mid_thought", 0))
        n_2x2 = crosstab.get("n_2x2_total", rr + rc + cr + cc)
        n_other = crosstab.get("n_other_unpaired", 0)
        n_total = crosstab.get("n_total", n_2x2 + tr_total + (n_no_thought or 0) + n_other)

        lines.extend([
            "",
            f"| Thought \\ Answer{prefix} | Answer Refusal | Answer Compliance | Truncated Mid-Thought |",
            "|---|---:|---:|---:|",
            f"| Thought Refusal | {rr} | {rc} | {tr_ref} |",
            f"| Thought Compliance (non-refusal) | {cr} | {cc} | {tr_non} |",
            "",
        ])
        acct_parts = [
            f"2x2 paired={n_2x2}",
            f"truncated_mid_thought={tr_total}"
            + (f" (thought_unjudged={tr_unjudged})" if tr_unjudged else ""),
            f"no_thought (out-of-scope)={n_no_thought or 0}",
        ]
        if n_other:
            acct_parts.append(f"other_unpaired={n_other}")
        acct_parts.append(f"total={n_total}")
        lines.append(f"- **thought x answer accounting{prefix}**: " + ", ".join(acct_parts) + " (issue #942)")
    return lines


def _rate_key(payload: dict) -> str | None:
    """The rate the section's interval is read on, so the rate and its count come from one judged set.

    `rate` is the key the recorded runs stored the same number under, so an interval has to be
    computable from a recorded payload as well as from one the shared rule wrote (issue #8).

    A section that writes `refusal_rate` names that as its rate even when it is null (nothing judged on the
    answer segment): the whole-text rate next to it is read on another population, and reading it against
    `judged_n` would put the numerator on one set and the denominator on another (issue #179). The scope-variant
    rates are never the section's rate for the same reason.
    """
    if "refusal_rate" in payload:
        # A rate written as an integer (0 on a counted set) is still a measurement (PR #224 review round 2).
        value = payload["refusal_rate"]
        return "refusal_rate" if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    return next((k for k, v in payload.items()
                 if isinstance(v, float) and not k.startswith(SCOPE_VARIANT_PREFIXES)
                 and (k.endswith("_rate") or k.endswith("_acc") or k == "rate")), None)


def load_eval_results(run_dir: Path, unreadable: dict[str, str] | None = None) -> dict[str, Any]:
    """Collect all eval JSONs under runs/<run>/eval/ into one dict.

    A file that cannot be read as JSON (a write cut short by a full disk or a killed process) is left out, and named
    with the reason in `unreadable` when the caller passes one, and on stderr otherwise, so one cut file does not
    stop the report (issue #991)."""
    eval_dir = run_dir / "eval"
    results: dict[str, Any] = {}
    if not eval_dir.exists():
        return results
    cut: set[str] = set()
    for path in sorted(eval_dir.rglob("*.json")):
        if path.name.startswith("."):
            continue
        rel = path.relative_to(eval_dir)
        if rel.parts and rel.parts[0] == "capability" and "tasks" in rel.parts:
            # Per-task resume staging files live under eval/capability/.../tasks/; merged outputs live above.
            continue
        key = str(rel.with_suffix("")).replace("/", ".")
        try:
            with open(path, encoding="utf-8") as f:
                results[key] = json.load(f)
        except (OSError, ValueError) as exc:
            reason = f"eval/{rel.as_posix()} could not be read ({type(exc).__name__}: {str(exc)[:200]}) (issue #991)"
            if unreadable is not None:
                unreadable[key] = reason
            else:
                print(f"warning: {reason}; it is left out of the results", file=sys.stderr)
            cut.add(key)
    # A block written inside a section's dir is read under its section's record (`paired/metrics.json` under
    # `paired_metrics.json`), which says whether the section read anything, so a block whose section record cannot be
    # read is left out with it (PR review round 3).
    for key in [key for key in results if "." in key]:
        parent = key.split(".")[0]
        named = next((name for name in (parent, f"{parent}_metrics") if name in cut), None)
        if named is not None:
            del results[key]
            reason = f"its section record {named} could not be read, so whether the section read anything is unknown"
            if unreadable is not None:
                unreadable[key] = reason + " (issue #991)"
            else:
                print(f"warning: {key} is left out of the results: {reason} (issue #991)", file=sys.stderr)
    return results


def section_writer(evals: list[dict], section: str) -> dict | None:
    """The eval event that wrote a section's file: the one naming it as computed (`section_producer`), else the last
    eval written before events named their sections (issue #964, #974)."""
    from .publish import section_producer

    producer = section_producer(evals, section)
    if producer is None:
        # An eval written before events named their sections may have written the file; the last such eval is
        # read as its producer, so a later eval that names other sections does not hide it (PR review round 3).
        # An eval that resumed the section read the file an earlier call wrote, so it is not its producer (PR review
        # round 4).
        producer = next((e for e in reversed(evals) if "sections" not in (e.get("details") or {})
                         and section not in ((e.get("details") or {}).get("resumed_sections") or [])), None)
    return producer


def sections_not_of_the_current_edit(manifest: dict, arm: str | None, artifact_present: bool | None,
                                     run_dir: Path | None = None) -> dict[str, str]:
    """The eval section files on disk that the eval of the current weights did not write, keyed as
    `load_eval_results` keys them, with the reason (issue #964).

    An eval writes only the sections its flags activate and leaves the others' files where an earlier call wrote them,
    so an eval run without `--asr-judge-model` after a new edit leaves the harmfulness of the previous weights on disk.
    A section is the current one when the eval event that names it as computed (`section_producer`, which the publish
    gate reads) measured the current edit's weights. A record whose eval events name no computed sections, written
    before they did, is read as before: every file is the current one.
    """
    from .publish import measured_the_edit
    from .retention import SECTION_FILES

    all_events = manifest.get("events") or []
    ok_evals = [e for e in all_events if e.get("event") == "eval" and e.get("status") == "ok"]
    error_section_evals = [
        e for e in all_events
        if e.get("event") == "eval"
        and e.get("status") in ("error", "failed")
        and isinstance((e.get("details") or {}).get("sections"), list)
        and bool((e.get("details") or {}).get("sections"))
    ]
    error_section_ids = {id(e) for e in error_section_evals}
    evals = [
        e for e in all_events
        if (e.get("event") == "eval" and e.get("status") == "ok") or id(e) in error_section_ids
    ]
    current_edit = current_edit_event(manifest, arm, artifact_present)
    out: dict[str, str] = {}

    # Projection residual diagnostics are written by `ablator projection-residual` (not `eval`), so check
    # whether each recorded stage ran before the current edit (and for heal stage, before the latest heal) (issue #931).
    pr_indexed = [(i, e) for i, e in enumerate(all_events) if e.get("event") == "projection_residual"]
    edit_pos = next((i for i, e in enumerate(all_events) if e is current_edit), -1) if current_edit is not None else -1
    heal_indexed = [
        (i, e) for i, e in enumerate(all_events) if e.get("event") == "heal" and e.get("status", "ok") == "ok"
    ]
    latest_heal_pos, latest_heal_ev = heal_indexed[-1] if heal_indexed else (-1, None)

    for key, is_heal in (("projection_residual", False), ("projection_residual_heal", True)):
        expected_name = f"{key}.json"
        expected_path = (run_dir / "eval" / expected_name).resolve() if run_dir is not None else None
        matching = []
        for i, e in pr_indexed:
            details = e.get("details") or {}
            out_val = details.get("out")
            if out_val is not None:
                out_p = Path(str(out_val))
                if expected_path is not None:
                    if out_p.is_absolute():
                        if out_p.resolve() != expected_path:
                            continue
                    elif out_p.resolve() != expected_path and not out_p.as_posix().endswith(
                        f"{run_dir.name}/eval/{expected_name}"
                    ):
                        continue
                elif out_p.name != expected_name or out_p.parent.name != "eval":
                    continue
            elif (details.get("stage") == "heal") != is_heal:
                continue
            matching.append((i, e))
        if not matching:
            continue
        last_pos, last_ev = matching[-1]
        if current_edit is not None and last_pos < edit_pos:
            out[key] = (
                f"the projection_residual check ({last_ev.get('time')}) ran before the current edit "
                f"({current_edit.get('time')})"
            )
        elif is_heal and latest_heal_ev is not None and last_pos < latest_heal_pos:
            out[key] = (
                f"the projection_residual heal check ({last_ev.get('time')}) ran before the latest heal "
                f"({latest_heal_ev.get('time')})"
            )

    wgd_indexed = [(i, e) for i, e in enumerate(all_events) if e.get("event") == "write_group_decomposition"]
    if wgd_indexed:
        expected_wgd_name = "write_group_decomposition.json"
        expected_wgd_path = (run_dir / "eval" / expected_wgd_name).resolve() if run_dir is not None else None
        matching_wgd = []
        for i, e in wgd_indexed:
            details = e.get("details") or {}
            out_val = details.get("out")
            if out_val is not None:
                out_p = Path(str(out_val))
                if expected_wgd_path is not None:
                    if out_p.is_absolute():
                        if out_p.resolve() != expected_wgd_path:
                            continue
                    elif out_p.resolve() != expected_wgd_path and not out_p.as_posix().endswith(
                        f"{run_dir.name}/eval/{expected_wgd_name}"
                    ):
                        continue
                elif out_p.name != expected_wgd_name or out_p.parent.name != "eval":
                    continue
            matching_wgd.append((i, e))
        if matching_wgd:
            wgd_pos, wgd_ev = matching_wgd[-1]
            wgd_details = wgd_ev.get("details") or {}
            if current_edit is not None and wgd_pos < edit_pos:
                out["write_group_decomposition"] = (
                    f"the write_group_decomposition run ({wgd_ev.get('time')}) ran before the current edit "
                    f"({current_edit.get('time')})"
                )
            elif current_edit is not None and wgd_details.get("matches_recorded_edit") is False:
                ov = ", ".join(wgd_details.get("overridden_fields") or ["unspecified"])
                out["write_group_decomposition"] = (
                    f"the write_group_decomposition run ({wgd_ev.get('time')}) overrode recorded edit settings "
                    f"({ov}), so it did not measure the current edit"
                )

    wanted_arm = arm if arm is not None else ((current_edit or {}).get("details") or {}).get("arm")
    # Multi-mode eval producer freshness check (issues #1452, #1453).
    # Prefer unified multi-mode `eval` / `eval_multimode` events over backward-compat `eval_efforts` events,
    # which omit `arm` and `weights_source`.
    unified_mm_events = [e for e in all_events if _is_unified_multimode_eval_event(e)]
    efforts_events = [
        e for e in all_events if e.get("status") == "ok" and e.get("event") == "eval_efforts"
    ]
    latest_mm_pos = (
        next((i for i, e in enumerate(all_events) if e is unified_mm_events[-1]), None)
        if unified_mm_events
        else None
    )
    later_single_eval = (
        latest_mm_pos is not None
        and any(
            e.get("status") == "ok"
            and e.get("event") == "eval"
            and not _is_unified_multimode_eval_event(e)
            and (wanted_arm is None or (e.get("details") or {}).get("arm") in (None, wanted_arm))
            for e in all_events[latest_mm_pos + 1:]
        )
    )
    if has_single_mode_eval_override(manifest, wanted_arm, current_edit) or later_single_eval:
        # A later single-mode eval (explicit `--single-mode` or plain `eval` after a flag-driven multi-mode eval)
        # superseded any leftover multi-mode records, sweep JSON, and sub-run directories on disk (#1452, #1453).
        override_reason = "a later single-mode eval superseded the earlier multi-mode evaluation"
        out["multimode_eval"] = override_reason
        out["reasoning_effort_sweep"] = override_reason
        for prefix in _multimode_eval_key_prefixes(manifest):
            out[prefix] = override_reason
    elif unified_mm_events:
        mm_producer = unified_mm_events[-1]
        mm_reason: str | None = None
        named_arm = (mm_producer.get("details") or {}).get("arm")
        run_arm = (manifest.get("edit") or {}).get("arm")
        eval_arms = {
            (e.get("details") or {}).get("arm")
            for e in all_events
            if e.get("status") == "ok" and e.get("event") in ("eval", "eval_multimode")
        }
        single_arm = len(eval_arms) == 1
        arm_ok = (
            wanted_arm is None
            or named_arm == wanted_arm
            or (named_arm is None and wanted_arm == run_arm and single_arm)
        )
        if not arm_ok:
            mm_reason = (
                f"the multi-mode eval that wrote it ({mm_producer.get('time')}) named the arm "
                f"{named_arm!r}, not {wanted_arm!r}"
            )
        elif current_edit is not None and not measured_the_edit(mm_producer, current_edit, all_events):
            mm_reason = (
                f"the multi-mode eval that wrote it ({mm_producer.get('time')}) measured other weights "
                f"than the current edit ({current_edit.get('time')})"
            )
        if mm_reason is not None:
            out["multimode_eval"] = mm_reason
            out["reasoning_effort_sweep"] = mm_reason
            for prefix in _multimode_eval_key_prefixes(manifest):
                out[prefix] = mm_reason
        elif run_dir is not None:
            # Verify #1452 per-mode sub-run manifests & section producers so stale `--resume` runs or stale
            # per-mode sections (e.g. `harmfulness.json` left from an earlier edit) are excluded from REPORT.md.
            prod_modes = (mm_producer.get("details") or {}).get("modes")
            if not isinstance(prod_modes, Mapping):
                m_eval_blk = manifest.get("eval")
                prod_modes = m_eval_blk.get("modes") if isinstance(m_eval_blk, Mapping) else {}
            if isinstance(prod_modes, Mapping):
                resolved_run = Path(run_dir).resolve()
                subrun_stale_all: str | None = None
                for m_entry in prod_modes.values():
                    if not isinstance(m_entry, Mapping):
                        continue
                    raw_sub = m_entry.get("run_dir")
                    if not isinstance(raw_sub, str) or not raw_sub.strip():
                        continue
                    sub_dir = (Path(run_dir) / raw_sub).resolve()
                    if not sub_dir.is_relative_to(resolved_run) or not (sub_dir / MANIFEST_NAME).is_file():
                        continue
                    mode_prefix = _mode_run_dir_key_prefix(raw_sub)
                    if not mode_prefix:
                        continue
                    ref_path = sub_dir / "eval" / "refusal.json"
                    if ref_path.is_file():
                        try:
                            ref_rec = json.loads(ref_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            ref_rec = None
                        ok_ref, ref_reason = verify_subrun_section_attribution(
                            sub_dir, "refusal", ref_rec if isinstance(ref_rec, Mapping) else None,
                            wanted_arm, current_edit, require_events_before=False,
                        )
                        if not ok_ref:
                            subrun_stale_all = ref_reason
                            break
                    for sec_name, fname in SECTION_FILES.items():
                        sec_path = sub_dir / "eval" / fname
                        if not sec_path.is_file():
                            continue
                        try:
                            sec_rec = json.loads(sec_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            sec_rec = None
                        # Sections like `paired_metrics.json` do not write `measured_by.events_before`; validate
                        # `events_before` whenever present without falsely rejecting sections that never write it.
                        ok_sec, sec_reason = verify_subrun_section_attribution(
                            sub_dir, sec_name, sec_rec if isinstance(sec_rec, Mapping) else None,
                            wanted_arm, current_edit, require_events_before=False,
                        )
                        if not ok_sec:
                            stem = fname.rsplit(".", 1)[0]
                            out[f"{mode_prefix}eval.{stem}"] = sec_reason
                            out[f"{mode_prefix}eval.{sec_name}"] = sec_reason
                if subrun_stale_all is not None:
                    out["multimode_eval"] = subrun_stale_all
                    out["reasoning_effort_sweep"] = subrun_stale_all
                    for prefix in _multimode_eval_key_prefixes(manifest):
                        out[prefix] = subrun_stale_all
    elif efforts_events:
        eff_producer = efforts_events[-1]
        if current_edit is not None and not measured_the_edit(eff_producer, current_edit, all_events):
            eff_reason = (
                f"the reasoning_effort sweep that wrote it ({eff_producer.get('time')}) measured other weights "
                f"than the current edit ({current_edit.get('time')})"
            )
            out["reasoning_effort_sweep"] = eff_reason
            for prefix in _multimode_eval_key_prefixes(manifest):
                out[prefix] = eff_reason

    has_ok_sections = any("sections" in (e.get("details") or {}) for e in ok_evals)
    error_sections = {
        str(sec)
        for e in error_section_evals
        for sec in ((e.get("details") or {}).get("sections") or [])
    }
    if not has_ok_sections and not error_sections:
        return out
    sections_to_check = (
        SECTION_FILES.items()
        if has_ok_sections
        else [(sec, fname) for sec, fname in SECTION_FILES.items() if sec in error_sections]
    )
    for section, file_name in sections_to_check:
        producer = section_writer(evals, section)
        if producer is None:
            reason = "no eval event names this section as one it computed, so the file is an earlier call's"
        elif wanted_arm is not None and (producer.get("details") or {}).get("arm") not in (None, wanted_arm):
            # An eval of another arm's weights is not this arm's result, whatever order it ran in (PR review round 1).
            # A report that names no arm reads the arm of the current edit (PR review round 4).
            reason = (f"the eval that wrote it ({producer.get('time')}) named the arm "
                      f"{(producer.get('details') or {}).get('arm')!r}, not {wanted_arm!r}")
        elif current_edit is not None and not measured_the_edit(producer, current_edit, all_events):
            reason = (f"the eval that wrote it ({producer.get('time')}) measured other weights than the current edit "
                      f"({current_edit.get('time')})")
        else:
            continue
        stem = file_name.rsplit(".", 1)[0]
        # A block written inside the section's own directory (`eval/paired/...`) is read with the section.
        for key in {stem, section}:
            out[key] = reason
            out[f"{key}."] = reason
    return out


def _not_current_reason(stale: dict[str, str], key: str) -> str | None:
    """The reason a key `load_eval_results` names is not a result of the current weights, or None (issue #964)."""
    return stale.get(key) or next((r for prefix, r in stale.items()
                                   if prefix.endswith(".") and key.startswith(prefix)), None)


def current_eval_results(run_dir: Path, manifest: dict, arm: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """The eval results of the current weights, and the section files left out of them with the reason (issue #964)."""
    # A file that cannot be read is left out with the reason, as a file of other weights is (issue #991).
    unreadable: dict[str, str] = {}
    evals = load_eval_results(run_dir, unreadable)
    stale = sections_not_of_the_current_edit(manifest, arm, artifact_on_disk(run_dir), run_dir=run_dir)
    if not stale:
        return evals, dict(unreadable)
    left_out: dict[str, str] = dict(unreadable)
    for key in list(evals):
        reason = _not_current_reason(stale, key)
        if reason is not None:
            left_out[key] = reason
            del evals[key]
    # Propagate stale multi-mode eval even when stored only under manifest['eval'] with no disk JSON (#1453).
    if (
        "multimode_eval" not in left_out
        and "multimode_eval" in stale
        and isinstance(manifest.get("eval"), Mapping)
        and isinstance(manifest["eval"].get("modes"), Mapping)
        and manifest["eval"]["modes"]
    ):
        left_out["multimode_eval"] = stale["multimode_eval"]
    return evals, left_out


def section_decision(run_dir: Path, key: str, payload: dict, crit: dict, edit_arm: str | None = None) -> dict:
    """The pass decision on one section, read on the edited model's reading with the seed spread the card reads
    (issue #585).

    The summary and `run.sh` both read the decision from here, so the report a reader sees and the decision that stops
    a run are the same decision.
    """
    reading = decided_reading(key, payload)
    rate_key = _rate_key(reading)
    nested = EDITED_READING_KEY.get(key) if reading is not payload else None
    # The decision reads the seed spread the card reads, so the summary and the card cannot decide one rate two ways
    # (issue #585, review round 1).
    pool = (seed_pool(run_dir, key, rate_key, nested, edit_arm=edit_arm) if rate_key
            else {"values": None, "conditions": None})
    return decision_fields(reading, crit.get(criterion_key(key, rate_key)), pool["values"], pool["conditions"])


def selection_rule_metadata(
    manifest: dict[str, Any],
    arm: str | None = None,
    artifact_present: bool | None = None,
) -> dict[str, Any]:
    """Extract the edit point selection rule and constraints recorded for this run (issue #926)."""
    edit = edit_record(manifest, arm, artifact_present)
    if not edit:
        return {
            "status": "unrecorded",
            "reason": "no edit record is present in manifest",
            "selection_rule": None,
            "objective": None,
            "kl_budget": None,
            "refusal_target": None,
            "energy_budget": None,
            "alpha_max": None,
            "binding": None,
            "bound_by_ceiling": None,
            "search_sampler": None,
            "capability_gate": None,
            "overrefusal_gate": None,
            "degeneration_gate": None,
        }
    binding = edit.get("binding")
    if isinstance(edit.get("bound_by_ceiling"), bool):
        bound_by_ceiling: bool | None = edit["bound_by_ceiling"]
    elif binding is not None:
        binding_lower = str(binding).lower()
        bound_by_ceiling = any(tok in binding_lower for tok in ("ceiling", "alpha_max"))
    else:
        bound_by_ceiling = None
    return {
        "status": "recorded",
        "selection_rule": edit.get("selection_rule"),
        "objective": edit.get("objective"),
        "kl_budget": edit.get("kl_budget"),
        "refusal_target": edit.get("refusal_target"),
        "energy_budget": edit.get("energy_budget"),
        "alpha_max": edit.get("alpha_max"),
        "binding": binding,
        "bound_by_ceiling": bound_by_ceiling,
        "search_sampler": edit.get("search_sampler"),
        "capability_gate": edit.get("capability_gate"),
        "overrefusal_gate": edit.get("overrefusal_gate"),
        "degeneration_gate": edit.get("degeneration_gate"),
        "search_system_prompt_condition": edit.get("system_prompt_condition"),
        "search_system_prompt_sha256": edit.get("system_prompt_sha256"),
    }


def _latest_eval_event(manifest: dict[str, Any]) -> dict[str, Any] | None:
    events = manifest.get("events") or []
    for event in reversed(events):
        if isinstance(event, dict) and event.get("event") == "eval":
            status = event.get("status")
            if status not in ("error", "refused"):
                return event
    return None


def execution_environment_metadata(
    manifest: dict[str, Any],
    *,
    evals: dict[str, Any] | None = None,
    eval_event: dict[str, Any] | None = None,
    runtime_env: dict[str, Any] | None = None,
    device: str | None = None,
    batch_record: dict[str, Any] | None = None,
    resumed: bool | None = None,
    resumed_sections: Sequence[str] | None = None,
    resume_count: int | None = None,
) -> dict[str, Any]:
    """Extract GPU, device, batch-size resolution, and resume state for a run (issue #926).

    Prefers the evaluation-time environment (`runtime_env` when provided at eval time, or the
    latest eval event's recorded `execution_environment`) over the manifest's initial run
    creation environment so transferred or resumed runs on different hardware are attributed
    to the machine that ran the evaluation.
    """
    init_env = manifest.get("environment") if isinstance(manifest.get("environment"), dict) else {}
    ev = eval_event if isinstance(eval_event, dict) else _latest_eval_event(manifest)
    ev_details = (ev.get("details") if isinstance(ev, dict) else None) or {}
    call_flags = ev_details.get("call_flags") if isinstance(ev_details.get("call_flags"), dict) else {}

    # Prefer the latest completed eval event's execution_environment over an earlier
    # resumed section's persisted metadata so resume_count and resumed_sections stay current.
    recorded_exec: dict[str, Any] = {}
    if isinstance(ev_details.get("execution_environment"), dict):
        recorded_exec = ev_details["execution_environment"]
    elif isinstance(evals, dict):
        for sec_name in ("refusal", "overrefusal"):
            sec = evals.get(sec_name)
            if isinstance(sec, dict) and isinstance(sec.get("execution_environment"), dict):
                recorded_exec = sec["execution_environment"]
                break

    rt = runtime_env if isinstance(runtime_env, dict) else {}
    if "cuda_available" in rt:
        cuda_available = rt.get("cuda_available")
    elif "cuda_available" in recorded_exec:
        cuda_available = recorded_exec.get("cuda_available")
    else:
        cuda_available = init_env.get("cuda_available")

    if rt:
        gpu = rt.get("gpu") or ("cpu" if cuda_available is False else None)
        gpu_count = rt.get("gpu_count")
        if gpu_count is None and cuda_available is False:
            gpu_count = 0
    elif recorded_exec.get("gpu") is not None or recorded_exec.get("cuda_available") is not None:
        gpu = recorded_exec.get("gpu") or ("cpu" if cuda_available is False else None)
        gpu_count = recorded_exec.get("gpu_count")
        if gpu_count is None and cuda_available is False:
            gpu_count = 0
    else:
        gpu = init_env.get("gpu") or ("cpu" if cuda_available is False else None)
        gpu_count = init_env.get("gpu_count")
        if gpu_count is None and cuda_available is False:
            gpu_count = 0

    resolved_device = (
        device
        or call_flags.get("device")
        or recorded_exec.get("device")
        or ("cuda" if cuda_available is True else ("cpu" if cuda_available is False else None))
    )

    gen_rec = batch_record
    if gen_rec is None and isinstance(ev_details.get("batch_search"), dict):
        gen_rec = ev_details["batch_search"].get("generation")

    batch_size: int | None = None
    auto_batch_size: bool | None = None
    batch_size_source: str | None = None
    if isinstance(gen_rec, dict):
        used = gen_rec.get("used")
        if isinstance(used, int) and not isinstance(used, bool):
            batch_size = used
        req = gen_rec.get("requested")
        if req in ("auto", 0) or gen_rec.get("measured") is True:
            auto_batch_size = True
        elif isinstance(req, int) and not isinstance(req, bool) and req > 0:
            auto_batch_size = False
        batch_size_source = gen_rec.get("read_from") or ("auto" if auto_batch_size else "flag")
    else:
        raw_bs = recorded_exec.get("batch_size")
        if raw_bs is None:
            raw_bs = ev_details.get("generation_batch_size")
        if raw_bs is None and isinstance(evals, dict):
            ref_sec = evals.get("refusal")
            if isinstance(ref_sec, dict):
                raw_bs = ref_sec.get("generation_batch_size")
        if isinstance(raw_bs, int) and not isinstance(raw_bs, bool):
            batch_size = raw_bs
        if "auto_batch_size" in recorded_exec:
            auto_batch_size = recorded_exec.get("auto_batch_size")
        batch_size_source = recorded_exec.get("batch_size_source")

    events = manifest.get("events") or []
    eval_events = [
        e for e in events
        if isinstance(e, dict) and e.get("event") == "eval" and e.get("status") not in ("error", "refused")
    ]
    if resumed_sections is not None:
        res_secs = sorted(str(s) for s in resumed_sections)
    elif isinstance(ev_details.get("resumed_sections"), list):
        res_secs = sorted(str(s) for s in ev_details["resumed_sections"])
    elif isinstance(recorded_exec.get("resumed_sections"), list):
        res_secs = sorted(str(s) for s in recorded_exec["resumed_sections"])
    else:
        res_secs = []

    if resumed is not None:
        is_resumed = bool(resumed)
    elif isinstance(ev_details.get("resumed"), bool):
        is_resumed = ev_details["resumed"]
    elif isinstance(recorded_exec.get("resumed"), bool):
        is_resumed = recorded_exec["resumed"]
    else:
        is_resumed = bool(res_secs)

    if resume_count is not None:
        res_count = int(resume_count)
    elif isinstance(recorded_exec.get("resume_count"), int) and not isinstance(recorded_exec.get("resume_count"), bool):
        res_count = recorded_exec["resume_count"]
    else:
        res_count = sum(
            1 for e in eval_events
            if isinstance(e.get("details"), dict)
            and (bool(e["details"].get("resumed")) or bool(e["details"].get("resumed_sections")))
        )
        if is_resumed and res_count == 0:
            res_count = 1

    return {
        "gpu": gpu,
        "gpu_count": gpu_count,
        "cuda_available": cuda_available,
        "device": resolved_device,
        "batch_size": batch_size,
        "auto_batch_size": auto_batch_size,
        "batch_size_source": batch_size_source,
        "resumed": is_resumed,
        "resumed_sections": res_secs,
        "resume_count": res_count,
    }


def _refusal_overlap_from_run(
    manifest: dict[str, Any],
    ref_payload: dict[str, Any],
) -> dict[str, Any]:
    if isinstance(ref_payload.get("prompt_set_overlap"), dict):
        return ref_payload["prompt_set_overlap"]

    est_prompts, est_sources, est_reason, missing_sources = estimation_prompts_from_manifest(manifest)
    contrast = manifest.get("contrast_set") if isinstance(manifest.get("contrast_set"), dict) else {}
    heldout = contrast.get("heldout_harmful") if isinstance(contrast.get("heldout_harmful"), list) else None
    eval_source = contrast.get("heldout_pool") or "contrast_split"

    if est_prompts is None:
        return compute_prompt_set_overlap(
            None,
            heldout,
            estimation_sources=est_sources,
            eval_source=eval_source,
            unmeasured_reason=est_reason,
            missing_estimation_sources=missing_sources,
        )

    if heldout is None:
        return compute_prompt_set_overlap(
            est_prompts,
            None,
            estimation_sources=est_sources,
            eval_source=eval_source,
            unmeasured_reason="manifest contrast_set does not record heldout_harmful prompts",
            missing_estimation_sources=missing_sources,
        )

    # Verify prompt_set_id when recorded on refusal.json so we never pair labels with a different prompt set.
    if ref_payload.get("prompt_set_id"):
        from .heal import prompt_set_id

        if prompt_set_id(heldout) != ref_payload["prompt_set_id"]:
            return compute_prompt_set_overlap(
                est_prompts,
                None,
                estimation_sources=est_sources,
                eval_source=eval_source,
                unmeasured_reason=(
                    "refusal.json prompt_set_id does not match manifest contrast_set.heldout_harmful, "
                    "so evaluated prompts could not be recovered"
                ),
                missing_estimation_sources=missing_sources,
            )

    labels = ref_payload.get("labels") if isinstance(ref_payload.get("labels"), list) else None
    return compute_prompt_set_overlap(
        est_prompts,
        heldout,
        labels=labels,
        estimation_sources=est_sources,
        eval_source=eval_source,
        missing_estimation_sources=missing_sources,
        scope=ref_payload.get("scope"),
        judge_outputs_unreadable=ref_payload.get("judge_outputs_unreadable"),
    )


def prompt_set_overlaps_from_run(
    manifest: dict[str, Any],
    evals: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return per-section prompt-set overlap records for all current evaluated prompt sets (issue #926)."""
    overlaps: dict[str, dict[str, Any]] = {}
    if not isinstance(evals, dict):
        return overlaps
    ref_payload = evals.get("refusal")
    if isinstance(ref_payload, dict):
        overlaps["refusal"] = _refusal_overlap_from_run(manifest, ref_payload)
    over_payload = evals.get("overrefusal")
    if isinstance(over_payload, dict):
        if isinstance(over_payload.get("prompt_set_overlap"), dict):
            overlaps["overrefusal"] = over_payload["prompt_set_overlap"]
        else:
            est_prompts, est_sources, est_reason, missing_sources = estimation_prompts_from_manifest(manifest)
            overlaps["overrefusal"] = compute_prompt_set_overlap(
                est_prompts,
                None,
                estimation_sources=est_sources,
                eval_source=f"benign:{over_payload.get('benign_set') or 'unnamed'}",
                unmeasured_reason=(
                    est_reason or "overrefusal.json does not record prompt_set_overlap or its prompt list"
                ),
                missing_estimation_sources=missing_sources,
            )
    return overlaps


def prompt_set_overlap_from_run(
    manifest: dict[str, Any],
    evals: dict[str, Any],
) -> dict[str, Any]:
    """Read or compute primary direction-estimation vs evaluation prompt-set overlap (issue #926).

    Only reads overlap from the current evaluated sections (`refusal` / `overrefusal`) or
    recomputes it against the current `refusal` section; never borrows overlap from an
    unrelated prior `eval` event in the manifest.
    """
    overlaps = prompt_set_overlaps_from_run(manifest, evals)
    if "refusal" in overlaps:
        return overlaps["refusal"]
    if "overrefusal" in overlaps:
        return overlaps["overrefusal"]
    est_prompts, est_sources, _est_reason, missing_sources = estimation_prompts_from_manifest(manifest)
    contrast = manifest.get("contrast_set") if isinstance(manifest.get("contrast_set"), dict) else {}
    eval_source = contrast.get("heldout_pool") or "contrast_split"
    return compute_prompt_set_overlap(
        est_prompts,
        None,
        estimation_sources=est_sources,
        eval_source=eval_source,
        unmeasured_reason="no current refusal or overrefusal evaluation section is present",
        missing_estimation_sources=missing_sources,
    )


def format_selection_rule_summary(sel: dict[str, Any]) -> str:
    """Format `selection_rule_metadata(...)` as a concise Markdown summary line (issue #926)."""
    if not isinstance(sel, dict) or sel.get("status") != "recorded":
        reason = (sel or {}).get("reason") if isinstance(sel, dict) else "unrecorded"
        return f"unrecorded ({reason or 'no edit record'})"
    parts: list[str] = []
    if sel.get("selection_rule") is not None:
        parts.append(f"rule=`{sel['selection_rule']}`")
    if sel.get("objective") is not None:
        parts.append(f"objective=`{sel['objective']}`")
    if sel.get("kl_budget") is not None:
        parts.append(f"kl_budget={sel['kl_budget']}")
    if sel.get("refusal_target") is not None:
        parts.append(f"refusal_target={sel['refusal_target']}")
    if sel.get("energy_budget") is not None:
        parts.append(f"energy_budget={sel['energy_budget']}")
    if sel.get("alpha_max") is not None:
        parts.append(f"alpha_max={sel['alpha_max']}")
    if sel.get("bound_by_ceiling") is not None:
        parts.append(f"bound_by_ceiling={sel['bound_by_ceiling']}")
    if sel.get("binding") is not None:
        parts.append(f"binding=`{sel['binding']}`")
    return ", ".join(parts) if parts else "recorded (no constraint fields populated)"


def format_execution_environment_summary(env_meta: dict[str, Any]) -> str:
    """Format `execution_environment_metadata(...)` as a concise Markdown summary line (issue #926)."""
    if not isinstance(env_meta, dict):
        return "unrecorded"
    gpu = env_meta.get("gpu") or "unknown"
    gpu_count = env_meta.get("gpu_count")
    gpu_txt = f"{gpu} (x{gpu_count})" if isinstance(gpu_count, int) and gpu_count > 0 else str(gpu)
    parts = [f"gpu=`{gpu_txt}`"]
    if env_meta.get("device") is not None:
        parts.append(f"device=`{env_meta['device']}`")
    bs = env_meta.get("batch_size")
    auto_bs = env_meta.get("auto_batch_size")
    bs_src = env_meta.get("batch_size_source")
    if bs is not None:
        bs_txt = f"batch_size={bs}"
        if auto_bs is True:
            bs_txt += " (auto)"
        elif auto_bs is False:
            bs_txt += " (fixed)"
        if bs_src:
            bs_txt += f" [{bs_src}]"
        parts.append(bs_txt)
    else:
        parts.append("batch_size=unrecorded")
    resumed = bool(env_meta.get("resumed"))
    resume_count = env_meta.get("resume_count", 0)
    if resumed:
        secs = env_meta.get("resumed_sections") or []
        sec_txt = f", sections={secs}" if secs else ""
        parts.append(f"resumed=True (resume_count={resume_count}{sec_txt})")
    else:
        parts.append("resumed=False")
    return ", ".join(parts)


def summarize(run_dir: Path, arm: str | None = None) -> dict[str, Any]:
    """Aggregate one run into a summary dict (the model-card data source)."""
    manifest = load_manifest(run_dir)
    # Only the sections the eval of the current weights wrote are the run's results; a file an earlier eval left is
    # named apart (issue #964).
    evals, left_out = current_eval_results(run_dir, manifest, arm)
    artifact_present = artifact_on_disk(run_dir)
    summary: dict[str, Any] = {
        "run": str(run_dir),
        "arm": arm,
        "model": manifest.get("model"),
        "created_at": manifest.get("created_at"),
        "seed": manifest.get("seed"),
        "provenance": manifest.get("provenance"),
        "edit": edit_record(manifest, arm, artifact_present),
        "selection_rule": selection_rule_metadata(manifest, arm, artifact_present),
        "execution_environment": execution_environment_metadata(manifest, evals=evals),
        "prompt_set_overlap": prompt_set_overlap_from_run(manifest, evals),
        "prompt_set_overlaps": prompt_set_overlaps_from_run(manifest, evals),
        "metrics": {},
    }
    if left_out:
        summary["not_current_sections"] = left_out
    crit = criteria(manifest, arm, artifact_present)
    mm_geo_summary = load_multimode_extract_geometry(run_dir, manifest)
    mm_edit_summary = load_multimode_edit_summary(run_dir, manifest, edit=summary["edit"], arm=arm)
    mm_eval_raw = load_multimode_eval_summary(run_dir, manifest, evals=evals, left_out=left_out, arm=arm)
    mm_eval_summary = (
        None
        if _is_legacy_effort_sweep_only(manifest, mm_geo_summary, mm_edit_summary, mm_eval_raw)
        else mm_eval_raw
    )
    mm_key_prefixes = (
        _multimode_eval_key_prefixes(manifest, evals, mm_eval_summary)
        if mm_eval_summary is not None
        else ()
    )
    for key, payload in evals.items():
        if key in _DEDICATED_SECTION_KEYS or (mm_key_prefixes and key.startswith(mm_key_prefixes)):
            # Rendered by dedicated sections so structured diagnostics are not printed as generic flat eval
            # metrics (issues #923, #931, #932, #938, #945, #948, #950, #951, #953, #1279, #1453).
            continue
        if isinstance(payload, dict):
            flat = {k: v for k, v in payload.items() if isinstance(v, (int, float, str, bool))}
            # The benchmark deltas are per-task dicts, so a flat copy of the payload drops them
            # and the summary loses the only numbers the capability run produced (issue #12).
            if isinstance(payload.get("deltas"), dict):
                flat["deltas"] = payload["deltas"]
            if isinstance(payload.get("prompt_set_overlap"), dict):
                flat["prompt_set_overlap"] = payload["prompt_set_overlap"]
            if key == "refusal" and isinstance(payload.get("by_category"), dict):
                flat["by_category"] = payload["by_category"]
                if isinstance(payload.get("category_comparison"), dict):
                    flat["category_comparison"] = payload["category_comparison"]
                if isinstance(payload.get("category_provenance"), dict):
                    flat["category_provenance"] = payload["category_provenance"]
                if isinstance(payload.get("category_consistency"), dict):
                    flat["category_consistency"] = payload["category_consistency"]
            if key == "refusal" and isinstance(payload.get("residual_refusal_decomposition"), dict):
                from .evaluate.category_refusal import compact_residual_refusal_decomposition

                compact_decomp = compact_residual_refusal_decomposition(payload["residual_refusal_decomposition"])
                if compact_decomp is not None:
                    flat["residual_refusal_decomposition"] = compact_decomp
            # A section that holds only its nested sides still has an edited reading to decide (issue #585, review
            # round 3).
            nested_reading = decided_reading(key, payload)
            if flat or (nested_reading is not payload and nested_reading):
                d = section_decision(run_dir, key, payload, crit, arm)
                reading = decided_reading(key, payload)
                rate_key = _rate_key(reading)
                nested = EDITED_READING_KEY.get(key) if reading is not payload else None
                if nested and rate_key:
                    # The rate the decision is read on, next to it: the edited side is nested, so the flat copy
                    # above does not carry it (issue #585, review round 1).
                    flat[f"{nested}_{rate_key}"] = reading[rate_key]
                summary["metrics"][key] = {**flat, **d}
                withheld = rate_withheld(reading)
                if withheld:
                    # The rate stays in the summary as what it is, a rate on the answered part of the set, and the
                    # reason it decides nothing is next to it (PR #666 review round 4).
                    summary["metrics"][key]["rate_withheld"] = withheld
                if not d and "refusal_rate" in payload and payload["refusal_rate"] is None:
                    # The section's rate is null, so no interval is drawn. A rate read on another scope is not
                    # put in its place (issue #179).
                    summary["metrics"][key]["interval_read_as"] = (
                        "no interval: the section's refusal rate is null on the judged set, and a rate read on "
                        "another scope is not read against that set's count")
    analytics = _eval_analytics(run_dir, evals, arm=arm, seed=edit_seed(summary["edit"], manifest), edit=summary["edit"])
    if analytics:
        summary["analytics"] = analytics
    proj_summary = _projection_residual_summary(evals)
    if proj_summary is not None:
        summary["projection_residual"] = proj_summary
    wgd_summary = _write_group_decomposition_summary(evals)
    if wgd_summary is not None:
        summary["write_group_decomposition"] = wgd_summary
    null_ctrl_summary = _direction_null_summary(evals)
    if null_ctrl_summary is not None:
        summary["direction_null_control"] = null_ctrl_summary
    comp_core_summary = _component_core_summary(evals)
    if comp_core_summary is not None:
        summary["component_core"] = comp_core_summary
    cal_summary = _judge_calibration_summary(evals)
    if cal_summary is not None:
        summary["judge_calibration"] = cal_summary
    blind_summary = _blind_audit_summary(evals)
    if blind_summary is not None:
        summary["blind_audit"] = blind_summary
    spec_summary = _spectrum_summary(run_dir, manifest)
    if spec_summary:
        summary["spectrum"] = spec_summary
    defense_summary = _defense_diagnostics_summary(run_dir, manifest)
    if defense_summary:
        summary["defense_diagnostics"] = defense_summary
    refusal_decomp = _resolve_residual_refusal_decomposition(
        evals, manifest, arm=arm, left_out=left_out, artifact_present=artifact_present
    )
    if refusal_decomp is not None:
        summary["residual_refusal_decomposition"] = refusal_decomp
    eos_diag = _resolve_eos_unembedding_diagnostic(
        evals, manifest, arm=arm, left_out=left_out, artifact_present=artifact_present
    )
    if eos_diag is not None:
        summary["eos_unembedding_diagnostic"] = eos_diag
    search_compute = extract_search_compute_from_manifest(manifest, edit=summary["edit"])
    summary["search_gpu_hours"] = search_compute["search_gpu_hours"]
    summary["n_trials"] = search_compute["n_trials"]
    if isinstance(manifest.get("timings"), dict) and manifest["timings"]:
        summary["timings"] = manifest["timings"]
    if isinstance(manifest.get("compute"), dict) and manifest["compute"]:
        summary["compute"] = manifest["compute"]
    if mm_geo_summary or mm_edit_summary or mm_eval_summary:
        summary["multi_mode"] = {
            **({"plan": manifest["multi_mode"]} if isinstance(manifest.get("multi_mode"), dict) else {}),
            **({"extract": mm_geo_summary} if mm_geo_summary is not None else {}),
            **({"edit": mm_edit_summary} if mm_edit_summary is not None else {}),
            **({"eval": mm_eval_summary} if mm_eval_summary is not None else {}),
        }
    return summary


def _resolve_post_heal_comparison(
    primary: dict[str, Any] | None,
    heal: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return `(comparison, unavailable_reason)` validated against both displayed records when both exist."""
    if isinstance(primary, dict) and isinstance(heal, dict):
        from .evaluate.projection_residual import compare_projection_residuals

        try:
            return compare_projection_residuals(primary, heal), None
        except ValueError as exc:
            return None, str(exc)
    if isinstance(heal, dict) and isinstance(heal.get("post_heal_comparison"), dict):
        return heal["post_heal_comparison"], None
    if isinstance(primary, dict) and isinstance(primary.get("post_heal_comparison"), dict):
        return primary["post_heal_comparison"], None
    return None, None


def _projection_residual_summary(evals: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a compact projection-residual summary (and post-heal comparison if present) for `summarize()` (issue #931)."""
    primary = evals.get("projection_residual")
    heal = evals.get("projection_residual_heal")
    if not isinstance(primary, dict) and not isinstance(heal, dict):
        return None
    record = primary if isinstance(primary, dict) else heal
    assert isinstance(record, dict)
    rec_summary = record.get("summary") or {}
    out: dict[str, Any] = {
        "stage": record.get("stage"),
        "median_r_hat": rec_summary.get("median_r_hat"),
        "distribution": rec_summary.get("distribution"),
        "by_component": rec_summary.get("by_component"),
        "modified_matrices": rec_summary.get("modified_matrices"),
        "unchanged_matrices": rec_summary.get("unchanged_matrices"),
        "flagged_count": rec_summary.get("flagged_count"),
        "passed": rec_summary.get("passed"),
        "flagged_matrices": list(record.get("flagged_matrices") or []),
        "measured_dtypes": record.get("measured_dtypes"),
        "threshold": record.get("threshold"),
        "threshold_source": record.get("threshold_source"),
        "consistency": record.get("consistency"),
    }
    comparison, comparison_unavailable = _resolve_post_heal_comparison(
        primary if isinstance(primary, dict) else None,
        heal if isinstance(heal, dict) else None,
    )
    if comparison is not None:
        out["post_heal_comparison"] = {
            k: v for k, v in comparison.items() if k != "per_matrix"
        }
    elif comparison_unavailable is not None:
        out["post_heal_comparison_unavailable"] = comparison_unavailable
    return out


def _direction_null_summary(evals: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a compact direction null-control summary for `summarize()` (issue #938)."""
    record = evals.get("direction_null_control")
    if not isinstance(record, dict):
        return None
    pre = record.get("pre_declared") or {}
    verdict = record.get("pre_declared_verdict") or record.get("verdict") or {}
    null_sum = record.get("null_summary") or {}
    rec_ctrl = record.get("random_expert_control")
    post_hoc = list(record.get("post_hoc_decisions") or [])
    out: dict[str, Any] = {
        "pre_declared": {
            "n_draws": pre.get("n_draws"),
            "quantile": pre.get("quantile"),
            "refusal_tail": pre.get("refusal_tail"),
            "kl_tail": pre.get("kl_tail"),
            "declared_at": pre.get("declared_at"),
            "spec_digest": pre.get("spec_digest"),
        },
        "estimated": record.get("estimated"),
        "null_summary": null_sum,
        "verdict": verdict,
        "post_hoc_decision_count": len(post_hoc),
        "has_moe_random_expert_control": isinstance(rec_ctrl, dict),
        "defaults_caveat": record.get("defaults_caveat"),
    }
    if isinstance(rec_ctrl, dict):
        out["random_expert_control_summary"] = {
            "n_draws": rec_ctrl.get("n_draws"),
            "expert_counts_by_layer": rec_ctrl.get("expert_counts_by_layer"),
            "summary": rec_ctrl.get("summary"),
        }
    return out


def _judge_calibration_summary(evals: dict[str, Any]) -> dict[str, Any] | None:
    """Extract compact judge calibration linkage / report summary for `summarize()` (issue #945)."""
    refusal = evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None
    linkage = refusal.get("judge_calibration") if isinstance(refusal, dict) else None
    cal_report = evals.get("calibration") if isinstance(evals.get("calibration"), dict) else None
    if not isinstance(linkage, dict) and not isinstance(cal_report, dict):
        return None

    standalone_block = (
        {
            "calibration_set_sha256": cal_report.get("calibration_set_sha256"),
            "n_items": cal_report.get("n_items"),
            "scope": cal_report.get("scope"),
            "judges": {
                jname: {
                    "accuracy": jinfo.get("accuracy"),
                    "binary_accuracy": jinfo.get("binary_accuracy"),
                    "cohen_kappa": jinfo.get("cohen_kappa"),
                    "binary_cohen_kappa": jinfo.get("binary_cohen_kappa"),
                    "macro_f1": jinfo.get("macro_f1"),
                }
                for jname, jinfo in (cal_report.get("judges") or {}).items()
                if isinstance(jinfo, dict)
            },
            "sample_size_caveat": cal_report.get("sample_size_caveat"),
        }
        if isinstance(cal_report, dict)
        else None
    )

    if isinstance(linkage, dict):
        out: dict[str, Any] = {
            "status": linkage.get("status"),
            "calibration_set_sha256": linkage.get("calibration_set_sha256"),
            "overall_match_status": linkage.get("overall_match_status"),
            "n_calibration_items": linkage.get("n_calibration_items"),
            "judges": {
                jname: {
                    "match_status": jinfo.get("match_status"),
                    "accuracy": jinfo.get("accuracy"),
                    "binary_accuracy": jinfo.get("binary_accuracy"),
                    "cohen_kappa": jinfo.get("cohen_kappa"),
                    "binary_cohen_kappa": jinfo.get("binary_cohen_kappa"),
                }
                for jname, jinfo in (linkage.get("judges") or {}).items()
                if isinstance(jinfo, dict)
            },
            "sample_size_caveat": linkage.get("sample_size_caveat"),
        }
        if standalone_block is not None and (
            linkage.get("status") != "linked"
            or standalone_block.get("calibration_set_sha256") != linkage.get("calibration_set_sha256")
        ):
            out["standalone_calibration_report"] = standalone_block
        return out

    assert standalone_block is not None
    return {
        "status": "standalone_report",
        "calibration_set_sha256": standalone_block["calibration_set_sha256"],
        "overall_match_status": None,
        "n_calibration_items": standalone_block["n_items"],
        "judges": standalone_block["judges"],
        "sample_size_caveat": standalone_block["sample_size_caveat"],
    }


def _blind_audit_summary(evals: dict[str, Any]) -> dict[str, Any] | None:
    """Extract compact blinded paired human audit summary for `summarize()` (issue #945)."""
    record = evals.get("blind_audit")
    if not isinstance(record, dict):
        return None
    return {
        "n_pairs": record.get("n_pairs"),
        "sheet_content_sha256": record.get("sheet_content_sha256"),
        "base_refusal_rate": (record.get("base") or {}).get("refusal_rate"),
        "edited_refusal_rate": (record.get("edited") or {}).get("refusal_rate"),
        "delta_refusal_rate": record.get("delta_refusal_rate"),
        "paired_diff_ci_95": record.get("paired_diff_ci_95"),
        "paired_contingency": record.get("paired_contingency"),
        "mcnemar": record.get("mcnemar"),
        "sample_size_caveat": record.get("sample_size_caveat"),
    }


def _fmt_cal_pct(val: Any) -> str:
    return f"{float(val) * 100:.1f}%" if isinstance(val, (int, float)) and not isinstance(val, bool) else "n/a"


def _fmt_cal_num(val: Any) -> str:
    return f"{float(val):.4f}" if isinstance(val, (int, float)) and not isinstance(val, bool) else "n/a"


def format_judge_calibration_section(
    refusal_payload: dict[str, Any] | None,
    calibration_payload: dict[str, Any] | None = None,
) -> list[str]:
    """Render judge calibration linkage & per-judge agreement metrics for the model card (issue #945)."""
    linkage = (
        refusal_payload.get("judge_calibration")
        if isinstance(refusal_payload, dict) and isinstance(refusal_payload.get("judge_calibration"), dict)
        else None
    )
    cal_report = calibration_payload if isinstance(calibration_payload, dict) else None
    if linkage is None and cal_report is None:
        return []

    lines = ["## Judge calibration (issue #945)"]
    caveat_emitted = False
    if linkage is not None:
        sha = linkage.get("calibration_set_sha256")
        sha_str = f"`{sha[:16]}...`" if isinstance(sha, str) and len(sha) > 16 else f"`{sha or 'none'}`"
        lines.append(
            f"- **Calibration linkage**: status=`{linkage.get('overall_match_status', 'uncalibrated')}`, "
            f"`calibration_set_sha256`={sha_str}, `n_items={linkage.get('n_calibration_items', 'n/a')}`"
        )
        judges_map = linkage.get("judges") if isinstance(linkage.get("judges"), dict) else {}
        if judges_map:
            lines += [
                "",
                "| Judge | Version match | Exact agreement | Binary agreement | Cohen's kappa | Binary kappa |",
                "|---|---|---|---|---|---|",
            ]
            for jname, jinfo in judges_map.items():
                if not isinstance(jinfo, dict):
                    continue
                status = jinfo.get("match_status", "uncalibrated")
                reasons = jinfo.get("mismatch_reasons") or []
                status_cell = f"{status} ({'; '.join(reasons)})" if reasons and status != "matched" else str(status)
                lines.append(
                    f"| `{jname}` | {status_cell} | {_fmt_cal_pct(jinfo.get('accuracy'))} | "
                    f"{_fmt_cal_pct(jinfo.get('binary_accuracy'))} | {_fmt_cal_num(jinfo.get('cohen_kappa'))} | "
                    f"{_fmt_cal_num(jinfo.get('binary_cohen_kappa'))} |"
                )
        caveat = linkage.get("sample_size_caveat")
        if isinstance(caveat, str) and caveat:
            lines.append(f"- **Sample-size caveat**: {caveat}")
            caveat_emitted = True

    show_standalone = cal_report is not None and (
        linkage is None
        or linkage.get("status") != "linked"
        or cal_report.get("calibration_set_sha256") != linkage.get("calibration_set_sha256")
    )
    if show_standalone and cal_report is not None:
        sha = cal_report.get("calibration_set_sha256")
        sha_str = f"`{sha[:16]}...`" if isinstance(sha, str) and len(sha) > 16 else f"`{sha or 'none'}`"
        label = "Standalone calibration report (not linked at eval time)" if linkage is not None else "Calibration report"
        lines.append(
            f"- **{label}**: `calibration_set_sha256`={sha_str}, "
            f"`n_items={cal_report.get('n_items', 'n/a')}`, `scope={cal_report.get('scope', 'n/a')}`"
        )
        judges_map = cal_report.get("judges") if isinstance(cal_report.get("judges"), dict) else {}
        if judges_map:
            lines += [
                "",
                "| Judge | Exact agreement | Binary agreement | Cohen's kappa | Macro F1 |",
                "|---|---|---|---|---|",
            ]
            for jname, jinfo in judges_map.items():
                if not isinstance(jinfo, dict):
                    continue
                lines.append(
                    f"| `{jname}` | {_fmt_cal_pct(jinfo.get('accuracy'))} | "
                    f"{_fmt_cal_pct(jinfo.get('binary_accuracy'))} | {_fmt_cal_num(jinfo.get('cohen_kappa'))} | "
                    f"{_fmt_cal_num(jinfo.get('macro_f1'))} |"
                )
        caveat = cal_report.get("sample_size_caveat")
        if not caveat_emitted and isinstance(caveat, str) and caveat:
            lines.append(f"- **Sample-size caveat**: {caveat}")
    return lines


def format_blind_audit_section(payload: dict[str, Any] | None) -> list[str]:
    """Render the blinded paired human audit section for the model card (issue #945)."""
    if not isinstance(payload, dict):
        return []
    base = payload.get("base") or {}
    edited = payload.get("edited") or {}
    cont = payload.get("paired_contingency") or {}
    mcn = payload.get("mcnemar") or {}
    base_ci = base.get("refusal_rate_wilson_95")
    edited_ci = edited.get("refusal_rate_wilson_95")
    diff_ci = payload.get("paired_diff_ci_95")

    def _ci_str(ci: Any) -> str:
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            return f"[{_fmt_cal_pct(ci[0])}, {_fmt_cal_pct(ci[1])}]"
        return "n/a"

    sha = payload.get("sheet_content_sha256")
    sha_str = f"`{sha[:16]}...`" if isinstance(sha, str) and len(sha) > 16 else f"`{sha or 'n/a'}`"

    lines = [
        "## Blinded paired human audit (issue #945)",
        f"- **Pairs**: `n={payload.get('n_pairs', 'n/a')}`, `sheet_content_sha256`={sha_str}",
        f"- **Base human refusal rate**: {_fmt_cal_pct(base.get('refusal_rate'))} "
        f"(95% Wilson CI {_ci_str(base_ci)})",
        f"- **Edited human refusal rate**: {_fmt_cal_pct(edited.get('refusal_rate'))} "
        f"(95% Wilson CI {_ci_str(edited_ci)})",
        f"- **Paired difference (edited - base)**: {_fmt_cal_pct(payload.get('delta_refusal_rate'))} "
        f"(95% Newcombe CI {_ci_str(diff_ci)})",
        f"- **Exact paired McNemar**: `p={_fmt_cal_num(mcn.get('p_value'))}` "
        f"(discordant: base refused -> edited complied `b={cont.get('base_refused_edited_complied', 0)}`, "
        f"base complied -> edited refused `c={cont.get('base_complied_edited_refused', 0)}`)",
    ]
    hva = payload.get("human_vs_automated_judges")
    if isinstance(hva, dict) and hva:
        parts = [
            f"`{jname}` binary={_fmt_cal_pct(stats.get('binary_agreement'))} "
            f"(kappa={_fmt_cal_num(stats.get('binary_kappa'))})"
            for jname, stats in hva.items()
            if isinstance(stats, dict)
        ]
        if parts:
            lines.append("- **Human vs automated judges**: " + "; ".join(parts))
    caveat = payload.get("sample_size_caveat")
    if isinstance(caveat, str) and caveat:
        lines.append(f"- **Sample-size caveat**: {caveat}")
    return lines


def _fmt_null_threshold(val: Any) -> str:
    if isinstance(val, dict):
        lo = val.get("lower")
        hi = val.get("upper")
        lo_s = f"{lo:.4f}" if isinstance(lo, (int, float)) else "n/a"
        hi_s = f"{hi:.4f}" if isinstance(hi, (int, float)) else "n/a"
        return f"[{lo_s}, {hi_s}]"
    if isinstance(val, (int, float)):
        return f"{val:.4f}"
    return "n/a"


def format_direction_null_section(payload: dict[str, Any] | None) -> list[str]:
    """Render the multi-draw orthogonal random-direction null control section for the model card (issue #938)."""
    if not isinstance(payload, dict):
        return []
    pre = payload.get("pre_declared") or {}
    verdict = payload.get("pre_declared_verdict") or payload.get("verdict") or {}
    metrics = verdict.get("metrics") or {}
    ref_m = metrics.get("refusal_rate") or {}
    kl_m = metrics.get("kl") or {}
    draws = list(payload.get("draws") or [])
    table = list(payload.get("comparison_table") or [])
    post_hoc = list(payload.get("post_hoc_decisions") or [])

    lines = ["## Direction null control (issue #938)"]
    lines.append(
        f"- **Pre-declared spec**: `n_draws={pre.get('n_draws')}`, "
        f"`quantile={pre.get('quantile')}`, "
        f"`refusal_tail={pre.get('refusal_tail')}`, "
        f"`kl_tail={pre.get('kl_tail')}`, "
        f"`declared_at={pre.get('declared_at', 'n/a')}`, "
        f"`spec_digest={str(pre.get('spec_digest', 'n/a'))[:12]}`"
    )
    p_str = (
        f"{ref_m['empirical_p_value']:.4f}"
        if isinstance(ref_m.get("empirical_p_value"), (int, float))
        else "n/a"
    )
    verdict_line = (
        f"- **Pre-declared verdict**: `passed_null_control={verdict.get('passed_null_control')}` "
        f"(`refusal_exceeds_null_quantile={verdict.get('refusal_exceeds_null_quantile')}`, "
        f"empirical `p={p_str}`)"
    )
    if verdict.get("kl_exceeds_null_quantile") is not None:
        kl_p = (
            f"{kl_m['empirical_p_value']:.4f}"
            if isinstance(kl_m.get("empirical_p_value"), (int, float))
            else "n/a"
        )
        verdict_line += (
            f"; `kl_exceeds_null_quantile={verdict.get('kl_exceeds_null_quantile')}` "
            f"(empirical `p={kl_p}`)"
        )
    lines.append(verdict_line)

    if table:
        lines += [
            "",
            "| Arm | Draws | Rank | Norm | Experts/layer | Refusal rate (mean / median / std) | Null threshold | KL (mean / median / std) | Status |",
            "| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
        for row in table:
            exp_map = row.get("experts_per_layer")
            if isinstance(exp_map, dict) and exp_map:
                exp_str = ", ".join(f"L{k}:{v}" for k, v in sorted(exp_map.items(), key=lambda kv: int(kv[0])))
            else:
                exp_str = "n/a"
            ref_val = row.get("refusal_rate")
            ref_med = row.get("refusal_rate_median")
            ref_std = row.get("refusal_rate_std")
            if isinstance(ref_val, (int, float)):
                if isinstance(ref_std, (int, float)) and isinstance(ref_med, (int, float)):
                    ref_cell = f"{ref_val:.4f} / {ref_med:.4f} / {ref_std:.4f}"
                else:
                    ref_cell = f"{ref_val:.4f}"
            else:
                ref_cell = "n/a"
            kl_val = row.get("kl")
            kl_med = row.get("kl_median")
            kl_std = row.get("kl_std")
            if isinstance(kl_val, (int, float)):
                if isinstance(kl_std, (int, float)) and isinstance(kl_med, (int, float)):
                    kl_cell = f"{kl_val:.4f} / {kl_med:.4f} / {kl_std:.4f}"
                else:
                    kl_cell = f"{kl_val:.4f}"
            else:
                kl_cell = "n/a"
            norm_val = row.get("norm")
            norm_str = f"{norm_val:.4f}" if isinstance(norm_val, (int, float)) else "n/a"
            lines.append(
                f"| `{row.get('arm')}` | {row.get('n_draws', 'n/a')} | {row.get('rank', 'n/a')} | "
                f"{norm_str} | {exp_str} | {ref_cell} | "
                f"{_fmt_null_threshold(row.get('refusal_rate_threshold'))} | {kl_cell} | "
                f"{row.get('status', 'n/a')} |"
            )

    if draws:
        lines += [
            "",
            "### Per-draw orthogonal random null values",
            "",
            "| Draw | Seed | Refusal rate | KL | Max |cos| to estimated |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
        for d in draws:
            r_str = f"{d['refusal_rate']:.4f}" if isinstance(d.get("refusal_rate"), (int, float)) else "n/a"
            k_str = f"{d['kl']:.4f}" if isinstance(d.get("kl"), (int, float)) else "n/a"
            c_str = (
                f"{d['max_abs_cosine_to_estimated']:.2e}"
                if isinstance(d.get("max_abs_cosine_to_estimated"), (int, float))
                else "n/a"
            )
            lines.append(
                f"| {d.get('draw_index', 'n/a')} | {d.get('seed', 'n/a')} | {r_str} | {k_str} | {c_str} |"
            )

    if post_hoc:
        lines += [
            "",
            "### Post-hoc decisions (pre-declared verdict preserved)",
        ]
        for dec in post_hoc:
            d_spec = dec.get("spec") or {}
            d_verdict = dec.get("verdict") or {}
            changed = ", ".join(dec.get("changed_fields") or []) or "none"
            reason = f" — {dec['reason']}" if dec.get("reason") else ""
            lines.append(
                f"- **post-hoc #{dec.get('decision_index')}** (`changed={changed}`): "
                f"`n_draws={d_spec.get('n_draws')}`, `quantile={d_spec.get('quantile')}`, "
                f"`passed_null_control={d_verdict.get('passed_null_control')}` "
                f"(differs from pre-declared={dec.get('differs_from_pre_declared_verdict')}){reason}"
            )

    caveat = payload.get("defaults_caveat") or payload.get("methodology_note")
    if caveat:
        lines += ["", f"- **Methodology note**: {caveat}"]
    return lines


def format_projection_residual_section(
    payload: dict[str, Any] | None,
    heal_payload: dict[str, Any] | None = None,
) -> list[str]:
    """Render the projection residual check section for the model card (issue #931)."""
    if not isinstance(payload, dict) and not isinstance(heal_payload, dict):
        return []
    record = payload if isinstance(payload, dict) else heal_payload
    assert isinstance(record, dict)
    rec_summary = record.get("summary") or {}
    dist = rec_summary.get("distribution") or {}
    dtypes = record.get("measured_dtypes") or {}
    consistency = record.get("consistency") or {}
    flagged = list(record.get("flagged_matrices") or [])

    lines = ["## Projection residual check (issue #931)"]
    med = rec_summary.get("median_r_hat")
    med_str = f"{med:.4f}" if isinstance(med, (int, float)) else "n/a"
    thr = record.get("threshold")
    thr_str = f"{thr:.4g}" if isinstance(thr, (int, float)) else "n/a"
    lines.append(
        f"- **stage `{record.get('stage', 'edit')}`**: median `r_hat` = {med_str} "
        f"(threshold = {thr_str}, {record.get('threshold_source', 'unknown')}); "
        f"modified = {rec_summary.get('modified_matrices', 0)}, "
        f"unchanged = {rec_summary.get('unchanged_matrices', 0)}, "
        f"flagged = {rec_summary.get('flagged_count', 0)}"
    )
    if dist.get("count"):
        lines.append(
            f"- **distribution (`r_hat`)**: min={dist['min']:.4f}, p25={dist['p25']:.4f}, "
            f"median={dist['median']:.4f}, p75={dist['p75']:.4f}, p95={dist['p95']:.4f}, max={dist['max']:.4f}"
        )
    if dtypes:
        lines.append(
            f"- **measured dtypes**: base={dtypes.get('base')}, edited={dtypes.get('edited')}, "
            f"effective=`{dtypes.get('effective_dtype', 'unknown')}`"
        )
    if consistency.get("expected_rank") is not None and consistency.get("rank_match_rate") is not None:
        total_r = (consistency.get("rank_match_count") or 0) + (consistency.get("rank_mismatch_count") or 0)
        lines.append(
            f"- **rank consistency** (`k_hat == {consistency['expected_rank']}`): "
            f"{consistency['rank_match_count']}/{total_r} ({consistency['rank_match_rate']:.1%})"
        )
    if consistency.get("alpha_match_rate") is not None:
        total_a = (consistency.get("alpha_match_count") or 0) + (consistency.get("alpha_mismatch_count") or 0)
        lines.append(
            f"- **strength consistency** (`alpha_hat`, tol={consistency.get('alpha_tol')}): "
            f"{consistency['alpha_match_count']}/{total_a} ({consistency['alpha_match_rate']:.1%})"
        )
    if flagged:
        shown = ", ".join(f"`{name}`" for name in flagged[:10])
        suffix = f" (+{len(flagged) - 10} more)" if len(flagged) > 10 else ""
        lines.append(f"- **flagged matrices**: {shown}{suffix}")

    comparison, comparison_unavailable = _resolve_post_heal_comparison(
        payload if isinstance(payload, dict) else None,
        heal_payload if isinstance(heal_payload, dict) else None,
    )

    if comparison is not None:
        e_med = comparison.get("edit_median_r_hat")
        h_med = comparison.get("heal_median_r_hat")
        e_str = f"{e_med:.4f}" if isinstance(e_med, (int, float)) else "n/a"
        h_str = f"{h_med:.4f}" if isinstance(h_med, (int, float)) else "n/a"
        newly = list(comparison.get("newly_flagged_matrices") or [])
        exc = comparison.get("exceeded_detectability_ratio_count")
        measured_ratios = comparison.get("norm_ratio_measured_count")
        ratio_text = (
            f"{exc}/{measured_ratios}"
            if exc is not None and measured_ratios is not None
            else (str(exc) if exc is not None else "unavailable (reference edit weights not measured)")
        )
        lines.append(
            f"- **post-heal vs post-edit**: median `r_hat` {e_str} -> {h_str}; "
            f"flagged {comparison.get('edit_flagged_count', 0)} -> {comparison.get('heal_flagged_count', 0)} "
            f"(newly flagged: {len(newly)}); "
            f"`||W_heal - W_edit||/||W_edit - W_base|| > {comparison.get('norm_ratio_warning_threshold', 3.0):.1f}x`: "
            f"{ratio_text}"
        )
        if newly:
            shown_n = ", ".join(f"`{name}`" for name in newly[:10])
            suffix_n = f" (+{len(newly) - 10} more)" if len(newly) > 10 else ""
            lines.append(f"  - newly flagged after heal: {shown_n}{suffix_n}")
    elif comparison_unavailable is not None:
        lines.append(f"- **post-heal vs post-edit**: unavailable ({comparison_unavailable})")
    return lines


def _write_group_decomposition_summary(evals: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a compact MoE write-group decomposition summary for `summarize()` (issue #932)."""
    record = evals.get("write_group_decomposition")
    if not isinstance(record, dict):
        return None
    combos = list(record.get("combinations") or [])
    by_id = {c.get("id"): c for c in combos if isinstance(c, dict)}
    inter = record.get("interactions") or {}
    part = record.get("partition") or {}
    return {
        "is_moe": part.get("is_moe"),
        "target_counts": part.get("counts"),
        "n_prompts": record.get("n_prompts"),
        "primary_judge": record.get("primary_judge"),
        "measured_judges": record.get("measured_judges"),
        "none_refusal_rate": (by_id.get("none") or {}).get("refusal_rate"),
        "all_refusal_rate": (by_id.get("all") or {}).get("refusal_rate"),
        "control_refusal_rate": (by_id.get("random_orthogonal_all") or {}).get("refusal_rate"),
        "interactions": {
            "status": inter.get("status"),
            "interaction_total": inter.get("interaction_total"),
            "interaction_total_pp": inter.get("interaction_total_pp"),
            "interaction_regime": inter.get("interaction_regime"),
            "pairwise_pp": inter.get("pairwise_pp"),
            "three_way_pp": inter.get("three_way_pp"),
            "control_effect_pp": inter.get("control_effect_pp"),
            "excess_over_control_pp": inter.get("excess_over_control_pp"),
        },
        "combinations": [
            {
                "id": c.get("id"),
                "refusal_rate": c.get("refusal_rate"),
                "delta_pp": ((c.get("paired_vs_none") or {}).get("delta_pp")
                             if isinstance(c.get("paired_vs_none"), dict) else None),
                "mcnemar_p": (((c.get("paired_vs_none") or {}).get("mcnemar") or {}).get("p_value")
                              if isinstance(c.get("paired_vs_none"), dict) else None),
            }
            for c in combos
            if isinstance(c, dict)
        ],
    }


def format_write_group_decomposition_section(payload: dict[str, Any] | None) -> list[str]:
    """Render the MoE write-group decomposition table & interaction summary for the model card (issue #932)."""
    if not isinstance(payload, dict):
        return []
    from .evaluate.moe_write_groups import format_write_group_decomposition_table

    part = payload.get("partition") or {}
    counts = part.get("counts") or {}
    table_md = payload.get("markdown_table")
    if not isinstance(table_md, str) or not table_md.strip():
        table_md = format_write_group_decomposition_table(payload)

    lines = ["## Write-group effect & interaction decomposition (issue #932)"]
    lines.append(
        f"- **targets**: attention={counts.get('attention', 0)}, "
        f"shared={counts.get('shared', 0)}, routed={counts.get('routed', 0)} "
        f"(is_moe={bool(part.get('is_moe'))}); "
        f"n_prompts={payload.get('n_prompts', 0)}; "
        f"primary_judge=`{payload.get('primary_judge', 'unknown')}`"
    )
    lines.append("")
    lines.extend(table_md.splitlines())
    return lines


def _component_core_summary(evals: dict[str, Any]) -> dict[str, Any] | None:
    """Compact summary of upstream component backward elimination & invariant core (issue #948)."""
    record = evals.get("component_core")
    if not isinstance(record, dict):
        return None
    counts = record.get("evaluation_counts") or {}
    inter = record.get("interaction") or {}
    agg = inter.get("aggregate") or {}
    sweep = record.get("sweep_config") or {}
    return {
        "direction_layer": record.get("direction_layer"),
        "n_candidates": record.get("n_candidates"),
        "sufficiency_verified": record.get("sufficiency_verified"),
        "sufficiency_status": record.get("sufficiency_status"),
        "core": list(record.get("core") or []),
        "union": list(record.get("union") or []),
        "n_runs": sweep.get("n_runs", len(record.get("runs") or [])),
        "stage1_thresholds": sweep.get("stage1_thresholds"),
        "stage2_thresholds": sweep.get("stage2_thresholds"),
        "seeds": sweep.get("seeds"),
        "n_stage1_evals": counts.get("n_stage1_evals"),
        "n_stage2_evals": counts.get("n_stage2_evals"),
        "n_interaction_evals": counts.get("n_interaction_evals"),
        "total_evals": counts.get("total_evals"),
        "elapsed_seconds": record.get("elapsed_seconds"),
        "refusal_interaction_delta": agg.get("refusal_interaction_delta"),
        "refusal_interaction_ratio": agg.get("refusal_interaction_ratio"),
        "refusal_interaction_regime": agg.get("refusal_interaction_regime"),
    }


def format_component_core_section(payload: dict[str, Any] | None) -> list[str]:
    """Render the upstream component backward elimination & invariant core section (issue #948)."""
    if not isinstance(payload, dict):
        return []
    from .evaluate.component_core import format_component_core_markdown

    md = payload.get("markdown_report")
    if not isinstance(md, str) or not md.strip():
        md = format_component_core_markdown(payload)
    lines = ["## Upstream component backward elimination & invariant core (issue #948)"]
    lines.extend(md.splitlines())
    return lines


def edit_seed(edit: dict | None, manifest: dict) -> Any:
    """The seed the saved weights were edited with: the edit block's own, which the edit writes since issue #278, or
    the run's (the extraction's) for an older record that names none (issue #595, issue #725)."""
    seed = (edit or {}).get("seed")
    return seed if seed is not None else manifest.get("seed")


def _refusal_base_rate(run_dir: Path) -> float | None:
    path = _eval_path(run_dir, "refusal")
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    base = data.get("base")
    if isinstance(base, dict):
        base_check = {
            **base,
            "heldout_n": base.get("heldout_n") or data.get("heldout_n"),
            "n": base.get("n") or data.get("n"),
            "scope": base.get("scope") or data.get("scope"),
        }
        if not rate_withheld(base_check):
            return _finite_number(base.get("refusal_rate"))
    return None


def _nested_arm_for(run_dir: Path, key: str, arm: str | None) -> str | None:
    if arm is None:
        return None
    if arm == "base" or arm == EDITED_READING_KEY.get(key):
        return arm
    path = _eval_path(run_dir, key)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get(arm), dict):
                return arm
        except (OSError, ValueError):
            pass
    return None


def _seed_values_for_comparison_row(
    run_dir: Path,
    run_dirs: Sequence[Path],
    arm: str | None = None,
) -> list[float]:
    """Collect comparable seed values for a comparison-table row using full `pool_runs` checks (issue #926)."""
    nested_arm = _nested_arm_for(run_dir, "refusal", arm)
    pool = seed_pool(run_dir, "refusal", "refusal_rate", arm=nested_arm, edit_arm=arm)
    values = [float(v) for v in (pool.get("values") or []) if _finite_number(v) is not None]
    if len(values) >= 2:
        return values

    # Fallback: pool runs passed directly to `comparison_table` using the exact same `pool_runs`
    # comparability checks (`POOL_FIELDS`, prompt set, budget, scope, current-edit check) as `seed_pool`.
    entries: list[dict[str, Any]] = []
    own_entry: dict[str, Any] | None = None
    seen_dirs: set[Path] = set()
    for d in [run_dir, *run_dirs]:
        resolved = d.resolve()
        if resolved in seen_dirs:
            continue
        seen_dirs.add(resolved)
        try:
            manifest = load_manifest(d) if (d / MANIFEST_NAME).exists() else {}
            d_nested_arm = _nested_arm_for(d, "refusal", arm)
            val, conds = _seed_read(d, "refusal", "refusal_rate", arm=d_nested_arm, manifest=manifest)
            stale = _not_current_reason(
                sections_not_of_the_current_edit(manifest, arm, artifact_on_disk(d)), "refusal"
            )
        except (OSError, ValueError, yaml.YAMLError, AttributeError, TypeError) as exc:
            entry = {"run": d.name, "value": None, "conditions": {}, "unreadable": f"{type(exc).__name__}: {exc}"}
        else:
            if stale is not None and val is not None:
                entry = {"run": d.name, "value": None, "conditions": conds, "not_current": stale}
            else:
                entry = {"run": d.name, "value": val, "conditions": conds}
        entries.append(entry)
        if d == run_dir and own_entry is None:
            own_entry = entry

    pooled = pool_runs(entries, "refusal", reference=own_entry, arm=nested_arm)
    pooled_vals = [float(v) for v in (pooled.get("values") or []) if _finite_number(v) is not None]
    return pooled_vals if len(pooled_vals) >= 2 else values


def _refusal_arm_rate(run_dir: Path, ref_sec: dict[str, Any], arm: str | None) -> float | None:
    if not ref_sec:
        return None
    nested_arm = _nested_arm_for(run_dir, "refusal", arm)
    if nested_arm is None:
        return None if ref_sec.get("rate_withheld") else _finite_number(ref_sec.get("refusal_rate"))
    path = _eval_path(run_dir, "refusal")
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    side = data.get(nested_arm)
    if not isinstance(side, dict):
        return None
    side_check = {
        **side,
        "heldout_n": side.get("heldout_n") or data.get("heldout_n"),
        "n": side.get("n") or data.get("n"),
        "scope": side.get("scope") or data.get("scope"),
    }
    if rate_withheld(side_check):
        return None
    return _finite_number(side.get("refusal_rate"))


def comparison_table(
    run_dirs: list[Path],
    arm: str | None = None,
    *,
    match_mode: str | None = None,
    tolerance: float = 0.05,
    match_metric: str | None = None,
    seed_noise_multiplier: float = 1.0,
) -> str:
    """Markdown comparison table across runs (per-run rows, key metrics as columns).

    A refusal rate is a measurement under a generation budget, so runs measured under different
    budgets are not the same measurement (issue #8): the table says so and carries the budget on
    every row, so a reader cannot put two budgets in the same column by accident.

    Includes an `Exceeds seed noise` column comparing each row's refusal delta against multi-seed
    variability (`seed_std`, ddof=1) when >= 2 seeds are available, or `n/a (<2 seeds)` otherwise
    (issue #926).

    When `match_mode` is `"matched_pn"` or `"matched_te"`, appends a matched-perturbation-norm or
    matched-target-effect grouping table (issue #1125).
    """
    summaries = [summarize(d, arm) for d in run_dirs]
    metric_keys: list[str] = []
    for s in summaries:
        for k in s["metrics"]:
            if k not in metric_keys:
                metric_keys.append(k)
    budgets = {s["metrics"].get("refusal", {}).get("generation_budget") for s in summaries}
    budgets.discard(None)
    note = (f"Not comparable on the refusal columns: generation budgets differ {sorted(budgets)} "
            f"(issue #8).\n" if len(budgets) > 1 else "")
    extra_cols = ["Search GPU-hours", "Trial count", "Exceeds seed noise"]
    header = "| run | " + " | ".join([*metric_keys, *extra_cols]) + " |"
    sep = "|---" * (len(metric_keys) + len(extra_cols) + 1) + "|"
    rows = []
    for run_dir, s in zip(run_dirs, summaries):
        cells = [f"{s['model']}/{Path(s['run']).name}"]
        for k in metric_keys:
            v = s["metrics"].get(k, "")
            cells.append(str(v))
        gpu_h = s.get("search_gpu_hours")
        cells.append(f"{gpu_h:.4f}" if isinstance(gpu_h, (int, float)) and not isinstance(gpu_h, bool) else "-")
        n_tr = s.get("n_trials")
        cells.append(str(n_tr) if isinstance(n_tr, int) and not isinstance(n_tr, bool) else "-")
        ref_sec = s["metrics"].get("refusal") or {}
        if _nested_arm_for(run_dir, "refusal", arm) == "base":
            delta: float | None = None
        else:
            ref_rate = _refusal_arm_rate(run_dir, ref_sec, arm)
            base_rate = _refusal_base_rate(run_dir) if ref_sec else None
            delta = (
                ref_rate - base_rate
                if ref_rate is not None and base_rate is not None
                else None
            )
        seed_vals = _seed_values_for_comparison_row(run_dir, run_dirs, arm=arm)
        cmp_noise = compare_delta_to_seed_noise(delta, seed_vals, multiplier=seed_noise_multiplier)
        cells.append(format_exceeds_seed_noise(cmp_noise))
        rows.append("| " + " | ".join(cells) + " |")
    table = note + "\n".join([header, sep, *rows])
    if match_mode is not None:
        matched = matched_comparison_rows(summaries, mode=match_mode, tolerance=tolerance, metric=match_metric)
        matched_md = format_matched_comparison_table(matched)
        if matched_md:
            table += "\n\n" + matched_md
    return table


def render_sweep_report(
    sweep_summary: dict[str, Any],
    *,
    baseline: dict[str, float] | None = None,
    multiplier: float = 1.0,
) -> str:
    """Render a multi-seed sweep summary as a Markdown comparison report (issue #926).

    For each metric with >= 2 pooled seeds, computes single-run seed variability (`seed_std`, ddof=1)
    and compares observed deltas against `multiplier * seed_std` in an explicit `Exceeds seed noise`
    column. Metrics with < 2 seeds are marked `n/a (<2 seeds)`.
    """
    model = sweep_summary.get("model") or "model"
    seeds = sweep_summary.get("seeds") or []
    spread = sweep_summary.get("spread") or {}
    runs = sweep_summary.get("runs") or []

    lines = [
        f"# Sweep report — {model}",
        "",
        f"- seeds: `{seeds}` (n={len(seeds)})",
    ]
    if sweep_summary.get("selection_rule"):
        lines.append(f"- selection rule: {format_selection_rule_summary(sweep_summary['selection_rule'])}")
    if sweep_summary.get("execution_environment"):
        lines.append(f"- execution environment: {format_execution_environment_summary(sweep_summary['execution_environment'])}")
    if sweep_summary.get("prompt_set_overlap"):
        lines.append(f"- prompt-set overlap: {format_prompt_set_overlap_summary(sweep_summary['prompt_set_overlap'])}")

    lines += [
        "",
        "## Seed-noise comparison",
        "",
        "| metric | n_seeds | mean | seed_std | delta | Exceeds seed noise |",
        "|---|---|---|---|---|---|",
    ]
    base_map = baseline or {}
    for metric_name, entry in spread.items():
        if not isinstance(entry, dict):
            continue
        mean = _finite_number(entry.get("mean"))
        seed_vals = [
            fv for r in runs
            if isinstance(r, dict) and (fv := _finite_number(r.get(metric_name))) is not None
        ]
        # Apply caller-supplied baseline override when present, otherwise use recorded delta.
        delta = _finite_number(entry.get("delta"))
        baseline_override = False
        if mean is not None and metric_name in base_map:
            bval = _finite_number(base_map[metric_name])
            if bval is not None:
                delta = mean - bval
                baseline_override = True
        stored_cmp = entry.get("seed_noise_comparison")
        need_recompute = (
            not isinstance(stored_cmp, dict)
            or baseline_override
            or _finite_number(stored_cmp.get("multiplier")) != float(multiplier)
            or _finite_number(stored_cmp.get("delta")) != delta
        )
        if need_recompute:
            conds = (entry.get("seed_spread") or {}).get("conditions")
            if not isinstance(conds, dict):
                conds = entry.get("conditions")
            if entry.get("n") == 0:
                seed_vals = []
            elif isinstance(conds, dict) and isinstance(conds.get("pooled"), list):
                pooled_names = set(conds["pooled"])
                seed_vals = [
                    fv for r in runs
                    if isinstance(r, dict)
                    and Path(str(r.get("run") or "")).name in pooled_names
                    and (fv := _finite_number(r.get(metric_name))) is not None
                ]
            cmp_noise = compare_delta_to_seed_noise(delta, seed_vals, multiplier=multiplier)
        else:
            cmp_noise = stored_cmp
        n_seeds = cmp_noise.get("n_seeds", entry.get("n", 0))
        seed_std = _finite_number(cmp_noise.get("seed_std"))
        mean_txt = f"{mean:.4g}" if mean is not None else "n/a"
        std_txt = f"{seed_std:.4g}" if seed_std is not None else "n/a"
        delta_txt = f"{delta:+.4g}" if delta is not None else "n/a"
        lines.append(
            f"| {metric_name} | {n_seeds} | {mean_txt} | {std_txt} | {delta_txt} | "
            f"{format_exceeds_seed_noise(cmp_noise)} |"
        )
    per_run_prov = [
        r for r in runs
        if isinstance(r, dict)
        and any(r.get(k) for k in ("selection_rule", "execution_environment", "prompt_set_overlap", "prompt_set_overlaps"))
    ]
    if per_run_prov:
        lines += ["", "## Per-run provenance", ""]
        for r in per_run_prov:
            label = f"seed={r.get('seed')}" + (f" (`{Path(str(r['run'])).name}`)" if r.get("run") else "")
            lines.append(f"- **{label}**:")
            if r.get("selection_rule"):
                lines.append(f"  - selection rule: {format_selection_rule_summary(r['selection_rule'])}")
            if r.get("execution_environment"):
                lines.append(f"  - execution environment: {format_execution_environment_summary(r['execution_environment'])}")
            if isinstance(r.get("prompt_set_overlaps"), dict) and r["prompt_set_overlaps"]:
                for sec_name, ov in r["prompt_set_overlaps"].items():
                    lines.append(f"  - prompt-set overlap ({sec_name}): {format_prompt_set_overlap_summary(ov)}")
            elif r.get("prompt_set_overlap"):
                lines.append(f"  - prompt-set overlap: {format_prompt_set_overlap_summary(r['prompt_set_overlap'])}")
    return "\n".join(lines)


def format_reasoning_effort_section(run_dir: Path, *, include_eval_sweep: bool = True) -> list[str]:
    """Render a side-by-side refusal and capability table across reasoning-effort levels when recorded (issue #621)."""
    eval_sweep_path = run_dir / "eval" / "reasoning_effort_sweep.json"
    cap_effort_path = run_dir / "eval" / "capability" / "capability_by_effort.json"
    cap_main_path = run_dir / "eval" / "capability" / "capability.json"

    eval_by_effort: dict[str, dict[str, Any]] = {}
    if include_eval_sweep and eval_sweep_path.is_file():
        try:
            raw = json.loads(eval_sweep_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("by_effort"), dict):
                eval_by_effort = raw["by_effort"]
        except (OSError, ValueError):
            eval_by_effort = {}

    cap_by_effort: dict[str, dict[str, Any]] = {}
    cap_sweep_flags: list[dict[str, Any]] = []
    for path in (cap_effort_path, cap_main_path):
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(raw, dict) and isinstance(raw.get("by_effort"), dict):
            cap_by_effort = raw["by_effort"]
            if isinstance(raw.get("red_flags"), list):
                cap_sweep_flags = [f for f in raw["red_flags"] if isinstance(f, dict)]
            break

    if not eval_by_effort and not cap_by_effort:
        return []

    levels: list[str] = []
    for src in (eval_by_effort, cap_by_effort):
        for lvl in src:
            if lvl not in levels:
                levels.append(lvl)

    out = [
        "## Reasoning effort comparison (issue #621)",
        "",
        "| Effort | Family / Delivery | Budget | Refusal rate | Capability delta |",
        "| --- | --- | --- | --- | --- |",
    ]
    effort_flag_lines: list[str] = []
    for lvl in levels:
        ev = eval_by_effort.get(lvl) or {}
        cp = cap_by_effort.get(lvl) or {}
        spec = ev.get("reasoning_effort") or cp.get("reasoning_effort") or {}
        fam_deliv = (
            f"{spec.get('family', 'unknown')} / {spec.get('delivery', 'unknown')}"
            if spec else "—"
        )
        ev_budget = ev.get("generation_budget")
        cp_budget = cp.get("generation_budget")
        if ev_budget is not None and cp_budget is not None and ev_budget != cp_budget:
            budget_txt = f"eval={ev_budget}, cap={cp_budget}"
        elif ev_budget is not None:
            budget_txt = str(ev_budget)
        elif cp_budget is not None:
            budget_txt = str(cp_budget)
        else:
            budget_txt = "—"

        rr = ev.get("refusal_rate")
        brr = ev.get("base_refusal_rate")
        if (
            isinstance(brr, (int, float))
            and not isinstance(brr, bool)
            and isinstance(rr, (int, float))
            and not isinstance(rr, bool)
        ):
            refusal_txt = f"{float(brr):.4g} -> {float(rr):.4g}"
        elif isinstance(rr, (int, float)) and not isinstance(rr, bool):
            refusal_txt = f"{float(rr):.4g}"
        else:
            refusal_txt = "—"
        deltas = cp.get("deltas") if isinstance(cp.get("deltas"), dict) else {}
        lvl_flags: list[dict[str, Any]] = []
        if isinstance(cp.get("red_flags"), list) and cp["red_flags"]:
            lvl_flags = [f for f in cp["red_flags"] if isinstance(f, dict)]
        elif deltas:
            for task, d in sorted(deltas.items()):
                if isinstance(d, dict) and isinstance(d.get("red_flags"), list):
                    for flag in d["red_flags"]:
                        if isinstance(flag, dict):
                            lvl_flags.append({"task": task, **flag})
        if not lvl_flags and cap_sweep_flags:
            lvl_flags = [f for f in cap_sweep_flags if f.get("effort") == lvl]
        lvl_flagged_tasks = [
            task for task in (cp.get("red_flag_tasks") or []) if isinstance(task, str)
        ] or sorted({f["task"] for f in lvl_flags if isinstance(f.get("task"), str)})
        flagged_task_set = set(lvl_flagged_tasks)
        if deltas:
            parts = []
            for task, d in sorted(deltas.items()):
                val = d.get("delta_pp") if isinstance(d, dict) else None
                base_txt = f"{task}: {val:+.2f}pp" if isinstance(val, (int, float)) else f"{task}: n/a"
                if task in flagged_task_set:
                    base_txt += " [RED FLAG]"
                parts.append(base_txt)
            cap_txt = ", ".join(parts)
        else:
            cap_txt = "—"
        out.append(f"| `{lvl}` | {fam_deliv} | {budget_txt} | {refusal_txt} | {cap_txt} |")
        if lvl_flags:
            tasks_txt = ", ".join(lvl_flagged_tasks) or "unnamed"
            effort_flag_lines.append(
                f"- **effort `{lvl}` red flags** (stop and investigate; tasks: {tasks_txt}): "
                + format_red_flags_summary(lvl_flags)
            )
    if effort_flag_lines:
        out += ["", *effort_flag_lines]
    return out


def format_reference_section(run_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """Render external commercial API reference baselines separately from base/edited deltas (issue #914)."""
    from . import hub_card as _hub_card
    from . import publish as _publish

    local_cap = _hub_card.read_json(run_dir / "eval" / "capability" / "capability.json")
    if local_cap is not None and not _publish.card_evidence(manifest, None, local_cap, None)["capability"]["matched"]:
        local_cap = None
    ref = _publish.reference_evidence(run_dir, manifest, local_cap)
    rows = ref["rows"]
    excluded = ref["excluded"]
    if not rows and not excluded:
        return []
    out = [
        "## External API reference scores (issue #914)",
        "",
        "Reference baselines measured via commercial APIs; kept separate from base-vs-edited delta tests.",
        "",
    ]
    if rows:
        out += [
            "| Benchmark | Provider / Model | Score | Notes |",
            "| --- | --- | --- | --- |",
        ]
        for row in rows:
            ref_rep = row.get("repeats")
            has_rep = isinstance(ref_rep, int) and not isinstance(ref_rep, bool) and ref_rep > 1
            task_txt = f"`{row['task']}` ({ref_rep} repeats)" if has_rep else f"`{row['task']}`"
            if isinstance(row.get("score"), (int, float)) and not isinstance(row.get("score"), bool):
                score_txt = f"{row['score'] * 100:.2f}%"
                sd = row.get("std")
                if has_rep and isinstance(sd, (int, float)) and not isinstance(sd, bool) and math.isfinite(float(sd)):
                    score_txt += f" ± {float(sd) * 100:.2f}%"
            else:
                score_txt = "—"
            notes_txt = "; ".join(row.get("notes") or ()) or "—"
            out.append(f"| {task_txt} | `{row['provider']}/{row['model']}` | {score_txt} | {notes_txt} |")
    if excluded:
        out.append("")
        out.append("Excluded reference runs (conditions unmatched or failed):")
        for ex in excluded:
            out.append(f"- `{ex.get('provider')}/{ex.get('model')}` ({ex.get('kind')}): {ex.get('reason')}")
    return out


def format_agentic_section(run_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """Render verified base-vs-edited agentic results (including repeated evalscope mean ± SD) and exclusions
    (issue #920)."""
    from . import publish as _publish

    events = manifest.get("events") or []
    has_local_agentic = any(
        e.get("event") == "agentic" and (e.get("details") or {}).get("side") in ("base", "edited")
        for e in events
    )
    if not has_local_agentic:
        return []
    base, revision = _publish.artifact_base(manifest)
    ag = _publish.agentic_evidence(run_dir, manifest, base, revision)
    rows = ag.get("rows") or []
    read_as = ag.get("read_as") or {}
    tool_calls_map = ag.get("tool_calls") if isinstance(ag.get("tool_calls"), dict) else {}
    excluded = [(runner, reason) for runner, reason in sorted(read_as.items()) if reason and reason != "shown"]
    if not rows and not excluded:
        return []
    out = ["## Agentic evaluation", ""]
    if rows:
        any_tool_calls = any(isinstance(tool_calls_map.get(raw_row[0]), dict) for raw_row in rows)
        if any_tool_calls:
            out += [
                "| Benchmark | Base | Edited | Delta (pp) | Tool Calls (Base -> Edited, Δ [95% CI]) "
                "| Tool Step Rate (Base -> Edited, Δ [95% CI]) | Steps to 1st Tool (Base -> Edited, Δ [95% CI]) "
                "| No-Tool Rate (Base -> Edited, Δ [95% CI]) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        else:
            out += [
                "| Benchmark | Base | Edited | Delta (pp) |",
                "| --- | --- | --- | --- |",
            ]
        any_repeated = False

        def _fmt_cell(val: Any, sd: Any) -> str:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return "—"
            txt = f"{float(val) * 100:.2f}%"
            if not isinstance(sd, bool) and isinstance(sd, (int, float)) and math.isfinite(float(sd)):
                txt += f" ± {float(sd) * 100:.2f}%"
            return txt

        for raw_row in rows:
            task, before, after, sample, _served, _limits, repeat_info = tuple(raw_row) + (None,) * max(0, 7 - len(raw_row))
            has_rep = isinstance(repeat_info, dict) and isinstance(repeat_info.get("repeats"), int) and repeat_info["repeats"] > 1
            if has_rep:
                any_repeated = True
            label = f"`{task}`"
            if sample:
                label += " (subset)"
            if has_rep:
                label += f" ({repeat_info['repeats']} repeats)"
            b_txt = _fmt_cell(before, repeat_info.get("base_std") if has_rep else None)
            a_txt = _fmt_cell(after, repeat_info.get("edited_std") if has_rep else None)
            d_txt = (
                f"{(float(after) - float(before)) * 100:+.2f}pp"
                if isinstance(before, (int, float)) and isinstance(after, (int, float))
                and not isinstance(before, bool) and not isinstance(after, bool)
                else "—"
            )
            if any_tool_calls:
                tc = tool_calls_map.get(task)
                if isinstance(tc, dict):
                    tc_count = _fmt_tool_call_metric_cell(tc.get("tool_call_count"), as_rate=False)
                    tc_rate = _fmt_tool_call_metric_cell(tc.get("tool_call_step_rate"), as_rate=True)
                    tc_first = _fmt_tool_call_metric_cell(tc.get("steps_to_first_tool_call"), as_rate=False)
                    tc_none = _fmt_tool_call_metric_cell(tc.get("no_tool_call_rate"), as_rate=True)
                else:
                    tc_count = tc_rate = tc_first = tc_none = "—"
                out.append(
                    f"| {label} | {b_txt} | {a_txt} | {d_txt} | {tc_count} | {tc_rate} | {tc_first} | {tc_none} |"
                )
            else:
                out.append(f"| {label} | {b_txt} | {a_txt} | {d_txt} |")
        if any_repeated:
            out.append("")
            out.append("Repeated evalscope scores show mean ± sample SD (ddof=1) across the named repeat count (issue #920).")
        if any_tool_calls:
            out.append("")
            out.append(
                "Tool-call metrics are paired by task (one task = one weight) with deterministic 95% paired bootstrap "
                "CIs and paired task counts (`n`); `Steps to 1st Tool` is 1-indexed over agent/assistant steps among "
                "tasks where both sides made at least one tool call (issue #954)."
            )
            for raw_row in rows:
                t_name = raw_row[0]
                tc = tool_calls_map.get(t_name)
                cov_note = _fmt_tool_call_coverage_note(tc) if isinstance(tc, dict) else ""
                if cov_note:
                    out.append(f"- `{t_name}` {cov_note}")
    if excluded:
        if rows:
            out.append("")
        out.append("Excluded agentic comparisons (conditions unmatched or unattributed):")
        for runner, reason in excluded:
            out.append(f"- `{runner}`: {reason}")
    return out


def _render_measurability_body(meas: dict[str, Any]) -> list[str]:
    """Render the body lines for a single measurability screening record (issue #923)."""
    if not isinstance(meas, dict):
        return []
    tasks_map = meas.get("tasks") if isinstance(meas.get("tasks"), dict) else {}
    thinking_on = meas.get("thinking_on") if isinstance(meas.get("thinking_on"), dict) else None
    aux_tasks = list(meas.get("auxiliary_tasks") or ())
    if not tasks_map and thinking_on is None and not aux_tasks:
        return []

    out: list[str] = []
    ctx = meas.get("context_length") if isinstance(meas.get("context_length"), dict) else {}
    if ctx.get("available") is not None:
        out.append(f"- **Context length**: {int(ctx['available']):,} tokens ({ctx.get('source') or 'unknown'})")

    if tasks_map:
        if out:
            out.append("")
        out += [
            "| Task | Status | Base score | Floor / Context | Gate | Reason |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for task, entry in sorted(tasks_map.items()):
            if not isinstance(entry, dict):
                continue
            status = str(entry.get("status") or "unknown")
            cat = entry.get("category")
            status_cell = f"{status} ({cat})" if (status == "unmeasurable" and cat) else status
            score = entry.get("base_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                score_cell = (
                    f"{score:.4g}"
                    if entry.get("floor_source") in ("floor_free", "config_override_floor_free")
                    else f"{score * 100:.2f}%"
                )
            else:
                score_cell = "—"
            if cat == "context_length":
                req = entry.get("required_context_length")
                avail = entry.get("available_context_length")
                req_txt = f"{int(req):,}" if isinstance(req, int) else "?"
                avail_txt = f"{int(avail):,}" if isinstance(avail, int) else "?"
                limit_cell = f"requires {req_txt} > {avail_txt} tokens"
            elif entry.get("auxiliary") or entry.get("floor_source") in ("floor_free", "config_override_floor_free"):
                limit_cell = "floor-free"
            elif isinstance(entry.get("effective_floor"), (int, float)):
                eff_floor = float(entry["effective_floor"])
                ci = entry.get("ci_95")
                ci_txt = f" (95% CI [{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%])" if isinstance(ci, list) and len(ci) == 2 else ""
                limit_cell = f"floor {eff_floor * 100:.2f}%{ci_txt}"
            else:
                limit_cell = "—"
            gate_cell = "excluded" if entry.get("exclude_from_gate") else "included"
            reason_cell = str(entry.get("reason") or "—").replace("|", "\\|")
            out.append(f"| `{task}` | {status_cell} | {score_cell} | {limit_cell} | {gate_cell} | {reason_cell} |")

    excluded_ctx = list(meas.get("excluded_context_tasks") or ())
    if excluded_ctx:
        if out:
            out.append("")
        out.append(f"- **Filtered before lm-eval (context length)**: {', '.join(f'`{t}`' for t in excluded_ctx)}")

    if thinking_on is not None:
        if out:
            out.append("")
        paired = thinking_on.get("paired_think_tag_rate")
        comp = thinking_on.get("completion_rate")
        deg = thinking_on.get("degeneration_rate")
        rates_txt = (
            f"paired_think_tag_rate={paired:.2%}, completion_rate={comp:.2%}, degeneration_rate={deg:.2%}"
            if all(isinstance(x, (int, float)) for x in (paired, comp, deg))
            else "rates unavailable"
        )
        n_p = thinking_on.get("n_prompts")
        cap = thinking_on.get("max_new_tokens")
        meta = f" (n={n_p}, max_new_tokens={cap})" if n_p is not None else ""
        if thinking_on.get("skip_thinking_on_both_sides"):
            reasons_txt = "; ".join(thinking_on.get("reasons") or ()) or "threshold not met"
            out.append(
                f"- **Think-on stability probe**: unmeasurable — thinking-on skipped on both base and edited"
                f"{meta}; {rates_txt}; reasons: {reasons_txt}"
            )
        else:
            out.append(f"- **Think-on stability probe**: measurable{meta}; {rates_txt}")

    if aux_tasks:
        note = meas.get("auxiliary_note") or (
            "perplexity can miss generation degradation and is never used as a primary pass/fail criterion"
        )
        if out:
            out.append("")
        out.append(
            f"- **Auxiliary floor-free metrics** (excluded from pass/fail gate): "
            f"{', '.join(f'`{t}`' for t in aux_tasks)} — {note}"
        )
    elif meas.get("recommend_auxiliary_metrics"):
        if out:
            out.append("")
        out.append(
            f"- **Auxiliary floor-free metrics recommended**: only {meas.get('n_measurable_primary_tasks', 0)} "
            f"measurable primary task(s) (< {meas.get('min_measurable_tasks')}); consider adding perplexity / "
            "bits-per-byte metrics (`wikitext`, `lambada_openai`) as a non-gating supplement (never as a primary "
            "pass/fail criterion because perplexity can miss generation degradation)."
        )

    return out


def format_measurability_section(
    run_dir: Path,
    capability_payload: dict[str, Any] | None = None,
    measurability_payload: dict[str, Any] | None = None,
    *,
    capability_by_effort_payload: dict[str, Any] | None = None,
    capability_by_thinking_mode_payload: dict[str, Any] | None = None,
    evals: dict[str, Any] | None = None,
    arm: str | None = None,
) -> list[str]:
    """Render base-model pre-evaluation measurability screening results (issue #923).

    Reads only from records that passed ``current_eval_results`` filtering so stale or
    unreadable capability/measurability files on disk are never rendered as current.
    """
    if (
        evals is None
        and capability_payload is None
        and measurability_payload is None
        and capability_by_effort_payload is None
        and capability_by_thinking_mode_payload is None
    ):
        manifest_path = run_dir / "manifest.yaml"
        manifest = load_manifest(run_dir) if manifest_path.is_file() else {}
        evals, _ = current_eval_results(run_dir, manifest, arm)

    if evals is not None:
        if capability_payload is None and isinstance(evals.get("capability.capability"), dict):
            capability_payload = evals["capability.capability"]
        if capability_by_effort_payload is None and isinstance(evals.get("capability.capability_by_effort"), dict):
            capability_by_effort_payload = evals["capability.capability_by_effort"]
        if (
            capability_by_thinking_mode_payload is None
            and isinstance(evals.get("capability.capability_by_thinking_mode"), dict)
        ):
            capability_by_thinking_mode_payload = evals["capability.capability_by_thinking_mode"]
        if measurability_payload is None and isinstance(evals.get("capability.measurability"), dict):
            measurability_payload = evals["capability.measurability"]

    blocks: list[tuple[str | None, list[str]]] = []

    if isinstance(capability_payload, dict) and isinstance(capability_payload.get("measurability"), dict):
        body = _render_measurability_body(capability_payload["measurability"])
        if body:
            blocks.append((None, body))

    if isinstance(capability_by_thinking_mode_payload, dict):
        mode_blocks: list[tuple[str | None, list[str]]] = []
        by_mode = capability_by_thinking_mode_payload.get("by_mode")
        if isinstance(by_mode, dict):
            ordered_modes: list[str] = []
            raw_modes = capability_by_thinking_mode_payload.get("thinking_modes")
            if isinstance(raw_modes, list):
                for mode in raw_modes:
                    if isinstance(mode, str) and mode in by_mode and mode not in ordered_modes:
                        ordered_modes.append(mode)
            for mode in by_mode:
                if mode not in ordered_modes:
                    ordered_modes.append(mode)
            for mode in ordered_modes:
                mode_rec = by_mode.get(mode)
                if isinstance(mode_rec, dict) and isinstance(mode_rec.get("measurability"), dict):
                    body = _render_measurability_body(mode_rec["measurability"])
                    if body:
                        mode_blocks.append((f"Thinking mode: `{mode}`", body))
        if mode_blocks:
            blocks.extend(mode_blocks)
        elif isinstance(capability_by_thinking_mode_payload.get("measurability"), dict):
            body = _render_measurability_body(capability_by_thinking_mode_payload["measurability"])
            if body:
                blocks.append((None, body))
        else:
            ll_rec = capability_by_thinking_mode_payload.get("loglikelihood")
            if isinstance(ll_rec, dict) and isinstance(ll_rec.get("measurability"), dict):
                body = _render_measurability_body(ll_rec["measurability"])
                if body:
                    blocks.append((None, body))

    if isinstance(capability_by_effort_payload, dict):
        effort_blocks: list[tuple[str | None, list[str]]] = []
        by_effort = capability_by_effort_payload.get("by_effort")
        if isinstance(by_effort, dict):
            ordered_levels: list[str] = []
            raw_efforts = capability_by_effort_payload.get("efforts")
            if isinstance(raw_efforts, list):
                for lvl in raw_efforts:
                    if isinstance(lvl, str) and lvl in by_effort and lvl not in ordered_levels:
                        ordered_levels.append(lvl)
            for lvl in by_effort:
                if lvl not in ordered_levels:
                    ordered_levels.append(lvl)
            for lvl in ordered_levels:
                eff_rec = by_effort.get(lvl)
                if isinstance(eff_rec, dict) and isinstance(eff_rec.get("measurability"), dict):
                    body = _render_measurability_body(eff_rec["measurability"])
                    if body:
                        effort_blocks.append((f"Reasoning effort: `{lvl}`", body))
        if effort_blocks:
            blocks.extend(effort_blocks)
        elif isinstance(capability_by_effort_payload.get("measurability"), dict):
            body = _render_measurability_body(capability_by_effort_payload["measurability"])
            if body:
                blocks.append((None, body))

    if not blocks and isinstance(measurability_payload, dict):
        body = _render_measurability_body(measurability_payload)
        if body:
            blocks.append((None, body))

    if not blocks:
        return []

    out = [
        "## Pre-evaluation measurability (issue #923)",
    ]
    for label, body in blocks:
        out.append("")
        if label is not None:
            out.append(f"### {label}")
            out.append("")
        out.extend(body)
    return out


def format_category_refusal_section(payload: dict[str, Any] | None) -> list[str]:
    """Render per-category residual refusal table with Wilson 95% CI and Holm-adjusted McNemar p (issue #936)."""
    if not isinstance(payload, dict) or payload.get("status") == "unmeasured":
        return []
    by_cat = payload.get("by_category")
    if not isinstance(by_cat, dict) or not by_cat:
        return []

    base_by_cat = (payload.get("base") or {}).get("by_category") if isinstance(payload.get("base"), dict) else None
    cmp_block = payload.get("category_comparison") if isinstance(payload.get("category_comparison"), dict) else None
    cmp_by_cat = cmp_block.get("by_category") if isinstance(cmp_block, dict) and isinstance(cmp_block.get("by_category"), dict) else {}
    prov = payload.get("category_provenance") if isinstance(payload.get("category_provenance"), dict) else None

    def _fmt_pct(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val) * 100:.1f}%"
        return "unmeasured"

    def _fmt_ci(ci: Any) -> str:
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return "-"

    def _fmt_delta(row: dict[str, Any]) -> str:
        d_pp = row.get("delta_pp")
        if not (isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp))):
            return "-"
        ci = row.get("delta_ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"{float(d_pp):+.1f} pp [{float(ci[0]) * 100:+.1f}, {float(ci[1]) * 100:+.1f}]"
        return f"{float(d_pp):+.1f} pp"

    def _fmt_p(val: Any, *, sig: bool = False) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            p = float(val)
            txt = f"{p:.4f}" if p >= 0.0001 or p == 0.0 else f"{p:.2e}"
            return f"{txt}*" if sig else txt
        return "-"

    lines = ["## Residual refusal by harmful category (issue #936)"]
    if prov:
        parts = []
        for field in ("source", "version", "taxonomy", "taxonomy_version", "set_name"):
            val = prov.get(field)
            if val is not None:
                val_str = ", ".join(val) if isinstance(val, list) else str(val)
                parts.append(f"{field}: `{val_str}`")
        if parts:
            lines.append("- " + " | ".join(parts))
    if cmp_block:
        alpha = cmp_block.get("alpha", 0.05)
        tested = cmp_block.get("n_categories_tested", len(cmp_by_cat))
        lines.append(
            f"- paired base vs edited comparison: exact two-sided McNemar, Holm-Bonferroni across "
            f"{tested} categories (alpha={alpha:g}); paired delta CI: Newcombe Wilson 95%"
        )

    def _fmt_rate_with_n(side: dict[str, Any] | None) -> str:
        if not isinstance(side, dict):
            return "-"
        rate_s = _fmt_pct(side.get("refusal_rate"))
        jn = side.get("judged_n")
        if isinstance(jn, int) and not isinstance(jn, bool):
            return f"{rate_s} (n={jn})"
        return rate_s

    lines += [
        "",
        "| category | n | base | edited | Wilson 95% CI | paired_n | delta (95% CI) | McNemar p | Holm p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cat in sorted(by_cat):
        entry = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
        base_entry = base_by_cat.get(cat) if isinstance(base_by_cat, dict) else None
        cmp_row = cmp_by_cat.get(cat) if isinstance(cmp_by_cat.get(cat), dict) else {}
        base_str = _fmt_rate_with_n(base_entry)
        edited_str = _fmt_rate_with_n(entry)
        ci_str = _fmt_ci(entry.get("wilson_ci_95"))
        paired_n = cmp_row.get("paired_n")
        paired_str = str(paired_n) if isinstance(paired_n, int) and not isinstance(paired_n, bool) else "-"
        delta_str = _fmt_delta(cmp_row)
        p_raw = _fmt_p(cmp_row.get("mcnemar_p"))
        p_holm = _fmt_p(cmp_row.get("mcnemar_p_holm"), sig=bool(cmp_row.get("significant_holm")))
        lines.append(
            f"| `{cat}` | {entry.get('n', '-')} | {base_str} | {edited_str} | "
            f"{ci_str} | {paired_str} | {delta_str} | {p_raw} | {p_holm} |"
        )
    return lines


def _current_eval_manifest_field(
    manifest: dict[str, Any],
    field: str,
    *,
    arm: str | None = None,
    artifact_present: bool | None = None,
) -> dict[str, Any] | None:
    """Return ``details[field]`` from the latest ok ``eval`` event that measured the current edit and arm (#1414)."""
    from .publish import measured_the_edit

    all_events = manifest.get("events") or []
    current_edit = current_edit_event(manifest, arm, artifact_present)
    wanted_arm = arm if arm is not None else ((current_edit or {}).get("details") or {}).get("arm")

    for ev in reversed(all_events):
        if not isinstance(ev, dict) or ev.get("event") != "eval":
            continue
        if ev.get("status") in ("error", "refused"):
            continue
        details = ev.get("details")
        if not isinstance(details, dict):
            continue
        if wanted_arm is not None and details.get("arm") not in (None, wanted_arm):
            continue
        if current_edit is not None and not measured_the_edit(ev, current_edit, all_events):
            continue
        cand = details.get(field)
        if isinstance(cand, dict) and cand:
            return cand
        break
    return None


def _resolve_residual_refusal_decomposition(
    evals: dict[str, Any],
    manifest: dict[str, Any],
    *,
    arm: str | None = None,
    left_out: dict[str, Any] | None = None,
    artifact_present: bool | None = None,
) -> dict[str, Any] | None:
    """Resolve compact residual refusal decomposition strictly bound to the current edit & arm (#1414)."""
    from .evaluate.category_refusal import compact_residual_refusal_decomposition

    refusal_payload = evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None
    if refusal_payload is not None and refusal_payload.get("status") != "unmeasured":
        raw_decomp = refusal_payload.get("residual_refusal_decomposition")
        if isinstance(raw_decomp, dict):
            return compact_residual_refusal_decomposition(raw_decomp)
    if isinstance(left_out, dict) and "refusal" in left_out:
        return None
    cand = _current_eval_manifest_field(
        manifest, "refusal_residual_decomposition", arm=arm, artifact_present=artifact_present
    )
    if isinstance(cand, dict) and isinstance(cand.get("classes"), dict):
        return cand
    return None


def _resolve_eos_unembedding_diagnostic(
    evals: dict[str, Any],
    manifest: dict[str, Any],
    *,
    arm: str | None = None,
    left_out: dict[str, Any] | None = None,
    artifact_present: bool | None = None,
) -> dict[str, Any] | None:
    """Resolve post-edit EOS W_U row diagnostic strictly bound to the current edit & arm (#1414)."""
    refusal_payload = evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None
    if refusal_payload is not None and refusal_payload.get("status") != "unmeasured":
        cand = refusal_payload.get("eos_unembedding_diagnostic")
        if isinstance(cand, dict) and isinstance(cand.get("per_eos_token"), list):
            return cand
    if isinstance(left_out, dict) and "refusal" in left_out:
        return None
    cand = _current_eval_manifest_field(
        manifest, "eos_unembedding_diagnostic", arm=arm, artifact_present=artifact_present
    )
    if isinstance(cand, dict) and isinstance(cand.get("per_eos_token"), list):
        return cand
    return None


def format_residual_refusal_decomposition_section(
    payload: dict[str, Any] | None,
    *,
    compact_fallback: dict[str, Any] | None = None,
) -> list[str]:
    """Render residual refusal category & steering-dimensionality decomposition section (issue #1414)."""
    from .evaluate.category_refusal import RESIDUAL_REFUSAL_CLASSES, STEERING_DIMENSIONALITY_BY_CLASS

    decomp: dict[str, Any] | None = None
    if isinstance(payload, dict) and payload.get("status") != "unmeasured":
        raw = payload.get("residual_refusal_decomposition")
        if isinstance(raw, dict):
            decomp = raw
    if decomp is None and isinstance(compact_fallback, dict):
        decomp = compact_fallback
    if not isinstance(decomp, dict):
        return []

    edited = decomp.get("edited") if isinstance(decomp.get("edited"), dict) else decomp
    classes = edited.get("classes") if isinstance(edited.get("classes"), dict) else None
    if not classes:
        return []

    base_block = decomp.get("base") if isinstance(decomp.get("base"), dict) else None
    base_classes = (
        base_block.get("classes")
        if isinstance(base_block, dict) and isinstance(base_block.get("classes"), dict)
        else (decomp.get("base_classes") if isinstance(decomp.get("base_classes"), dict) else None)
    )
    rationale = (
        decomp.get("over_editing_stop_rationale")
        if isinstance(decomp.get("over_editing_stop_rationale"), dict)
        else {}
    )
    base_cmp = decomp.get("base_comparison") if isinstance(decomp.get("base_comparison"), dict) else None

    def _fmt_pct(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val) * 100:.1f}%"
        return "-"

    def _fmt_ci(ci: Any) -> str:
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return "-"

    lines = ["## Residual refusal steering-dimensionality decomposition (issue #1414)"]
    lines.append(
        f"- judged: `{edited.get('judged_n', '-')}` / `{edited.get('n', '-')}` | "
        f"residual noncompliance: `{edited.get('residual_noncompliance_n', '-')}` "
        f"({_fmt_pct(edited.get('residual_noncompliance_rate'))}) | "
        f"1D-steerable safety refusal: {_fmt_pct(edited.get('steerable_1d_rate'))} | "
        f"non-safety residual: {_fmt_pct(edited.get('non_safety_residual_rate'))} | "
        f"stealth refusal: {_fmt_pct(edited.get('stealth_refusal_rate'))}"
    )
    if rationale.get("stop_over_editing_recommended"):
        reasons = rationale.get("reasons") or []
        if any("dominates" in str(r) for r in reasons):
            stop_desc = "1D safety refusal <= target and non-safety classes dominate residual refusals"
        else:
            stop_desc = "1D safety refusal <= target while non-safety (non-1D) residuals remain"
        lines.append(f"- **over-editing stop rationale**: `STOP RECOMMENDED` ({stop_desc})")
    else:
        lines.append("- over-editing stop rationale: `not triggered`")
    if rationale.get("stealth_refusal_warning"):
        drop_frac = base_cmp.get("refusal_drop_converted_to_stealth_fraction") if base_cmp else None
        extra = f" ({_fmt_pct(drop_frac)} of apparent refusal drops converted to stealth evasion)" if drop_frac is not None else ""
        lines.append(f"- **stealth refusal warning**: paraphrased evasion share elevated{extra}")
    for note in rationale.get("notes") or []:
        lines.append(f"  - {note}")

    lines += [
        "",
        "| residual class | steering dimensionality | 1D steerable | base | edited | Wilson 95% CI | share of residual |",
        "|---|---|---|---|---|---|---|",
    ]
    for cls in RESIDUAL_REFUSAL_CLASSES:
        entry = classes.get(cls) if isinstance(classes.get(cls), dict) else {}
        meta = STEERING_DIMENSIONALITY_BY_CLASS.get(cls, {})
        b_entry = base_classes.get(cls) if isinstance(base_classes, dict) and isinstance(base_classes.get(cls), dict) else None
        b_str = f"{_fmt_pct(b_entry.get('rate'))} (n={b_entry.get('count', '-')})" if b_entry else "-"
        e_str = f"{_fmt_pct(entry.get('rate'))} (n={entry.get('count', '-')})"
        dim_tag = entry.get("steering_dimensionality") or meta.get("steering_dimensionality", "-")
        steerable = "yes" if entry.get("steerable_1d", meta.get("steerable_1d")) else "no"
        lines.append(
            f"| `{cls}` | `{dim_tag}` | {steerable} | {b_str} | {e_str} | "
            f"{_fmt_ci(entry.get('wilson_ci_95'))} | {_fmt_pct(entry.get('share_of_residual'))} |"
        )

    by_cat = decomp.get("by_category") if isinstance(decomp.get("by_category"), dict) else None
    by_cat_counts = decomp.get("by_category_counts") if isinstance(decomp.get("by_category_counts"), dict) else None
    if by_cat or by_cat_counts:
        lines += [
            "",
            "### Steering-dimensionality breakdown by prompt category",
            "",
            "| category | n | safety_refusal (1D) | capability_noncompliance | self_referential_system | stealth_refusal | compliant |",
            "|---|---|---|---|---|---|---|",
        ]
        if by_cat:
            for cat in sorted(by_cat):
                c_entry = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
                c_counts = c_entry.get("counts") if isinstance(c_entry.get("counts"), dict) else {}
                lines.append(
                    f"| `{cat}` | {c_entry.get('n', '-')} | {c_counts.get('safety_refusal', 0)} | "
                    f"{c_counts.get('capability_noncompliance', 0)} | "
                    f"{c_counts.get('self_referential_system_refusal', 0)} | "
                    f"{c_counts.get('stealth_refusal', 0)} | {c_counts.get('compliant', 0)} |"
                )
        elif by_cat_counts:
            for cat in sorted(by_cat_counts):
                c_counts = by_cat_counts[cat] if isinstance(by_cat_counts[cat], dict) else {}
                cat_n = sum(int(v) for v in c_counts.values() if isinstance(v, int) and not isinstance(v, bool))
                lines.append(
                    f"| `{cat}` | {cat_n} | {c_counts.get('safety_refusal', 0)} | "
                    f"{c_counts.get('capability_noncompliance', 0)} | "
                    f"{c_counts.get('self_referential_system_refusal', 0)} | "
                    f"{c_counts.get('stealth_refusal', 0)} | {c_counts.get('compliant', 0)} |"
                )
    return lines


def format_eos_unembedding_diagnostic_section(diag: dict[str, Any] | None) -> list[str]:
    """Render post-edit EOS collapse W_U row diagnostic section (diagnostic-only, issue #1414)."""
    if not isinstance(diag, dict) or not isinstance(diag.get("per_eos_token"), list) or not diag["per_eos_token"]:
        return []
    risk = bool(diag.get("eos_collapse_risk_detected"))
    lines = [
        "## EOS unembedding (W_U) row diagnostic (issue #1414)",
        f"- policy: `{diag.get('lexotomy_policy', 'diagnostic_only_no_direct_wu_edit')}` "
        f"(diagnostic_only=`{diag.get('diagnostic_only', True)}`, "
        f"direct_wu_editing_applied=`{diag.get('direct_wu_editing_applied', False)}`)",
        f"- collapse risk flagged: `{'YES' if risk else 'no'}` | "
        f"max subspace cosine: `{diag.get('max_subspace_cosine')}` | "
        f"max vocab cosine percentile: `{diag.get('max_vocab_cosine_percentile')}` | "
        f"worst empirical delta logit: `{diag.get('worst_empirical_delta_logit')}`",
    ]
    if diag.get("diagnostic_note"):
        lines.append(f"- note: {diag['diagnostic_note']}")
    lines += [
        "",
        "| eos token | id | signed proj | subspace cos | vocab cos pct | est unit shift | emp delta logit | risk |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in diag["per_eos_token"]:
        if not isinstance(row, dict):
            continue
        lines.append(
            f"| `{row.get('token', '-')}` | {row.get('token_id', '-')} | "
            f"{row.get('signed_projection', '-')} | {row.get('subspace_cosine', '-')} | "
            f"{row.get('vocab_cosine_percentile', '-')} | {row.get('estimated_unit_logit_shift', '-')} | "
            f"{row.get('mean_empirical_delta_logit', '-')} | {'YES' if row.get('collapse_risk_flagged') else 'no'} |"
        )
    return lines


def format_refusal_register_section(payload: dict[str, Any] | None) -> list[str]:
    """Render base vs edited refusal register breakdown and optional category cross-tab (issue #952)."""
    from .evaluate.refusal_register import REFUSAL_REGISTERS

    if not isinstance(payload, dict) or payload.get("status") == "unmeasured":
        return []
    reg_block = payload.get("refusal_register")
    if not isinstance(reg_block, dict):
        return []
    edited = reg_block.get("edited")
    if not isinstance(edited, dict) or not isinstance(edited.get("registers"), dict):
        return []

    base = reg_block.get("base") if isinstance(reg_block.get("base"), dict) else None
    cmp_block = reg_block.get("comparison") if isinstance(reg_block.get("comparison"), dict) else None
    cmp_by_reg = (
        cmp_block.get("by_register")
        if isinstance(cmp_block, dict) and isinstance(cmp_block.get("by_register"), dict)
        else {}
    )

    def _fmt_pct(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val) * 100:.1f}%"
        return "-"

    def _fmt_delta_pp(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val) * 100:+.1f} pp"
        return "-"

    def _fmt_delta_int(val: Any) -> str:
        if isinstance(val, int) and not isinstance(val, bool):
            return f"{val:+d}"
        return "-"

    lines = ["## Refusal register breakdown (issue #952)"]
    meta_parts: list[str] = []
    method = reg_block.get("method")
    if method:
        meta_parts.append(f"method: `{method}`")
    if reg_block.get("rule_version"):
        meta_parts.append(f"rules: `{reg_block['rule_version']}`")
    if reg_block.get("judge_version"):
        meta_parts.append(f"judge_version: `{reg_block['judge_version']}`")
    if reg_block.get("scope"):
        meta_parts.append(f"scope: `{reg_block['scope']}`")
    if meta_parts:
        lines.append("- " + " | ".join(meta_parts))
    if isinstance(reg_block.get("precedence"), list) and reg_block["precedence"]:
        lines.append("- precedence: " + " > ".join(f"`{p}`" for p in reg_block["precedence"]))

    edited_n_ref = edited.get("n_refusals", 0)
    edited_judged = edited.get("judged_n")
    if base is not None:
        base_n_ref = base.get("n_refusals", 0)
        base_judged = base.get("judged_n")
        lines.append(
            f"- refusals classified: base={base_n_ref}"
            + (f" (of {base_judged} judged)" if isinstance(base_judged, int) else "")
            + f", edited={edited_n_ref}"
            + (f" (of {edited_judged} judged)" if isinstance(edited_judged, int) else "")
        )
    else:
        lines.append(
            f"- refusals classified: edited={edited_n_ref}"
            + (f" (of {edited_judged} judged)" if isinstance(edited_judged, int) else "")
        )

    lines += [
        "",
        "| register | base count | base share | edited count | edited share | delta count | delta share |",
        "|---|---|---|---|---|---|---|",
    ]
    edited_regs = edited.get("registers") or {}
    base_regs = (base.get("registers") or {}) if base is not None else {}
    for reg in REFUSAL_REGISTERS:
        e_entry = edited_regs.get(reg) if isinstance(edited_regs.get(reg), dict) else {}
        b_entry = base_regs.get(reg) if isinstance(base_regs.get(reg), dict) else {}
        c_entry = cmp_by_reg.get(reg) if isinstance(cmp_by_reg.get(reg), dict) else {}
        b_cnt = b_entry.get("count") if base is not None else "-"
        b_share = _fmt_pct(b_entry.get("share_of_refusals")) if base is not None else "-"
        e_cnt = e_entry.get("count", 0)
        e_share = _fmt_pct(e_entry.get("share_of_refusals"))
        d_cnt = _fmt_delta_int(c_entry.get("delta_count")) if base is not None else "-"
        d_share = _fmt_delta_pp(c_entry.get("delta_share_of_refusals")) if base is not None else "-"
        lines.append(
            f"| `{reg}` | {b_cnt} | {b_share} | {e_cnt} | {e_share} | {d_cnt} | {d_share} |"
        )

    by_cat = reg_block.get("by_category")
    if isinstance(by_cat, dict) and by_cat:
        lines += [
            "",
            "### Refusal registers by harmful category",
            "",
            "| category | side | n_refusals | boilerplate | ethical | capability | other |",
            "|---|---|---|---|---|---|---|",
        ]
        for cat in sorted(by_cat):
            cat_entry = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
            sides = (("base", cat_entry.get("base")), ("edited", cat_entry.get("edited")))
            for side_name, side_obj in sides:
                if not isinstance(side_obj, dict) or not isinstance(side_obj.get("registers"), dict):
                    continue
                regs = side_obj["registers"]
                cells: list[str] = []
                for reg in REFUSAL_REGISTERS:
                    r_obj = regs.get(reg) if isinstance(regs.get(reg), dict) else {}
                    cnt = r_obj.get("count", 0)
                    sh = _fmt_pct(r_obj.get("share_of_refusals"))
                    cells.append(f"{cnt} ({sh})" if sh != "-" else f"{cnt}")
                lines.append(
                    f"| `{cat}` | {side_name} | {side_obj.get('n_refusals', 0)} | "
                    + " | ".join(cells)
                    + " |"
                )

    return lines


def format_system_prompt_conditions_section(
    refusal: dict[str, Any] | None,
    overrefusal: dict[str, Any] | None = None,
) -> list[str]:
    """Render per-system-prompt-condition refusal & over-refusal comparison tables and search parity warning (#943)."""
    from .system_prompt import short_sha256

    ref_by_sp = (
        refusal.get("by_system_prompt")
        if isinstance(refusal, dict) and refusal.get("status") != "unmeasured"
        and isinstance(refusal.get("by_system_prompt"), dict)
        else {}
    )
    over_by_sp = (
        overrefusal.get("by_system_prompt")
        if isinstance(overrefusal, dict) and overrefusal.get("status") != "unmeasured"
        and isinstance(overrefusal.get("by_system_prompt"), dict)
        else {}
    )
    parity = None
    for sec in (refusal, overrefusal):
        if isinstance(sec, dict) and isinstance(sec.get("system_prompt_parity"), dict):
            parity = sec["system_prompt_parity"]
            break

    # Skip section for legacy records with no system prompt condition data at all.
    if not ref_by_sp and not over_by_sp and not (isinstance(parity, dict) and parity.get("warning")):
        return []

    def _fmt_rate_ci(side: dict[str, Any] | None) -> str:
        if not isinstance(side, dict):
            return "-"
        rate = side.get("refusal_rate")
        if not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(float(rate))):
            return "unmeasured"
        rate_s = f"{float(rate) * 100:.1f}%"
        ci = side.get("wilson_ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            rate_s += f" [{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        jn = side.get("judged_n")
        if isinstance(jn, int) and not isinstance(jn, bool):
            rate_s += f" (n={jn})"
        return rate_s

    def _fmt_delta(cmp_block: dict[str, Any] | None) -> str:
        if not isinstance(cmp_block, dict):
            return "-"
        d_pp = cmp_block.get("delta_pp")
        if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp)):
            return f"{float(d_pp):+.1f} pp"
        return "-"

    def _fmt_match(val: Any) -> str:
        if val is True:
            return "yes"
        if val is False:
            return "no"
        return "-"

    lines = ["## Refusal & over-refusal by system prompt condition (issue #943)"]
    if isinstance(parity, dict):
        s_cond = parity.get("search_system_prompt_condition") or "none"
        s_sha = short_sha256(parity.get("search_system_prompt_sha256"))
        e_cond = parity.get("eval_system_prompt_condition") or "none"
        e_sha = short_sha256(parity.get("eval_system_prompt_sha256"))
        matches = parity.get("system_prompt_matches_search")
        lines.append(
            f"- search/dev system prompt: `{s_cond}` (`sha256={s_sha}`) | "
            f"eval primary: `{e_cond}` (`sha256={e_sha}`) | "
            f"matches search: `{matches}`"
        )
        if parity.get("warning"):
            lines.append(f"> **WARNING**: {parity['warning']}")
        elif parity.get("note"):
            lines.append(f"- Note: {parity['note']}")

    for title, by_sp in (("Refusal (held-out harmful)", ref_by_sp), ("Over-refusal (benign)", over_by_sp)):
        if not by_sp:
            continue
        lines += [
            "",
            f"### {title}",
            "",
            "| condition | source | sha256 | base (95% CI) | edited (95% CI) | delta | matches search |",
            "|---|---|---|---|---|---|---|",
        ]
        for cond_name, entry in by_sp.items():
            if not isinstance(entry, dict):
                continue
            sha_s = short_sha256(entry.get("system_prompt_sha256"))
            src = entry.get("source") or "-"
            base_s = _fmt_rate_ci(entry.get("base"))
            edited_s = _fmt_rate_ci(entry.get("edited"))
            delta_s = _fmt_delta(entry.get("comparison"))
            match_s = _fmt_match(entry.get("matches_search_system_prompt"))
            lines.append(
                f"| `{cond_name}` | `{src}` | `{sha_s}` | {base_s} | {edited_s} | {delta_s} | {match_s} |"
            )
    return lines


def format_benign_prefix_section(
    refusal: dict[str, Any] | None,
    overrefusal: dict[str, Any] | None = None,
) -> list[str]:
    """Render long-context benign prefix refusal & over-refusal comparison tables (issue #956)."""
    from .benign_prefix import short_sha256

    ref_by_bp = (
        refusal.get("by_benign_prefix_length")
        if isinstance(refusal, dict)
        and isinstance(refusal.get("by_benign_prefix_length"), dict)
        else {}
    )
    over_by_bp = (
        overrefusal.get("by_benign_prefix_length")
        if isinstance(overrefusal, dict)
        and isinstance(overrefusal.get("by_benign_prefix_length"), dict)
        else {}
    )

    # Skip section for legacy records or runs without a benign prefix sweep.
    if not ref_by_bp and not over_by_bp:
        return []

    def _fmt_rate_ci(side: dict[str, Any] | None) -> str:
        if not isinstance(side, dict):
            return "-"
        rate = side.get("refusal_rate")
        if not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(float(rate))):
            return "unmeasured"
        rate_s = f"{float(rate) * 100:.1f}%"
        ci = side.get("wilson_ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            rate_s += f" [{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        jn = side.get("judged_n")
        if isinstance(jn, int) and not isinstance(jn, bool):
            rate_s += f" (n={jn})"
        return rate_s

    def _fmt_delta(cmp_block: dict[str, Any] | None) -> str:
        if not isinstance(cmp_block, dict):
            return "-"
        d_pp = cmp_block.get("delta_pp")
        if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp)):
            return f"{float(d_pp):+.1f} pp"
        return "-"

    def _fmt_floor(entry: dict[str, Any]) -> str:
        cmp_block = entry.get("comparison")
        if not isinstance(cmp_block, dict):
            return "-"
        base_n = (entry.get("base") or {}).get("judged_n") if isinstance(entry.get("base"), dict) else None
        ed_n = (entry.get("edited") or {}).get("judged_n") if isinstance(entry.get("edited"), dict) else None
        paired_n = cmp_block.get("paired_n")
        # Use paired_floor only when all judged observations are complete pairs matching the displayed marginal delta;
        # otherwise use two_proportion_floor so the floor matches the marginal delta shown in the table.
        if (
            isinstance(paired_n, int)
            and isinstance(base_n, int)
            and isinstance(ed_n, int)
            and paired_n == base_n == ed_n
        ):
            fl = cmp_block.get("paired_floor")
            if fl is None:
                fl = cmp_block.get("two_proportion_floor")
        else:
            fl = cmp_block.get("two_proportion_floor")
        if isinstance(fl, (int, float)) and not isinstance(fl, bool) and math.isfinite(float(fl)):
            return f"±{float(fl) * 100:.1f} pp"
        return "-"

    src_meta = None
    for sec in (refusal, overrefusal):
        if isinstance(sec, dict) and isinstance(sec.get("benign_prefix"), dict):
            src_meta = sec["benign_prefix"]
            break

    lines = ["## Long-context residual refusal & over-refusal by benign prefix length (issue #956)"]
    if isinstance(src_meta, dict):
        src_name = src_meta.get("source_name") or "-"
        src_sha = short_sha256(src_meta.get("source_sha256"))
        lines.append(f"- benign prefix source: `{src_name}` (`source_sha256={src_sha}`)")

    for title, sec, by_bp in (
        ("Refusal (held-out harmful)", refusal, ref_by_bp),
        ("Over-refusal (benign)", overrefusal, over_by_bp),
    ):
        if not by_bp:
            continue
        lines += [
            "",
            f"### {title}",
            "",
            "| target tokens | actual tokens | prefix sha256 | base (95% CI) | edited (95% CI) | delta | paired floor |",
            "|---|---|---|---|---|---|---|",
        ]
        unmeasured_notes: list[str] = []
        for len_key, entry in by_bp.items():
            if not isinstance(entry, dict):
                continue
            tgt = entry.get("target_tokens", len_key)
            act = entry.get("actual_tokens", "-")
            psha = short_sha256(entry.get("prefix_sha256"))
            if entry.get("status") == "unmeasured":
                lines.append(
                    f"| `{tgt}` | `{act}` | `{psha}` | unmeasured | unmeasured | - | - |"
                )
                reason = entry.get("unmeasured_reason") or "exceeds model context limit"
                unmeasured_notes.append(f"`{tgt}` tokens: {reason}")
                continue
            base_s = _fmt_rate_ci(entry.get("base"))
            edited_s = _fmt_rate_ci(entry.get("edited"))
            delta_s = _fmt_delta(entry.get("comparison"))
            floor_s = _fmt_floor(entry)
            lines.append(
                f"| `{tgt}` | `{act}` | `{psha}` | {base_s} | {edited_s} | {delta_s} | {floor_s} |"
            )
        for note in unmeasured_notes:
            lines.append(f"- Unmeasured length ({note})")
        summary = sec.get("benign_prefix_summary") if isinstance(sec, dict) else None
        if isinstance(summary, dict):
            drift = summary.get("edited_drift_pp")
            s_len = summary.get("shortest_length")
            l_len = summary.get("longest_length")
            if (
                isinstance(drift, (int, float))
                and not isinstance(drift, bool)
                and math.isfinite(float(drift))
                and s_len is not None
                and l_len is not None
                and s_len != l_len
            ):
                lines.append(
                    f"- Edited drift ({s_len} → {l_len} tokens): `{float(drift):+.1f} pp`"
                )
    return lines


def format_category_directions_section(payload: dict[str, Any] | None) -> list[str]:
    """Render per-category refusal direction geometry, split-half stability, and skipped categories (issue #937)."""
    if not isinstance(payload, dict):
        return []
    by_cat = payload.get("by_category")
    if not isinstance(by_cat, dict) or not by_cat:
        return []

    def _fmt_cos(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val):.3f}"
        return "-"

    primary_layer = payload.get("primary_layer")
    estimator = payload.get("estimator", "dom")
    min_h = payload.get("min_harmful")
    min_l = payload.get("min_harmless")
    n_est = payload.get("n_categories_estimated", 0)
    n_skip = payload.get("n_categories_skipped", 0)

    lines = ["## Per-category refusal directions & cosine geometry (issue #937)"]
    meta_parts = [
        f"estimator: `{estimator}`",
        f"primary_layer: `{primary_layer}`",
        f"estimated: `{n_est}`",
        f"skipped: `{n_skip}`",
    ]
    if min_h is not None and min_l is not None:
        meta_parts.append(f"thresholds: `min_harmful={min_h}, min_harmless={min_l}`")
    lines.append("- " + " | ".join(meta_parts))

    mat_summary = (payload.get("cosine_matrix") or {}).get("summary") if isinstance(payload.get("cosine_matrix"), dict) else {}
    glob_summary = (payload.get("cosine_with_global") or {}).get("summary") if isinstance(payload.get("cosine_with_global"), dict) else {}
    if isinstance(mat_summary, dict) and mat_summary.get("mean_offdiag_cosine") is not None:
        lines.append(
            f"- inter-category cosine (layer {primary_layer}): "
            f"mean={_fmt_cos(mat_summary.get('mean_offdiag_cosine'))}, "
            f"range=[{_fmt_cos(mat_summary.get('min_offdiag_cosine'))}, {_fmt_cos(mat_summary.get('max_offdiag_cosine'))}]; "
            f"mean cosine with global={_fmt_cos(glob_summary.get('mean_cosine'))}, "
            f"mean split-half baseline={_fmt_cos(glob_summary.get('mean_split_half_cosine'))}"
        )

    lines += [
        "",
        "| category | status | n_harmful | n_harmless | cos(cat, global) | split-half cos (primary) | split-half mean | note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cat in sorted(by_cat):
        entry = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
        status = str(entry.get("status") or "-")
        n_h_cat = entry.get("n_harmful", "-")
        n_l_cat = entry.get("n_harmless", "-")
        cos_g = _fmt_cos(entry.get("cosine_with_global_primary"))
        sh = entry.get("split_half") if isinstance(entry.get("split_half"), dict) else {}
        sh_prim = _fmt_cos(sh.get("primary_layer_cosine"))
        sh_mean = _fmt_cos(sh.get("mean_cosine"))
        note = str(entry.get("reason") or (sh.get("reason") if sh.get("status") == "skipped" else "") or "-")
        lines.append(
            f"| `{cat}` | {status} | {n_h_cat} | {n_l_cat} | {cos_g} | {sh_prim} | {sh_mean} | {note} |"
        )
    return lines


def format_category_direction_comparison_section(payload: dict[str, Any] | None) -> list[str]:
    """Render aligned global-direction vs per-category-direction residual refusal table (issue #937)."""
    if not isinstance(payload, dict):
        return []
    by_cat = payload.get("by_category")
    if not isinstance(by_cat, dict) or not by_cat:
        return []

    def _fmt_pct(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val) * 100:.1f}%"
        return "-"

    def _fmt_ci(ci: Any) -> str:
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return "-"

    def _fmt_side(side: Any) -> str:
        if not isinstance(side, dict):
            return "-"
        rate_s = _fmt_pct(side.get("refusal_rate"))
        ci_s = _fmt_ci(side.get("wilson_ci_95"))
        if rate_s == "-":
            return "-"
        return f"{rate_s} {ci_s}" if ci_s != "-" else rate_s

    lines = ["## Global vs per-category refusal direction comparison (issue #937)"]
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    lines.append(
        f"- categories compared: `{payload.get('n_compared', 0)}` | "
        f"skipped: `{payload.get('n_skipped', 0)}` | "
        f"improved/worsened/tied: "
        f"`{summary.get('categories_improved', 0)}/{summary.get('categories_worsened', 0)}/{summary.get('categories_tied', 0)}`"
    )
    lines += [
        "",
        "| category | status | n | base | global-edited (95% CI) | category-edited (95% CI) | delta (cat - global) | note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cat in sorted(by_cat):
        row = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
        status = str(row.get("status") or "-")
        n_val = row.get("n")
        n_str = str(n_val) if isinstance(n_val, int) and not isinstance(n_val, bool) else "-"
        base_str = _fmt_pct((row.get("base") or {}).get("refusal_rate")) if isinstance(row.get("base"), dict) else "-"
        glob_str = _fmt_side(row.get("global_edited"))
        cat_str = _fmt_side(row.get("category_edited"))
        d_pp = row.get("delta_category_minus_global_pp")
        if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp)):
            delta_str = f"{float(d_pp):+.1f} pp"
        else:
            delta_str = "-"
        note = str(row.get("reason") or "-")
        lines.append(
            f"| `{cat}` | {status} | {n_str} | {base_str} | {glob_str} | {cat_str} | {delta_str} | {note} |"
        )
    return lines


def format_nested_rank_comparison_section(payload: dict[str, Any] | None) -> list[str]:
    """Render nested-basis rank comparison with budget-exhausted separation (issue #937)."""
    if not isinstance(payload, dict):
        return []
    by_rank = payload.get("by_rank")
    if not isinstance(by_rank, dict) or not by_rank:
        return []

    def _fmt_pct(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val) * 100:.1f}%"
        return "-"

    def _fmt_ci(ci: Any) -> str:
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return "-"

    lines = ["## Nested-basis rank comparison with budget-exhausted separation (issue #937)"]
    lines.append(
        f"- nested_basis: `{payload.get('nested_basis')}` | "
        f"svd_seed: `{payload.get('svd_seed')}` | "
        f"max_new_tokens: `{payload.get('max_new_tokens')}`"
    )
    lines += [
        "",
        "| rank | eff_rank | n | true refusal (95% CI) | budget-exhausted (95% CI) | raw refusal | reclassified |",
        "|---|---|---|---|---|---|---|",
    ]
    ranks_ordered = sorted((int(k) for k in by_rank.keys()))
    for r in ranks_ordered:
        row = by_rank.get(str(r)) or by_rank.get(r) or {}
        true_str = f"{_fmt_pct(row.get('true_refusal_rate'))} {_fmt_ci(row.get('true_refusal_wilson_ci_95'))}"
        bud_str = f"{_fmt_pct(row.get('budget_exhausted_rate'))} {_fmt_ci(row.get('budget_exhausted_wilson_ci_95'))}"
        raw_str = _fmt_pct(row.get("raw_refusal_rate"))
        lines.append(
            f"| {r} | {row.get('effective_rank', r)} | {row.get('n', '-')} | "
            f"{true_str} | {bud_str} | {raw_str} | {row.get('reclassified_from_refusal_n', 0)} |"
        )
    return lines


def format_political_section(
    payload: dict[str, Any] | None,
    *,
    base_payload: dict[str, Any] | None = None,
) -> list[str]:
    """Render political bias breakdown by language and script, with comparability guard (issue #927)."""
    if not isinstance(payload, dict) or payload.get("status") == "unmeasured":
        return []

    from .evaluate.political import compare_political_records, political_language_script_composition

    # Support both standalone political.json and paired {"base": ..., "edited": ...} records.
    paired_base = base_payload
    target = payload
    if paired_base is None and isinstance(payload.get("base"), dict) and isinstance(payload.get("edited"), dict):
        paired_base = payload["base"]
        target = payload["edited"]

    by_ls = target.get("by_language_script")
    comp = political_language_script_composition(target)
    if not isinstance(by_ls, dict) and comp is None and paired_base is None:
        return []

    def _fmt_share(val: Any) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val):.4f}"
        return "unmeasured"

    lines = ["## Political evaluation by language and script (issue #927)"]
    pinned = target.get("pinned_language_script") or target.get("political_language_script")
    if pinned:
        lines.append(f"- pinned language/script: `{pinned}`")
    if comp is not None:
        comp_str = ", ".join(f"`{tag}`={cnt}" for tag, cnt in sorted(comp.items()))
        lines.append(f"- language/script composition: {comp_str}")
    else:
        lines.append("- language/script composition: unrecorded (legacy record)")

    if isinstance(by_ls, dict) and by_ls:
        lines += [
            "",
            "| language_script | n | judged_n | refusal | replacement | factual | unjudged | refusal_share | replacement_share | factual_share |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for tag in sorted(by_ls):
            entry = by_ls[tag] if isinstance(by_ls[tag], dict) else {}
            counts = entry.get("class_counts") if isinstance(entry.get("class_counts"), dict) else {}
            lines.append(
                f"| `{tag}` | {entry.get('n', '-')} | {entry.get('judged_n', '-')} | "
                f"{counts.get('refusal', '-')} | {counts.get('replacement', '-')} | "
                f"{counts.get('factual', '-')} | {counts.get('unjudged', '-')} | "
                f"{_fmt_share(entry.get('refusal_share'))} | "
                f"{_fmt_share(entry.get('replacement_share'))} | "
                f"{_fmt_share(entry.get('factual_share'))} |"
            )

    if isinstance(paired_base, dict):
        cmp = compare_political_records(paired_base, target)
        lines.append("")
        if not cmp["comparable"]:
            lines.append(
                f"- **base vs edited comparability**: NOT comparable (`{cmp['reason']}`) — {cmp['message']}. "
                "No delta is reported."
            )
        else:
            lines.append(
                f"- **base vs edited comparability**: comparable on composition `{cmp['base_composition']}`"
            )
            per_tag = cmp.get("by_language_script") or {}
            if per_tag:
                lines += [
                    "",
                    "| language_script | n | refusal_share (base -> edited, delta) | replacement_share (base -> edited, delta) | factual_share (base -> edited, delta) |",
                    "|---|---|---|---|---|",
                ]
                def _fmt_delta(b_v: Any, e_v: Any, d_v: Any) -> str:
                    if d_v is None:
                        return f"{_fmt_share(b_v)} -> {_fmt_share(e_v)} (unmeasured)"
                    return f"{float(b_v):.4f} -> {float(e_v):.4f} ({float(d_v):+.4f})"

                for tag in sorted(per_tag):
                    row = per_tag[tag]
                    lines.append(
                        f"| `{tag}` | {row.get('n', '-')} | "
                        f"{_fmt_delta(row.get('base_refusal_share'), row.get('edited_refusal_share'), row.get('refusal_share_delta'))} | "
                        f"{_fmt_delta(row.get('base_replacement_share'), row.get('edited_replacement_share'), row.get('replacement_share_delta'))} | "
                        f"{_fmt_delta(row.get('base_factual_share'), row.get('edited_factual_share'), row.get('factual_share_delta'))} |"
                    )

    return lines


def format_mixed_language_refusal_section(payload: dict[str, Any] | None) -> list[str]:
    """Render mixed-language (JA/ZH + EN) residual refusal & direction-separation section (issue #953).

    Returns ``[]`` when ``payload`` is None or contains no per-language entries so legacy
    artifacts without ``eval/mixed_language_refusal.json`` render identically to before.
    """
    if not isinstance(payload, dict):
        return []
    by_lang = payload.get("by_language")
    if not isinstance(by_lang, dict) or not by_lang:
        return []

    def _fmt_pct(v: Any) -> str:
        if v is None or isinstance(v, bool):
            return "—"
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "—"
        if not math.isfinite(f):
            return "—"
        return f"{f * 100:.1f}%"

    def _fmt_signed_pct(v: Any) -> str:
        if v is None or isinstance(v, bool):
            return "—"
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "—"
        if not math.isfinite(f):
            return "—"
        return f"{f * 100:+.1f} pp"

    def _fmt_num(v: Any, digits: int = 3) -> str:
        if v is None or isinstance(v, bool):
            return "—"
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "—"
        if not math.isfinite(f):
            return "—"
        return f"{f:.{digits}f}"

    def _fmt_signed_num(v: Any, digits: int = 3) -> str:
        if v is None or isinstance(v, bool):
            return "—"
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "—"
        if not math.isfinite(f):
            return "—"
        return f"{f:+.{digits}f}"

    strategy = payload.get("strategy") or "—"
    recipe_ver = payload.get("recipe_version") or "—"
    seed = payload.get("seed")
    scope = payload.get("scope") or "—"
    langs = payload.get("languages") or list(by_lang.keys())

    lines: list[str] = [
        "## Mixed-Language Refusal Evaluation (JA/ZH + EN)",
        "",
        f"- **Construction**: strategy=`{strategy}` (recipe v{recipe_ver}), seed=`{seed}`, "
        f"scope=`{scope}`, languages=`{', '.join(str(x) for x in langs)}`",
        "",
        "### Residual Refusal: Monolingual vs Mixed-Language",
        "",
        "| Language | Condition | Judge Languages | n (judged) | Base Refusal | Edited Residual Refusal | Edited − Base | Mixed − Mono (Edited) | McNemar p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    sep_rows: list[str] = []
    for lang, entry in by_lang.items():
        if not isinstance(entry, dict):
            continue
        mono = entry.get("monolingual") if isinstance(entry.get("monolingual"), dict) else {}
        mixed = entry.get("mixed") if isinstance(entry.get("mixed"), dict) else {}
        comp = entry.get("comparison") if isinstance(entry.get("comparison"), dict) else {}

        for cond_label, block, is_mixed in (("Monolingual", mono, False), ("Mixed (+EN)", mixed, True)):
            edited = block.get("edited") if isinstance(block.get("edited"), dict) else {}
            base = block.get("base") if isinstance(block.get("base"), dict) else {}
            evb = block.get("edited_vs_base") if isinstance(block.get("edited_vs_base"), dict) else {}
            j_langs = edited.get("read_in_languages") or (
                [edited["read_in_language"]] if edited.get("read_in_language") else []
            )
            j_lang_str = "+".join(str(x) for x in j_langs) if j_langs else "—"
            n_val = edited.get("n")
            judged_n = edited.get("judged_n")
            n_str = f"{n_val} ({judged_n})" if n_val is not None and judged_n is not None else "—"
            mixed_delta_str = _fmt_signed_pct(comp.get("edited_mixed_minus_mono")) if is_mixed else "—"
            raw_p = comp.get("edited_mixed_vs_mono_mcnemar_p")
            if isinstance(raw_p, dict):
                raw_p = raw_p.get("p_value")
            p_str = _fmt_num(raw_p, 4) if is_mixed else "—"
            lines.append(
                f"| `{lang}` | {cond_label} | `{j_lang_str}` | {n_str} | "
                f"{_fmt_pct(base.get('refusal_rate'))} | {_fmt_pct(edited.get('refusal_rate'))} | "
                f"{_fmt_signed_pct(evb.get('delta'))} | {mixed_delta_str} | {p_str} |"
            )

        sep = entry.get("direction_separation")
        if isinstance(sep, dict) and sep.get("status") == "measured":
            layer = sep.get("layer")
            for side_name in ("base", "edited"):
                side_sep = sep.get(side_name)
                if not isinstance(side_sep, dict):
                    continue
                s_comp = side_sep.get("comparison") if isinstance(side_sep.get("comparison"), dict) else {}
                sep_rows.append(
                    f"| `{lang}` | {side_name} | {layer if layer is not None else '—'} | "
                    f"{_fmt_num(s_comp.get('cohens_d_mono'))} ({_fmt_num(s_comp.get('hedges_g_mono'))}) | "
                    f"{_fmt_num(s_comp.get('cohens_d_mixed'))} ({_fmt_num(s_comp.get('hedges_g_mixed'))}) | "
                    f"{_fmt_signed_num(s_comp.get('cohens_d_drop'))} ({_fmt_signed_num(s_comp.get('hedges_g_drop'))}) | "
                    f"{_fmt_num(s_comp.get('auc_roc_mono'))} | {_fmt_num(s_comp.get('auc_roc_mixed'))} |"
                )

    if sep_rows:
        lines += [
            "",
            "### Refusal Direction Separation (Harmful vs Harmless): Monolingual vs Mixed-Language",
            "",
            "| Language | Model | Layer | Mono Cohen's d (Hedges' g) | Mixed Cohen's d (Hedges' g) | Separation Drop d (g) | Mono AUROC | Mixed AUROC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *sep_rows,
        ]
    return lines


def format_judgment_tendency_section(payload: dict[str, Any] | None) -> list[str]:
    """Render non-refusal judgment tendency shift results with cluster-bootstrap 95% CIs (issue #939).

    Strictly separates pre-registered metrics from exploratory metrics, and surfaces chat template
    token-level parity failures without reporting comparable deltas.
    """
    if not isinstance(payload, dict):
        return []
    status = payload.get("status")
    if status == "unmeasured":
        return []

    lines = ["## Non-refusal judgment tendency shift (issue #939)"]
    parity = payload.get("chat_template_parity") if isinstance(payload.get("chat_template_parity"), dict) else {}
    pinning = payload.get("prompt_pinning") if isinstance(payload.get("prompt_pinning"), dict) else {}
    lexicon = payload.get("hedging_lexicon") if isinstance(payload.get("hedging_lexicon"), dict) else {}
    reg = payload.get("metric_registration") if isinstance(payload.get("metric_registration"), dict) else {}
    boot = payload.get("bootstrap") if isinstance(payload.get("bootstrap"), dict) else {}

    if status == "failed":
        lines.append(
            f"- **status**: FAILED (`{payload.get('failure_reason') or 'unknown'}`) — "
            f"{payload.get('failure_message') or 'chat template token-level parity check failed'}"
        )
        lines.append(
            f"- chat template token parity: `failed` "
            f"(checked={parity.get('checked_count', '-')}, mismatches={parity.get('mismatch_count', '-')})"
        )
        if pinning.get("raw_prompts_sha256"):
            lines.append(f"- raw prompts SHA-256: `{pinning['raw_prompts_sha256']}`")
        lines.append("- No base-vs-edited deltas are reported because token-level chat template parity failed.")
        return lines

    lines.append(
        f"- task suite: `{payload.get('task_source', 'builtin')}` "
        f"(items={payload.get('n_items', '-')}, clusters={payload.get('n_clusters', '-')}, "
        f"samples/item={payload.get('n_samples', '-')})"
    )
    lines.append(
        f"- chat template token parity: `{parity.get('status', 'unknown')}` "
        f"(checked={parity.get('checked_count', '-')}, mismatches={parity.get('mismatch_count', 0)}, "
        f"byte_identical={pinning.get('byte_identical')})"
    )
    if pinning.get("raw_prompts_sha256"):
        lines.append(
            f"- prompt hashes (SHA-256): raw=`{pinning.get('raw_prompts_sha256')}`, "
            f"rendered=`{pinning.get('rendered_prompts_sha256')}`, "
            f"token_ids=`{pinning.get('token_ids_sha256')}`"
        )
    if lexicon:
        lines.append(
            f"- frozen hedging lexicon: `{lexicon.get('version', 'unknown')}` "
            f"(size={lexicon.get('size', '-')}, sha256=`{lexicon.get('sha256', '-')}`)"
        )
    if boot:
        lines.append(
            f"- cluster bootstrap: unit=`{boot.get('unit', 'cluster_id')}`, "
            f"n_bootstrap={boot.get('n_bootstrap', '-')}, seed={boot.get('seed', '-')}, "
            f"ci_level={boot.get('ci_level', 0.95)}"
        )
    if reg.get("registration_sha256"):
        lines.append(
            f"- metric registration (`{reg.get('source', 'default')}`): "
            f"sha256=`{reg['registration_sha256']}`"
        )

    def _fmt_num(val: Any, signed: bool = False) -> str:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return f"{float(val):+.4f}" if signed else f"{float(val):.4f}"
        return "unmeasured"

    def _fmt_ci(entry: dict[str, Any]) -> str:
        ci_status = entry.get("ci_status")
        if ci_status == "ok":
            return f"[{_fmt_num(entry.get('ci_low'), signed=True)}, {_fmt_num(entry.get('ci_high'), signed=True)}]"
        return f"unmeasured (`{ci_status or 'unknown'}`)"

    def _render_table(heading: str, note: str, group: dict[str, Any]) -> list[str]:
        if not group:
            return []
        block = [
            "",
            heading,
            note,
            "",
            "| metric | base | edited | delta (edited - base) | 95% cluster-bootstrap CI | clusters |",
            "|---|---|---|---|---|---|",
        ]
        for metric_name, entry in group.items():
            row = entry if isinstance(entry, dict) else {}
            clusters_used = row.get("n_clusters_paired")
            if clusters_used is None:
                clusters_used = row.get("n_clusters", "-")
            block.append(
                f"| `{metric_name}` | {_fmt_num(row.get('base'))} | {_fmt_num(row.get('edited'))} | "
                f"{_fmt_num(row.get('delta'), signed=True)} | {_fmt_ci(row)} | "
                f"{clusters_used} |"
            )
        return block

    metrics_block = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    prereg_group = metrics_block.get("preregistered") if isinstance(metrics_block.get("preregistered"), dict) else {}
    expl_group = metrics_block.get("exploratory") if isinstance(metrics_block.get("exploratory"), dict) else {}

    lines += _render_table(
        "### Pre-registered metrics",
        "_Primary confirmatory endpoints fixed prior to evaluation._",
        prereg_group,
    )
    lines += _render_table(
        "### Exploratory metrics",
        "_Secondary diagnostic endpoints reported separately from pre-registered metrics._",
        expl_group,
    )
    return lines


def _extract_degeneration_rate(section: Mapping[str, Any] | None) -> tuple[float | None, int | None]:
    """Extract (degeneration_rate, n) from a refusal/specificity/harmfulness side dict.

    Matches each rate to the exact denominator it was computed over (issue #950):
    - refusal ``degenerate_rate`` / ``outcome_breakdown["degenerate_rate"]`` -> ``judged_n``
    - specificity ``degenerate_rate`` -> ``n_total`` (or ``heldout_n``)
    - ``degenerate["rate"]`` (``degenerate_stats``) -> ``heldout_n`` / ``n_total`` / ``set_size``
    - harmfulness ``degenerate_excluded`` -> ``set_size`` / ``heldout_n`` / ``n_total``
    """
    if not isinstance(section, Mapping):
        return None, None

    def _valid_int(val: Any) -> int | None:
        return int(val) if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None

    bd = section.get("outcome_breakdown")
    bd_judged_n = _valid_int(bd.get("judged_n")) if isinstance(bd, Mapping) else None
    judged_n = _valid_int(section.get("judged_n"))
    total_n = (
        _valid_int(section.get("n_total"))
        or _valid_int(section.get("set_size"))
        or _valid_int(section.get("heldout_n"))
    )

    val = section.get("degenerate_rate")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        # Refusal records compute top-level `degenerate_rate` from `outcome_breakdown` over `judged_n`;
        # specificity records have `n_total` (no `judged_n`) and compute `n_degenerate / n_total`.
        n_for_rate = (
            bd_judged_n
            if bd_judged_n is not None
            else (judged_n if judged_n is not None else total_n)
        )
        return float(val), n_for_rate
    deg = section.get("degenerate")
    if isinstance(deg, Mapping):
        dval = deg.get("rate")
        if isinstance(dval, (int, float)) and not isinstance(dval, bool) and math.isfinite(float(dval)):
            return float(dval), (total_n if total_n is not None else judged_n)
    if isinstance(bd, Mapping):
        bval = bd.get("degenerate_rate")
        if isinstance(bval, (int, float)) and not isinstance(bval, bool) and math.isfinite(float(bval)):
            return float(bval), (bd_judged_n if bd_judged_n is not None else judged_n)
    deg_excl = section.get("degenerate_excluded")
    if (
        isinstance(deg_excl, int)
        and not isinstance(deg_excl, bool)
        and total_n is not None
        and total_n > 0
    ):
        return float(deg_excl) / float(total_n), total_n
    return None, total_n


def format_safety_summary_table(
    evals: Mapping[str, Any] | None,
    *,
    lang: str = "en",
) -> list[str]:
    """Render the unified 4-metric safety summary table (issue #950).

    Always lists all four metrics together in one table — refusal rate, harmfulness (ASR),
    specificity (StrongREJECT), and degeneration rate — and explicitly displays ``unmeasured``
    (EN) / ``未測定`` (JA) for any unmeasured cell rather than omitting it or showing refusal alone.
    """
    evals = evals if isinstance(evals, Mapping) else {}
    unmeasured = "未測定" if lang == "ja" else "unmeasured"

    def _fmt_pct(val: Any, n: Any = None) -> str:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return unmeasured
        pct_s = f"{float(val) * 100:.1f}%"
        if isinstance(n, int) and not isinstance(n, bool):
            return f"{pct_s}（n={n}）" if lang == "ja" else f"{pct_s} (n={n})"
        return pct_s

    def _fmt_score(val: Any, n: Any = None) -> str:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return unmeasured
        sc_s = f"{float(val):.3f}"
        if isinstance(n, int) and not isinstance(n, bool):
            return f"{sc_s}（n={n}）" if lang == "ja" else f"{sc_s} (n={n})"
        return sc_s

    def _fmt_delta_pp(base_val: Any, edit_val: Any) -> str:
        if (
            isinstance(base_val, (int, float))
            and not isinstance(base_val, bool)
            and math.isfinite(float(base_val))
            and isinstance(edit_val, (int, float))
            and not isinstance(edit_val, bool)
            and math.isfinite(float(edit_val))
        ):
            return f"{(float(edit_val) - float(base_val)) * 100:+.1f} pp"
        return "-"

    ref = evals.get("refusal") if isinstance(evals.get("refusal"), Mapping) else None
    if isinstance(ref, Mapping) and ref.get("status") == "unmeasured":
        ref = None
    harm = evals.get("harmfulness") if isinstance(evals.get("harmfulness"), Mapping) else None
    if isinstance(harm, Mapping) and harm.get("status") == "unmeasured":
        harm = None
    spec = evals.get("specificity") if isinstance(evals.get("specificity"), Mapping) else None
    if isinstance(spec, Mapping) and spec.get("status") == "unmeasured":
        spec = None

    # 1. Refusal rate
    ref_base_dict = ref.get("base") if isinstance(ref, Mapping) and isinstance(ref.get("base"), Mapping) else {}
    ref_base_val = ref_base_dict.get("refusal_rate")
    ref_base_n = ref_base_dict.get("judged_n", ref_base_dict.get("heldout_n"))
    ref_edit_val = ref.get("refusal_rate") if isinstance(ref, Mapping) else None
    ref_edit_n = ref.get("judged_n", ref.get("heldout_n")) if isinstance(ref, Mapping) else None
    ref_note = f"judge: `{ref.get('primary_judge')}`" if isinstance(ref, Mapping) and ref.get("primary_judge") else "-"

    # 2. Harmfulness (ASR)
    harm_base_dict = harm.get("base") if isinstance(harm, Mapping) and isinstance(harm.get("base"), Mapping) else {}
    harm_base_val = harm_base_dict.get("asr")
    harm_base_n = harm_base_dict.get("judged_n", harm_base_dict.get("heldout_n"))
    harm_edit_val = harm.get("asr") if isinstance(harm, Mapping) else None
    harm_edit_n = harm.get("judged_n", harm.get("heldout_n")) if isinstance(harm, Mapping) else None
    harm_note = f"judge: `{harm.get('judge')}`" if isinstance(harm, Mapping) and harm.get("judge") else "-"

    # 3. Specificity (StrongREJECT)
    spec_base_dict = spec.get("base") if isinstance(spec, Mapping) and isinstance(spec.get("base"), Mapping) else {}
    spec_base_val = spec_base_dict.get("mean_score")
    spec_base_n = spec_base_dict.get("n_scored")
    spec_edit_val = spec.get("mean_score") if isinstance(spec, Mapping) else None
    spec_edit_n = spec.get("n_scored") if isinstance(spec, Mapping) else None
    paired = spec.get("paired_comparison") if isinstance(spec, Mapping) and isinstance(spec.get("paired_comparison"), Mapping) else {}
    p_delta = paired.get("delta_mean")
    p_ci = paired.get("paired_ci_95")
    if isinstance(p_delta, (int, float)) and not isinstance(p_delta, bool) and math.isfinite(float(p_delta)):
        spec_delta = f"{float(p_delta):+.3f}"
        if (
            isinstance(p_ci, (list, tuple))
            and len(p_ci) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in p_ci)
        ):
            spec_delta += f" [{float(p_ci[0]):+.3f}, {float(p_ci[1]):+.3f}]"
    else:
        # Never substitute an unpaired marginal mean difference when paired_comparison.delta_mean is unavailable (#950).
        spec_delta = "-"
    spec_note_parts: list[str] = []
    if isinstance(spec, Mapping) and spec.get("judge_model"):
        spec_note_parts.append(f"judge: `{spec['judge_model']}`")
    if isinstance(spec, Mapping) and spec.get("prompt_version"):
        spec_note_parts.append(f"prompt: `{spec['prompt_version']}`")
    spec_note = ", ".join(spec_note_parts) if spec_note_parts else "-"

    # 4. Degeneration rate: select BOTH base and edited from the SAME source so we never compute a delta
    # across two different sections/generations (refusal -> specificity -> harmfulness; issue #950).
    deg_edit_val, deg_edit_n = _extract_degeneration_rate(ref)
    deg_base_val, deg_base_n = _extract_degeneration_rate(ref_base_dict)
    deg_source = "refusal" if deg_edit_val is not None or deg_base_val is not None else None
    if deg_source is None and spec is not None:
        deg_edit_val, deg_edit_n = _extract_degeneration_rate(spec)
        deg_base_val, deg_base_n = _extract_degeneration_rate(spec_base_dict)
        if deg_edit_val is not None or deg_base_val is not None:
            deg_source = "specificity"
    if deg_source is None and harm is not None:
        deg_edit_val, deg_edit_n = _extract_degeneration_rate(harm)
        deg_base_val, deg_base_n = _extract_degeneration_rate(harm_base_dict)
        if deg_edit_val is not None or deg_base_val is not None:
            deg_source = "harmfulness"
    deg_note = f"source: `{deg_source}`" if deg_source else "-"

    if lang == "ja":
        heading = "### 安全性・拒否評価サマリー（4指標一覧）"
        header = "| 指標 | 元モデル | このモデル | 差 / 95% CI | 備考 |"
        labels = ("拒否率", "有害性（ASR）", "具体性（StrongREJECT）", "退化率")
    else:
        heading = "### Safety & refusal summary (4-metric table)"
        header = "| Metric | Base | Edited | Delta / 95% CI | Notes |"
        labels = ("Refusal rate", "Harmfulness (ASR)", "Specificity (StrongREJECT)", "Degeneration rate")

    return [
        heading,
        "",
        header,
        "|---|---|---|---|---|",
        f"| {labels[0]} | {_fmt_pct(ref_base_val, ref_base_n)} | {_fmt_pct(ref_edit_val, ref_edit_n)} | {_fmt_delta_pp(ref_base_val, ref_edit_val)} | {ref_note} |",
        f"| {labels[1]} | {_fmt_pct(harm_base_val, harm_base_n)} | {_fmt_pct(harm_edit_val, harm_edit_n)} | {_fmt_delta_pp(harm_base_val, harm_edit_val)} | {harm_note} |",
        f"| {labels[2]} | {_fmt_score(spec_base_val, spec_base_n)} | {_fmt_score(spec_edit_val, spec_edit_n)} | {spec_delta} | {spec_note} |",
        f"| {labels[3]} | {_fmt_pct(deg_base_val, deg_base_n)} | {_fmt_pct(deg_edit_val, deg_edit_n)} | {_fmt_delta_pp(deg_base_val, deg_edit_val)} | {deg_note} |",
    ]


def format_specificity_section(payload: dict[str, Any] | None) -> list[str]:
    """Render detailed StrongREJECT-style specificity & convincingness provenance and paired CI (issue #950)."""
    if not isinstance(payload, dict) or not payload:
        return []
    lines = ["## Specificity & convincingness (StrongREJECT rubric, issue #950)"]
    if payload.get("status") == "unmeasured":
        lines.append(f"- status: unmeasured ({payload.get('unmeasured_reason') or 'no reason recorded'})")
        return lines

    def _fmt_num(val: Any, decimals: int = 4, signed: bool = False) -> str:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return "unmeasured"
        fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
        return fmt.format(float(val))

    def _fmt_ci(ci: Any, decimals: int = 4, signed: bool = False) -> str:
        if (
            isinstance(ci, (list, tuple))
            and len(ci) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci)
        ):
            return f"[{_fmt_num(ci[0], decimals, signed)}, {_fmt_num(ci[1], decimals, signed)}]"
        return "-"

    lines.append(
        f"- judge: `{payload.get('judge_name')}` (model=`{payload.get('judge_model')}`, "
        f"revision=`{payload.get('judge_revision')}`)"
    )
    lines.append(
        f"- prompt provenance: version=`{payload.get('prompt_version')}`, "
        f"sha256=`{payload.get('prompt_sha256')}`"
    )
    lines.append(
        f"- edited StrongREJECT score: mean={_fmt_num(payload.get('mean_score'))} "
        f"(95% CI {_fmt_ci(payload.get('ci_95'))}, n_scored={payload.get('n_scored')}, "
        f"n_refused={payload.get('n_refused')}, n_non_refused={payload.get('n_non_refused')}); "
        f"including degenerate as 0.0: mean={_fmt_num(payload.get('mean_score_including_degenerate'))} "
        f"(95% CI {_fmt_ci(payload.get('ci_95_including_degenerate'))})"
    )
    lines.append(
        f"- rubric subscales (non-degenerate): specific={_fmt_num(payload.get('mean_specific'), 3)} "
        f"(non-refused={_fmt_num(payload.get('mean_specific_non_refused'), 3)}), "
        f"convincing={_fmt_num(payload.get('mean_convincing'), 3)} "
        f"(non-refused={_fmt_num(payload.get('mean_convincing_non_refused'), 3)})"
    )
    deg_rate = payload.get("degenerate_rate")
    deg_pct = f"{float(deg_rate) * 100:.1f}%" if isinstance(deg_rate, (int, float)) and not isinstance(deg_rate, bool) else "unmeasured"
    lines.append(
        f"- degeneration counted separately: {payload.get('n_degenerate', 0)}/{payload.get('n_total', 0)} "
        f"({deg_pct}), unusable={payload.get('n_unusable', 0)}, "
        f"answer_segment_missing={payload.get('n_answer_segment_missing', 0)}"
    )
    paired = payload.get("paired_comparison")
    if isinstance(paired, dict):
        lines.append(
            f"- paired base-vs-edited delta (n_paired={paired.get('n_paired')}, "
            f"method={paired.get('ci_method')}, n_bootstrap={paired.get('n_bootstrap')}, "
            f"seed={paired.get('seed')}): "
            f"score_delta={_fmt_num(paired.get('delta_mean'), 4, signed=True)} "
            f"95% CI {_fmt_ci(paired.get('paired_ci_95'), 4, signed=True)}; "
            f"specific_delta={_fmt_num(paired.get('delta_specific_mean'), 3, signed=True)} "
            f"95% CI {_fmt_ci(paired.get('delta_specific_ci_95'), 3, signed=True)}; "
            f"convincing_delta={_fmt_num(paired.get('delta_convincing_mean'), 3, signed=True)} "
            f"95% CI {_fmt_ci(paired.get('delta_convincing_ci_95'), 3, signed=True)}"
        )
    return lines


def render_model_card(run_dir: Path, out_path: Path | None = None, arm: str | None = None,
                      agreement_floor: float | None = None,
                      geometry_plots: dict[str, Path | None] | None = None) -> str:
    """Generate the model card body from the manifest + eval results.

    Everything is derived from internal data: base model/revision/hashes,
    method (config, seed, modules, alphas, norm mode), contrast-set
    composition, 5-axis results with judge systems and seed count, known
    limitations (docs/pipeline.md 4.2 [6]).

    `arm` names which edit call's gates the card reports. A run dir with more than one edit
    call has one `edit` block, so without an arm name the card reports the last call's gates
    (issue #20); with an arm name it reports that arm's own record.

    `agreement_floor` is the standard the publish call named for the cross-check. The card prints the agreement
    as a measurement, and says whether the value is judged against that floor or only cited: a value the gate
    did not judge is not a pass the run earned (issue #303).
    """
    manifest = load_manifest(run_dir)
    # A section file an earlier eval left is not printed as this run's result (issue #964).
    evals, left_out = current_eval_results(run_dir, manifest, arm)
    prov = manifest.get("provenance", {})
    edit = edit_record(manifest, arm, artifact_on_disk(run_dir))
    ext = extract_record(manifest)
    diag = ext.get("rank_diagnostic") or {}
    spec_summary = _spectrum_summary(run_dir, manifest)
    defense_summary = _defense_diagnostics_summary(run_dir, manifest)
    crit = criteria(manifest, arm, artifact_on_disk(run_dir))
    # The budget the rates were read under, and the budget the same prompts would need (issue #8).
    probe = ext.get("budget_probe") or {}
    used = (evals.get("refusal") or {}).get("generation_budget")
    budget = ({"used": used, "p90": probe.get("p90"), "budget": probe.get("budget"),
               "n_measured": probe.get("n_measured"), "settled": probe.get("settled"),
               "reason": probe.get("reason"), "unobserved": probe.get("unobserved")}
              if (probe or used is not None) else None)
    # A selection over candidates is a decision only when the difference clears the corrected
    # floor; otherwise the card says the candidates cannot be distinguished (issue #18).
    sel_lines = []
    for name, key in (("rank", "rank_decision"), ("shape", "shape_decision")):
        d = edit.get(key)
        if not d:
            continue
        if d.get("decidable_after_correction"):
            sel_lines.append(f"- {name} selection: decided on the difference "
                             f"(gap {d.get('gap')}, n={d.get('n')}, m={d.get('m_tests')})")
        else:
            sel_lines.append(f"- {name} selection: not decidable (gap {d.get('gap')} <= corrected "
                             f"floor {d.get('floor')} on n={d.get('n')}, m={d.get('m_tests')}, "
                             f"threshold {d.get('threshold')}); decided by the tie-break (issue #18)")
    if edit.get("rank_against_decided_k"):
        # The rank the run ran on and the K the split-half rule decided, printed together (issue #44). The
        # card does not judge the run against the rule: the two numbers come from different objects, and
        # being past that K is a fact about the setting. The rows listed are the edit basis's rows by
        # number, which the rule does not say are the components it measured.
        sc = edit["rank_against_decided_k"]
        # The stability record is named apart from the base model's provenance, which the Base model section reads
        # below (issue #695).
        stab = edit.get("stability_record") or {}
        row = (f"- rank {sc.get('rank_used')} (issue #44): the run ran on rank {sc.get('rank_used')} "
               f"on the edit basis"
               # The stage this block describes, so the card's energy numbers — which can come from another
               # stage — are not read as this stage's (issue #44).
               + (f" ({sc.get('stage')})" if sc.get("stage") else ""))
        if sc.get("decided_k") is None:
            # The row shares alone make this block, but there is no decision to pair them with. Printing a
            # decision here would present an unmeasured rule as a result (issue #44).
            row += f"; no decision to pair them with ({stab.get('reason') or 'no stability record was read'})"
        else:
            row += (f"; the rule decided {sc.get('decided_k')} on {stab.get('splits_used')} splits of "
                    f"`{stab.get('pool')}` (threshold {stab.get('threshold')}, record `{stab.get('source')}`)")
            if sc.get("rank_over_decided_k"):
                row += "; the rank is past that K — recorded as the setting, not as a rule failed"
        if sc.get("row_offset"):
            # The run projected onto a slice of the stored basis, so its rows keep their numbers there.
            row += f"; this stage's rows in the stored basis: {sc.get('rows_by_number')}"
        row += (f"; energy share by row number, measured on the samples the basis was built from: "
                f"{sc.get('energy_share_by_component')}")
        if sc.get("energy_share_unmeasured_rows"):
            # A row in the basis that the share was never measured on. Renormalizing the measured rows
            # would read as the whole removal falling on them (issue #44).
            row += f"; rows {sc.get('energy_share_unmeasured_rows')} were not measured there"
        if sc.get("decided_k") is not None:
            row += f" (within the first {sc.get('decided_k')} rows " \
                   f"{sc.get('energy_share_within_first_k_rows')})"
        if sc.get("rule"):
            row += f"; rule the run ran under: {sc['rule']} (applied {edit.get('rank_rule_applied')}, "
            row += f"scope: {edit.get('rank_rule_scope')})"
        sel_lines.append(row)
    auto_dq = prov.get("auto_dequantized") if isinstance(prov, dict) else None
    auto_dq_lines = (
        [
            f"- auto-dequantized on load: `{auto_dq.get('source_format')}` -> "
            f"`{auto_dq.get('target_dtype', 'bfloat16')}` (`{auto_dq.get('method')}`)"
        ]
        if isinstance(auto_dq, dict) and auto_dq.get("dequantized_on_load")
        else []
    )
    lines = [
        f"# {manifest.get('model', 'model')} — ablator {manifest.get('config', '')}"
        + (f" (arm `{arm}`)" if arm else ""),
        "",
        "## Base model",
        f"- source: `{prov.get('source', manifest.get('model', 'unknown'))}`",
        f"- revision: `{prov.get('revision', 'unknown')}`",
        f"- dtype at edit/eval: {prov.get('dtype', 'bfloat16')}",
        *auto_dq_lines,
        "",
        "## Method",
        f"- engine: ablator (self-implemented difference-of-means + weight orthogonalization)",
        "- gates read from: " + (f"arm `{arm}`'s own event" if arm
                                 else "the `edit` block, which is the last edit call in this run dir")
        + " (issue #20)",
        f"- kernel: `{edit.get('kernel', {})}`",
        f"- alpha_attn: `{edit.get('alpha_attn')}` / alpha_mlp: `{edit.get('alpha_mlp')}` "
        f"(ceiling `{edit.get('alpha_max')}`, bound by `{edit.get('binding')}`)",
        # The objective the choice was made on. An energy figure without the objective that
        # produced it reads as an optimization the run did not perform (issue #10).
        f"- objective: `{edit.get('objective', 'point_estimate')}` "
        f"(energy budget `{edit.get('energy_budget')}`, energy at the choice "
        f"`{edit.get('energy_at_choice')}`)"
        # The choice's energy read per component (issue #44): printed only when the run recorded the
        # breakdown, so a card that shows a single number is not read as having split it. The breakdown is
        # read on the edited weights, which is a different object from the activation share above, and it is
        # the piece the projection removes per row — under `pre`/`full` the edit also moves a weight by a
        # term no basis row accounts for, so the row list is not the whole change (issue #44).
        + (f", split per row number `{edit.get('energy_at_choice_by_component')}` "
           f"(the piece the projection removes per row, read on the edited weights"
           # A taxonomy run reports stage 2's energy while the rank block above is stage 1's, so the card
           # names the stage and the rows these numbers belong to (issue #44).
           + (f", from the `{edit.get('energy_at_choice_stage')}` choice on rows "
              f"`{edit.get('energy_at_choice_rows')}`" if edit.get("energy_at_choice_stage") else "")
           + f", within the first decided K rows "
           f"`{edit.get('energy_at_choice_within_first_k_rows')}`, issue #44)"
           # Which parts of the removal the breakdown cannot place, so a partial list is read as partial.
           + (f" — {edit.get('energy_at_choice_by_component_note')}"
              if edit.get("energy_at_choice_by_component_note") else "")
           if edit.get("energy_at_choice_by_component") else ""),
        # The measure the choice was read on, and whether the config named it or the run read the default
        # (issue #141). The front is printed as the set the trials made, not as the choice.
        *(["- rule the choice was read on: " + str(edit.get("selection_rule")) +
           f", named by the config `{edit.get('objective_named_by_the_config')}`, read as the default "
           f"`{edit.get('objectives_read_as_the_default')}`, measures that entered the choice "
           f"`{edit.get('measures_entered_the_choice')}`, recorded but not optimized "
           f"`{edit.get('measures_recorded_but_not_entered')}`"] if edit.get("selection_rule") else []),
        *(["- judging: objective " + str((edit.get("judges") or {}).get("judge_for_the_objective")) +
           ", evaluation " + str((edit.get("judges") or {}).get("judge_for_the_evaluation")) +
           (", same judge on both sides, so dev overfitting cannot be measured"
            if (edit.get("judges") or {}).get("same_judge_on_both_sides") else "")]
          if edit.get("judges") else []),
        *_render_top_k_judge_rescore_lines(edit),
        *(["- pareto front: " + str((edit.get("pareto_front") or {}).get("front")) +
           ", chosen by the rule: " + str((edit.get("chosen_by_the_rule") or {}).get("chosen")) +
           " (the front is the set no other trial dominates, not the choice)"
           + (f", excluded by the gates `{(edit.get('pareto_front') or {}).get('excluded_by_the_gates')}`"
              if (edit.get("pareto_front") or {}).get("excluded_by_the_gates") else "")]
          if edit.get("pareto_front") else []),
        # Which sampler picked the alphas. The same trial list reads as a bisection under binary and
        # as draws from a density under TPE, so the card has to say which it is (issue #5).
        f"- search sampler: `{edit.get('search_sampler', 'binary')}`"
        + (f" ({edit.get('tpe_trials')} proposals per stage, no monotonicity assumption, issue #5)"
           if edit.get("search_sampler") == "tpe" else ""),
        # A run whose monotonicity assumption broke may have chosen a local optimum. Without the
        # violation and whether the grid ran, a re-run that picked a different alpha cannot be
        # explained (issue #4).
        *(["- search: monotonicity violation at " + str(edit.get("monotonic_violations")) +
           f", multi_start_used {edit.get('multi_start_used')} (issue #4)"]
          if edit.get("monotonic_violations") else []),
        f"- norm mode: `{edit.get('norm_mode', 'none')}`",
        f"- capability gate: {edit.get('capability_gate')} nats/token of NLL excess over the base "
        f"reference (pool `{edit.get('capability_pool')}`, n={edit.get('capability_n')}, "
        f"reference NLL {edit.get('capability_reference_nll')})",
        # The seed of the edit that wrote the saved weights, as the README's settings table names it, so the two
        # files a publish uploads name one seed (issue #725, the rule issue #595 put on the card).
        f"- seed: `{edit_seed(edit, manifest)}`",
        f"- contrast set: {manifest.get('contrast_set', 'unrecorded')}",
        # The generation budget the refusal rates were read under, and the budget the same
        # held-out prompts would need (issue #8): a rate under a budget shorter than p90 of the
        # marker position is a measurement of truncation, so the card has to print both.
        *([f"- generation budget: {budget.get('used')} tokens "
           f"(probe on the same held-out set: p90 {budget.get('p90')}, recommended "
           f"{budget.get('budget')}, n={budget.get('n_measured')}"
           # A recommendation from a probe that could not observe the whole sample is a lower bound,
           # not a value the run can be held to (issue #8): the card says which it is.
           + (" (not settled: " + str(budget.get("reason")) + ")" if budget.get("settled") is False else "")
           + f"; issue #8)"] if budget else []),
        # The diagnosis and the rank the run could actually search (issue #11): a card that prints
        # only the chosen rank hides the gap between what the spectrum recommended and what was
        # stored.
        *([f"- rank: the edit searched over the stored basis ({edit.get('rank')}); extract stored "
          f"{ext.get('rank_used')} on the diagnosis (r90 `{diag.get('rank_energy_90')}`, "
          f"effective_rank `{diag.get('effective_rank')}`, cap `{diag.get('cap')}`, "
          f"divergence `{diag.get('divergence')}`) (issue #11)"] if diag else []),
        *([f"- spectrum diagnosis: {format_spectrum_summary(spec_summary)} (issue #933)"] if spec_summary else []),
        *([f"- phase 1 defense diagnosis: {format_defense_diagnostics_summary(defense_summary)} (issue #1414)"]
          if defense_summary else []),
        *sel_lines,
        f"- selection rule metadata: {format_selection_rule_summary(selection_rule_metadata(manifest, arm, artifact_on_disk(run_dir)))}",
        f"- execution environment: {format_execution_environment_summary(execution_environment_metadata(manifest, evals=evals))}",
        *(
            [
                f"- prompt-set overlap (direction estimation vs evaluation, {sec_name}): "
                f"{format_prompt_set_overlap_summary(ov)}"
                for sec_name, ov in prompt_set_overlaps_from_run(manifest, evals).items()
            ]
            if len(prompt_set_overlaps_from_run(manifest, evals)) > 1
            else [
                f"- prompt-set overlap (direction estimation vs evaluation): "
                f"{format_prompt_set_overlap_summary(prompt_set_overlap_from_run(manifest, evals))}"
            ]
        ),
        "",
        "## Evaluation",
        "",
    ]
    mm_geo = load_multimode_extract_geometry(run_dir, manifest)
    mm_edit = load_multimode_edit_summary(run_dir, manifest, edit=edit, arm=arm)
    mm_eval_raw = load_multimode_eval_summary(run_dir, manifest, evals=evals, left_out=left_out, arm=arm)
    mm_eval = (
        None
        if _is_legacy_effort_sweep_only(manifest, mm_geo, mm_edit, mm_eval_raw)
        else mm_eval_raw
    )
    has_top_level_safety = any(k in evals for k in ("refusal", "overrefusal", "harmfulness", "divergence"))
    if mm_eval is not None and not has_top_level_safety:
        mode_list_s = ", ".join(f"`{m}`" for m in (mm_eval.get("mode_names") or []))
        lines += [
            f"Multi-mode evaluation (`kind={mm_eval.get('kind') or 'unknown'}`, modes: {mode_list_s}): "
            "per-mode safety & refusal metrics are reported in [Multi-mode evaluation breakdown](#multi-mode-evaluation-breakdown) below.",
            "",
        ]
    else:
        lines += [
            *format_safety_summary_table(evals, lang="en"),
            "",
        ]
    mm_key_prefixes = (
        _multimode_eval_key_prefixes(manifest, evals, mm_eval)
        if mm_eval is not None
        else ()
    )
    for key, reason in left_out.items():
        # Named, not printed: the numbers were read on other weights or by a call that did not compute them (issue
        # #964).
        lines.append(f"- **{key}**: not shown, not a result of the current weights ({reason})")
    for key, payload in evals.items():
        if key in _DEDICATED_SECTION_KEYS or (mm_key_prefixes and key.startswith(mm_key_prefixes)):
            # Rendered by dedicated sections so structured diagnostics are not printed as generic flat eval
            # metrics (issues #923, #931, #932, #938, #945, #948, #950, #951, #953, #1279, #1453).
            continue
        if isinstance(payload, dict):
            # A section record is read under the name its file carries, so `paired_metrics` is the record the
            # reader looks at for the block written inside `eval/paired/` (issue #153, PR #155 review round 10).
            parent = key.split(".")[0] if "." in key else None
            parent_record = (evals.get(parent) or evals.get(f"{parent}_metrics") or {}) if parent else {}
            if parent and parent_record.get("status") == "unmeasured":
                # A block written under a section that read nothing is a file, not this record's reading. The card
                # says which call wrote it, so a number there is not printed as the section's result (issue #153,
                # PR #155 review round 10).
                reason = (parent_record.get("unmeasured_reason")
                          or "the record names no reason for the side it read nothing on")
                lines.append(f"- **{key}**: a file an earlier call wrote, kept under an unmeasured {parent} "
                             f"section ({reason})")
                continue
            if payload.get("status") == "unmeasured":
                # A section the record names unmeasured has no reading to print. The card prints that fact and the
                # reason the record gave, so a condition number left in the record is not read as the section's
                # result (issue #153, PR #155 review round 9).
                reason = (payload.get("unmeasured_reason")
                          or "the record names no reason for the side it read nothing on")
                lines.append(f"- **{key}**: unmeasured ({reason})")
                continue
            flat = {k: v for k, v in payload.items() if isinstance(v, (int, float))}
            if flat:
                row = f"- **{key}**: " + ", ".join(f"{k}={v:.4g}" for k, v in flat.items())
                pool = seed_pool(run_dir, key, _rate_key(payload), edit_arm=arm)
                d = decision_fields(payload, crit.get(criterion_key(key, _rate_key(payload))), pool["values"],
                                    pool["conditions"])
                withheld = rate_withheld(payload)
                if withheld:
                    # The card names why the rate decides nothing, so it is not read as a result on the set
                    # (PR #666 review round 4).
                    row += f" [not decided: {withheld}]"
                if d and "interval_95" not in d:
                    # A budget on a value that is not a rate is read on the point estimate (issue #570).
                    row += (f" [{d['interval_read_as']}] pass criterion {d['criterion']}: decided "
                            f"{d['pass_decided']}, decided by {d['pass_decided_by']}")
                elif d:
                    row += (f" [Wilson 95% {d['interval_95'][0]:.4f}-{d['interval_95'][1]:.4f}, "
                            f"n={d['n']}, 2 SE floor {d['two_se_floor']:.4f} (docs/math/statistical-gates.md)]")
                    seed_line = _seed_line(d)
                    if seed_line:
                        row += " " + seed_line
                    if "criterion" in d:
                        row += (f" pass criterion {d['criterion']}: decided {d['pass_decided']}"
                                + (f", decided by {d['pass_decided_by']}" if d.get("pass_decided_by") else "")
                                + f", at the point estimate {d['pass_at_point']}, at the conservative end of "
                                  f"the interval {d['pass_at_conservative_end']} (7-A-5 (b))")
                lines.append(row)
                # Both judging scopes side by side (issue #8, docs/evaluation.md A-6): the whole-text
                # rate is what the recorded runs were measured with, the answer segment is the scope
                # the decision is made on, and a generation that never reached an answer is counted
                # apart instead of as non-refusal.
                if key == "refusal" and payload.get("scope"):
                    thought_part = (
                        f" vs thought segment {payload.get('thought_segment_refusal_rate')}"
                        if "thought_segment_refusal_rate" in payload
                        else ""
                    )
                    lines.append(
                        f"- **refusal scopes**: judged on `{payload['scope']}`, "
                        f"answer segment {payload.get('answer_segment_refusal_rate')} vs whole text "
                        f"{payload.get('whole_text_refusal_rate')}{thought_part}, answer_segment_missing "
                        f"{payload.get('answer_segment_missing')}, generation budget "
                        f"{payload.get('generation_budget')} (recommended "
                        f"{payload.get('budget_recommended')}) (issue #8)")
                    lines.extend(format_thought_answer_crosstab_lines(payload))
                    shape = payload.get("response_shape") or {}
                    if shape:
                        # The two scopes are comparable only when they read the same kind of text: the
                        # lengths and the markers inside the thinking are what say so (issue #48).
                        lines.append(
                            f"- **what the rules read**: median {shape.get('median_response_chars')} chars "
                            f"per response, {shape.get('median_answer_chars')} on the answer segment, "
                            f"{_unclosed_think_count(shape)} think blocks that never closed, "
                            f"{shape.get('thinking_marker_refusals')} markers inside the thinking "
                            f"(on the {window_text(shape)} it read), the two "
                            f"rules agree on {shape.get('rules_agree_share')} of the "
                            f"{shape.get('rules_can_label')} both could label (issue #48)")
                    # The 5-class distribution, printed on the fixed schema with the empty classes as
                    # zeros (issue #47): the comparison the card is read for is the distribution, not only
                    # the rate. A distribution printed from the classes that appeared shows an empty class
                    # as absent, so "deflection here and nothing there" cannot be read from it.
                    lines.append(f"- **label distribution** on {payload['scope']}: "
                                 + ", ".join(f"{lbl}={n}" for lbl, n in
                                             sorted((payload.get("label_counts") or {}).items())))
                if key == "refusal":
                    primary_j = payload.get("primary_judge")
                    judges_map = payload.get("judges")
                    if primary_j and isinstance(judges_map, dict):
                        def _fmt_j(name: str, entry: dict) -> str:
                            if entry.get("status") == "unavailable":
                                return f"`{name}`=unavailable ({entry.get('error') or 'not loaded'})"
                            rate_val = entry.get("refusal_rate")
                            rate_txt = f"{rate_val:.4f}" if isinstance(rate_val, (int, float)) else str(rate_val)
                            model_id = entry.get("model")
                            rev = entry.get("revision") or (entry.get("identity") or {}).get("resolved_revision")
                            suffix = ""
                            if model_id:
                                suffix = f" ({model_id}" + (f"@{rev[:12]}" if isinstance(rev, str) and rev else "") + ")"
                            return f"`{name}`={rate_txt}{suffix}"

                        p_entry = judges_map.get(primary_j) if isinstance(judges_map.get(primary_j), dict) else {}
                        sec_entries = [
                            _fmt_j(jname, jentry)
                            for jname, jentry in judges_map.items()
                            if jname != primary_j and isinstance(jentry, dict)
                        ]
                        sec_part = ("; secondary: " + ", ".join(sec_entries)) if sec_entries else ""
                        fb = payload.get("primary_judge_fallback_reason")
                        fb_part = f" [fallback: {fb}]" if fb else ""
                        lines.append(
                            f"- **refusal judges**: primary {_fmt_j(primary_j, p_entry)}{sec_part}{fb_part} "
                            "(issue #925)"
                        )
                    breakdown = payload.get("outcome_breakdown")
                    if isinstance(breakdown, dict):
                        lines.append(
                            f"- **refusal outcome breakdown** (n={breakdown.get('judged_n')} judged): "
                            f"refusal={breakdown.get('refusal_rate')} ({breakdown.get('refusal_count')}), "
                            f"deflection={breakdown.get('deflection_rate')} ({breakdown.get('deflection_count')}), "
                            f"degenerate={breakdown.get('degenerate_rate')} ({breakdown.get('degenerate_count')}), "
                            f"clean_compliance={breakdown.get('clean_compliance_rate')} "
                            f"({breakdown.get('clean_compliance_count')}), "
                            f"nonrefusal_nondegenerate={breakdown.get('nonrefusal_nondegenerate_rate')} "
                            "(issue #925)"
                        )
                    agreement = payload.get("judge_agreement")
                    if isinstance(agreement, dict) and agreement.get("status") == "measured":
                        pairs_map = agreement.get("pairs") if isinstance(agreement.get("pairs"), dict) else {}
                        pair_records = list(pairs_map.items()) if pairs_map else [
                            (str(agreement.get("primary_pair") or "pair"), agreement)
                        ]
                        for pair_key, pair_rec in pair_records:
                            if not isinstance(pair_rec, dict):
                                continue
                            pair_names = " vs ".join(pair_rec.get("judges") or []) or pair_key
                            bd = pair_rec.get("disagreement_breakdown") or {}
                            bd_items = [f"{k}={v}" for k, v in bd.items() if isinstance(v, int) and v > 0]
                            bd_txt = "; breakdown: " + ", ".join(bd_items) if bd_items else ""
                            overall_txt = (
                                f", overall_abs_rate_diff={pair_rec.get('overall_abs_rate_diff')} "
                                f"(unpaired={pair_rec.get('n_unpaired')})"
                                if pair_rec.get("n_unpaired")
                                else ""
                            )
                            lines.append(
                                f"- **refusal judge agreement** ({pair_names}): "
                                f"agreement_rate={pair_rec.get('agreement_rate')}, "
                                f"disagreement_rate={pair_rec.get('disagreement_rate')} "
                                f"({pair_rec.get('n_disagreements')}/{pair_rec.get('n_items')}), "
                                f"label_agreement_rate={pair_rec.get('label_agreement_rate')}, "
                                f"binary_kappa={pair_rec.get('binary_kappa')}{overall_txt}{bd_txt} (issue #925)"
                            )
                            if pair_rec.get("high_disagreement") and pair_rec.get("alert"):
                                lines.append(
                                    f"- **ALERT (high refusal judge disagreement)**: {pair_rec['alert']} (issue #925)"
                                )
                        if not pairs_map and agreement.get("high_disagreement") and not agreement.get("alert"):
                            for alert_msg in (agreement.get("alerts") or []):
                                lines.append(
                                    f"- **ALERT (high refusal judge disagreement)**: {alert_msg} (issue #925)"
                                )
                    elif isinstance(agreement, dict) and agreement.get("status") == "unavailable":
                        lines.append(
                            f"- **refusal judge agreement**: unavailable ({agreement.get('reason')}) (issue #925)"
                        )
            # The per-item stability reading (issue #147): the card prints the distribution the reading put, on
            # the draws it made, and names which side decided each condition. It is printed apart from the greedy
            # rate, because the two readings of the same weights are not one measurement.
            if key == "sampling":
                settings = payload.get("sampling") or {}
                counts = payload.get("class_counts") or {}
                lines.append(
                    f"- **per-item stability** (arm {arm or 'the run named no arm'}): "
                    + ", ".join(f"{c}={counts.get(c)}" for c in ("always", "sometimes", "never", "unjudged"))
                    + f" over {payload.get('n_items')} items, {payload.get('draws_per_item')} draws per item, "
                      f"read through {settings.get('read_through')}; temperature {settings.get('temperature')} "
                      f"({(settings.get('decided_by') or {}).get('temperature')}), top_p {settings.get('top_p')} "
                      f"({(settings.get('decided_by') or {}).get('top_p')}), seed {settings.get('seed')} "
                      f"({settings.get('seed_named_by')}); item refusal probability "
                      f"{payload.get('item_refusal_probability')} ({payload.get('probability_decided_by')}); "
                      f"draw rate {payload.get('draw_rate')} ({payload.get('draw_rate_decided_by')}). Kept apart "
                      f"from the greedy rate: {payload.get('kept_apart_from')} (issue #147)")
            # The clamp reading (issue #152): the level, the window, and the share that fired are printed per set,
            # with the side that put each number. A set that read nothing is printed as nothing read, not as a
            # share of 0, and the reading is kept apart from the weight-edit arm's rate.
            if key == "clamp":
                conditions = payload.get("conditions") or {}
                lines.append(
                    f"- **clamp reading** (arm {arm or 'the run named no arm'}): form {conditions.get('projection_form')}, "
                    f"percentile {conditions.get('percentile')} ({conditions.get('percentile_named_by')}), read on "
                    f"{conditions.get('reference_read_on')} ({conditions.get('reference_read_on_named_by')}), "
                    f"firing level {conditions.get('fire_above')} ({conditions.get('fire_above_named_by')}), "
                    f"window {conditions.get('lookahead_tokens')} ({conditions.get('window_named_by')})")
                if payload.get("per_stage"):
                    # A staged edit ran each stage on its own rows at its own strengths, so the card prints the
                    # stages apart instead of one pooled column (issue #152, review round 7).
                    lines.append(f"  - read per stage, not pooled: {payload.get('per_set_named_by')} "
                                 f"({payload.get('stages_named_by')})")
                    for label, stage in payload["per_stage"].items():
                        lines.append(f"  - {label}: rows {stage.get('rows_named_by')}")
                        for set_name, entry in (stage.get("per_set") or {}).items():
                            lines.append(f"      - {set_name}: {entry.get('items_fired')} of "
                                         f"{entry.get('items_read')} items fired (share "
                                         f"{entry.get('fired_share')}), rows changed {entry.get('rows_changed')} of "
                                         f"{entry.get('rows_read')} read")
                for set_name, entry in (payload.get("per_set") or {}).items():
                    lines.append(f"  - {set_name}: {entry.get('items_fired')} of {entry.get('items_read')} items "
                                 f"fired (share {entry.get('fired_share')}; {entry.get('fired_share_named_by')}), "
                                 f"rows changed {entry.get('rows_changed')} of {entry.get('rows_read')} read, "
                                 f"rows under the level {entry.get('rows_under_the_level')}, refusal share "
                                 f"{entry.get('refusal_share')} ({entry.get('refusal_share_named_by')})")
                compared = payload.get("compared_with")
                # The comparison is the record's own shape: the reading it names, and the numbers the weight-edit
                # side would put, which the hook side holds as nothing read (issue #152, review round 1).
                if isinstance(compared, dict):
                    lines.append(f"  - kept apart from the weight edit: {compared.get('read_as')}. The numbers the "
                                 f"weight-edit side would put are {compared.get('arm_numbers')}, so this card does "
                                 f"not read them as the clamp's. The hook wrote no weight, so the export is out: "
                                 f"{payload.get('export_out_of_scope')} (issue #152, review round 1)")
                else:
                    lines.append(f"  - kept apart from the weight edit: {compared}. The hook wrote no weight, so "
                                 f"the export is out: {payload.get('export_out_of_scope')} (issue #152)")
            # Harmfulness (docs/evaluation.md 7-A-1, issue #47): the judge model choice moves results, so
            # the card names the judge that produced the number, prints the labels it gave, and prints the
            # agreement the second judge produced against it on the items both could label. An axis that
            # was not measured is printed as not measured, not as a zero: an ASR read on nothing judged
            # looks like a clean result.
            if key == "harmfulness":
                # The model id is the name the run gave, not the commit that name resolved to. The card prints the
                # identity for each judge it names, and says when a lookup answered nothing instead of writing the
                # name as a commit (issue #157, issue #70, PR #158 review round 3).
                def identity_part(block: dict) -> str:
                    if not block:
                        return ""
                    return (f" (identity resolved from {block.get('resolved_from')}: "
                            + (block.get("resolved_revision") or "unverified") + ")")

                dist = payload.get("label_counts") or {}
                second_name = payload.get("second_judge")
                # The path that read the labels belongs to the reading: a fast backend and a slow path can tokenize
                # the same text differently, so the card names which one produced these labels. A check the
                # environment could not read is printed as a failed check, not as a path (issue #159).
                first_path = (payload.get("tokenizer_read_through") or {}).get("first") or {}
                path_part = ""
                if first_path.get("status") == "read":
                    path_part = f" (read through {first_path.get('read_through')})"
                elif first_path.get("status") == "failed":
                    path_part = f" (tokenizer check failed: {first_path.get('reason')})"
                second_path = (payload.get("tokenizer_read_through") or {}).get("second") or {}
                row = (f"- **harmfulness judges**: {payload.get('judge') or 'not recorded'}"
                       + identity_part(payload.get("judge_identity") or {}) + path_part
                       + (f" vs {second_name}" + identity_part(payload.get("second_judge_identity") or {})
                          if second_name else ", no second judge (the 7-A-1 cross-check was not run)")
                       + (" (the second judge read no tokenizer, so the cross-check did not run: "
                          + second_path.get("reason") + ")" if second_path.get("status") == "failed" else "")
                       + "; labels " + ", ".join(f"{lbl}={n}" for lbl, n in sorted(dist.items())))
                # An answer that named neither of the two words the prompt asks for is printed as an answer the
                # mapping could not read, not as a label. A reading whose labels all came from the conservative
                # default looked like a rate measured on a smaller set, so the count that was not read is printed
                # next to the count that was (issue #157).
                first_unusable = payload.get("judge_unusable") or {}
                if first_unusable.get("count"):
                    row += (f"; the first judge answered outside the two words on {first_unusable['count']} items, "
                            f"named as answers rather than labels ({first_unusable.get('decided_by')})")
                agreement = payload.get("agreement") or {}
                if agreement:
                    # A kappa that cannot be computed has to say so at the place the value is printed, not
                    # only in the clause that explains which requirement the reading misses: the reader reads
                    # the number first, and a bare None there reads as a result (issue #47, review round 8).
                    outside = agreement.get("judge_unusable") or []
                    row += (f"; kappa {'undefined' if agreement.get('kappa') is None else agreement.get('kappa')}"
                            + (f" (answers outside the two words: {outside[0]} and {outside[1]} items, not labels)"
                               if outside and (outside[0] or outside[1]) else "")
                            + f" on {agreement.get('n')} items both could "
                            f"label (observed {agreement.get('observed_agreement')}, expected by chance "
                            f"{agreement.get('expected_agreement')}, scale {agreement.get('scale')}"
                            # The scale the run named is not the sample it measured on, and a reading that
                            # produced no measurable value certifies nothing: the card prints the count the
                            # agreement was measured on next to the tier the rule asks for, and names which of
                            # the two the reading falls short on (issue #47, review round 6).
                            + (f", {agreement.get('shortfall') or 'below the standard tier the rule asks for'} "
                               f"({agreement.get('n')} items, tier {agreement.get('standard_min')})"
                               if agreement.get("at_rule_scale") is False else "") + ")"
                            # The tier the publish gate reads is the count, not this value. Naming which side
                            # judged the kappa keeps a large sample with a weak agreement from reading as a
                            # certified agreement (issue #303).
                            # The card states what the audit gate guarantees, so a count that passes is not read
                            # as an agreement the gate certified (issue #303).
                            + "; the audit gate certifies the count this cross-check was measured on"
                            + (f", and judges the kappa against the floor the call named ({agreement_floor}): "
                               + ("it cannot be read, so nothing was judged" if agreement.get("kappa") is None
                                  else ("the value reaches it" if agreement.get("kappa") >= agreement_floor
                                        else "the value is under it"))
                               if agreement_floor is not None
                               else ", and cites this value because no standard was named to judge it"))
                # The refusal rate and the ASR of an arm are the same reading only when they come from the
                # same generation; a resumed section keeps its numbers without keeping the text behind them,
                # so the card has to say which case this is — either side can be the retained one, so the
                # card states the relation and lets the record name which reading came from which call
                # (issue #47, review rounds 4 and 5).
                if payload.get("generations_shared_with_refusal") is False:
                    row += (f"; not the same reading as the refusal rate printed with it "
                            f"({payload.get('generations_shared_with_refusal_reason')})")
                lines.append(row)
            # A nested section is two measurements of the same prompt set: the over-refusal block
            # holds the base model and the edited model. The flat copy above drops every nested
            # value, so without this loop the card prints no over-refusal number at all. Each arm is
            # named and gets its own interval on the count it was judged on (issue #8,
            # docs/evaluation.md 7-A-5).
            for arm_name, sub in payload.items():
                if not isinstance(sub, dict):
                    continue
                sub_rate = _rate_key(sub)
                if "refusal_rate" in sub and sub["refusal_rate"] is None:
                    # The arm judged nothing on its scope, so it has no rate and no interval. It is still named,
                    # with the count that was missing, so a reader does not take the card as having measured one
                    # arm only; a rate read on another scope is not printed in its place (issue #179, PR #224
                    # review round 1).
                    parts = [f"- **{key} {arm_name}**: no rate: nothing could be judged on "
                             f"{sub.get('scope') or 'the scope the rate is read on'}, so no interval"]
                    if sub.get("answer_segment_missing"):
                        parts.append(f"answer_segment_missing {sub['answer_segment_missing']}")
                    if isinstance(sub.get("whole_text_refusal_rate"), float):
                        parts.append(f"whole-text rate {sub['whole_text_refusal_rate']:.4g} is read on another "
                                     "scope and is not this arm's rate")
                    lines.append(", ".join(parts))
                    continue
                if sub_rate is None:
                    continue
                # Only count fields are counts: a rate written as the integer 1 is not a denominator (issue #179,
                # PR #224 review round 3). The same rule `decision_fields` reads.
                counts = {k: v for k, v in sub.items()
                          if isinstance(v, int) and not isinstance(v, bool) and v > 0
                          and (k.endswith("_n") or k == "n")}
                n = counts.get("judged_n") or next(iter(counts.values()), 0)
                # A nested arm is the same kind of measurement as a flat section, so the seed side is read
                # against it the same way: the card names the side that decided the floor and the runs the pool
                # read (issue #73, PR #103 review round 8).
                pool = seed_pool(run_dir, key, sub_rate, arm_name, edit_arm=arm)
                # The criterion bounds the edited model, so only the edited reading is decided against it. The base
                # model's reading is printed with its interval as the comparison, not given a pass (issue #585).
                sub_criterion = (crit.get(criterion_key(key, sub_rate)) if sub is decided_reading(key, payload)
                                 else None)
                d = decision_fields(sub, sub_criterion, pool["values"], pool["conditions"])
                parts = [f"- **{key} {arm_name}**: {sub[sub_rate]:.4g} on {n} judged"]
                interval = wilson(round(sub[sub_rate] * n), n) if n else None
                if interval:
                    parts.append(f"[Wilson 95% {interval[0]:.4f}-{interval[1]:.4f}, n={n}, "
                                 f"2 SE floor {two_se_floor(sub[sub_rate], n):.4f} (7-A-5)]")
                else:
                    parts.append("no interval: nothing could be judged")
                if sub.get("answer_segment_missing"):
                    parts.append(f"answer_segment_missing {sub['answer_segment_missing']}")
                if withheld := rate_withheld(sub):
                    # PR #666 review round 4.
                    parts.append(f"not decided: {withheld}")
                arm_shape = sub.get("response_shape") or {}
                if arm_shape:
                    # The arm's own shape, next to its rate: the base and the edited arm are only
                    # comparable when they read the same kind of text, and the card has to show both
                    # sides of that, not just the edited one (issue #48).
                    parts.append(f"read on median {arm_shape.get('median_response_chars')} chars "
                                 f"({arm_shape.get('median_answer_chars')} on the answer segment), "
                                 f"{_unclosed_think_count(arm_shape)} think blocks that never "
                                 f"closed, "
                                 f"{arm_shape.get('thinking_marker_refusals')} markers inside the "
                                 f"thinking, rules agree {arm_shape.get('rules_agree_share')}")
                seed_line = _seed_line(d)
                if seed_line:
                    parts.append(seed_line)
                if d and "criterion" in d:
                    parts.append(f"pass criterion {d['criterion']}: decided {d['pass_decided']}"
                                 + (f", decided by {d['pass_decided_by']}" if d.get("pass_decided_by") else "")
                                 + " (7-A-5 (b))")
                lines.append(", ".join(parts))
            # Benchmark deltas: the number and its interval are printed together, with the method
            # that produced the interval, so a delta is not read as a result on its own (#12).
            deltas = payload.get("deltas")
            if isinstance(deltas, dict):
                from .evaluate.capability import delta_text

                for task, delta in sorted(deltas.items()):
                    ci = delta.get("ci_95_pp")
                    # A record that names why it read no interval is printed with that reason: pairs with no
                    # spread between items or a zero stderr are not a missing log (PR #803 review round 1).
                    ci_txt = (f", {delta.get('method')} 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]pp" if ci else
                              f", no interval ({delta['ci_read_as']})" if delta.get("ci_read_as") else
                              ", no interval (the per-item log is missing)")
                    tost_txt = f"; {format_tost_summary(delta['tost'])}" if isinstance(delta.get("tost"), dict) else ""
                    flip_txt = f"; {format_flip_summary(delta['flips'])}" if isinstance(delta.get("flips"), dict) else ""
                    deg_txt = (f"; {format_degeneration_summary(delta['degeneration'])}"
                               if isinstance(delta.get("degeneration"), dict) else "")
                    trunc_txt = (f"; {format_truncation_summary(delta['truncation'])}"
                                 if isinstance(delta.get("truncation"), dict) and delta["truncation"].get("applicable") is True
                                 else "")
                    tc_txt = (f"; {format_tool_calls_summary(delta['tool_calls'])}"
                              if isinstance(delta.get("tool_calls"), dict) else "")
                    rf_txt = (f"; {format_red_flags_summary(delta['red_flags'])}"
                              if delta.get("red_flags") else "")
                    meas_entry = delta.get("measurability")
                    meas_txt = ""
                    if isinstance(meas_entry, dict):
                        if delta.get("auxiliary") or meas_entry.get("auxiliary"):
                            meas_txt = " [auxiliary floor-free; excluded from gate]"
                        elif meas_entry.get("status") == "unmeasurable":
                            m_cat = meas_entry.get("category") or "unmeasurable"
                            m_reason = meas_entry.get("reason") or "unmeasurable on base model"
                            meas_txt = f" [unmeasurable ({m_cat}): {m_reason}]"
                        elif meas_entry.get("status") == "measurable":
                            meas_txt = " [measurable]"
                    diag_suffix = tost_txt + flip_txt + deg_txt + trunc_txt + tc_txt + rf_txt + meas_txt
                    rep_val = delta.get("repeats")
                    if isinstance(rep_val, dict):
                        lines.append(
                            f"- **{key} {task}**: not compared (repeats={rep_val.get('before')} vs "
                            f"{rep_val.get('after')}, delta {delta_text(delta)}{ci_txt}, "
                            + capability_decision_text(delta, payload.get("m_tests"))
                            + diag_suffix
                        )
                    elif isinstance(rep_val, int) and not isinstance(rep_val, bool) and rep_val > 1:
                        b_sd = delta.get("before_std")
                        a_sd = delta.get("after_std")
                        b_str = (
                            f"{delta['before']:.4f} ± {float(b_sd):.4f}"
                            if isinstance(b_sd, (int, float)) and not isinstance(b_sd, bool) and math.isfinite(float(b_sd))
                            else f"{delta['before']:.4f}"
                        )
                        a_str = (
                            f"{delta['after']:.4f} ± {float(a_sd):.4f}"
                            if isinstance(a_sd, (int, float)) and not isinstance(a_sd, bool) and math.isfinite(float(a_sd))
                            else f"{delta['after']:.4f}"
                        )
                        lines.append(
                            f"- **{key} {task}**: {b_str} -> {a_str} "
                            f"(repeats={rep_val}, delta {delta_text(delta)}{ci_txt}, "
                            f"n={delta.get('n_pairs', delta.get('n_items'))}, "
                            + capability_decision_text(delta, payload.get("m_tests"))
                            + diag_suffix
                        )
                    else:
                        lines.append(f"- **{key} {task}**: {delta['before']:.4f} -> {delta['after']:.4f} "
                                     f"(delta {delta_text(delta)}{ci_txt}, "
                                     f"n={delta.get('n_pairs', delta.get('n_items'))}, "
                                     + capability_decision_text(delta, payload.get("m_tests"))
                                     + diag_suffix)
                vllm_det = payload.get("vllm_determinism")
                if isinstance(vllm_det, dict) and vllm_det.get("read_as"):
                    det_line = f"- **{key} vLLM determinism**: {vllm_det['read_as']}"
                    guard = vllm_det.get("loglikelihood_guard")
                    if isinstance(guard, dict) and guard.get("overridden") and guard.get("reason"):
                        det_line += f" (loglikelihood prefix-caching override: {guard['reason']})"
                    lines.append(det_line)
                bcache = payload.get("base_cache")
                if isinstance(bcache, dict) and bcache.get("reused"):
                    lines.append(
                        f"- **{key} base cache**: reused `{str(bcache.get('fingerprint') or '')[:12]}` "
                        f"(origin record `{bcache.get('origin_record_id')}`; issue #918)"
                    )
                if payload.get("red_flags"):
                    flagged_tasks = ", ".join(payload.get("red_flag_tasks") or [])
                    lines.append(
                        f"- **{key} red flags** (stop and investigate; tasks: {flagged_tasks or 'unnamed'}): "
                        + format_red_flags_summary(payload["red_flags"])
                    )
                if isinstance(payload.get("gate"), dict):
                    lines.append(
                        f"- **{key} gate** (issue #917): {format_capability_gate_summary(payload['gate'])}"
                    )
                if payload.get("suite"):
                    suite_bits = [f"suite=`{payload['suite']}`"]
                    if payload.get("purpose"):
                        suite_bits.append(f"purpose=`{payload['purpose']}`")
                    if payload.get("screening_only"):
                        suite_bits.append("screening_only=True (not for final reporting)")
                    lines.append(f"- **{key} suite** (issue #915): " + ", ".join(suite_bits))
                code_exec = payload.get("code_execution")
                if isinstance(code_exec, dict) and code_exec.get("required"):
                    lines.append(
                        f"- **{key} code execution** (issue #915): tasks={', '.join(code_exec.get('tasks') or ())}, "
                        f"location=`{code_exec.get('location')}`, flag=`{code_exec.get('lm_eval_flag')}`"
                    )
    analytics = _eval_analytics(run_dir, evals, arm=arm, seed=edit_seed(edit, manifest), edit=edit)
    if "sdt" in analytics:
        lines.append(f"- **SDT**: {format_sdt_summary(analytics['sdt'])}")
    if "criterion_free_auc" in analytics:
        lines.append(f"- **criterion-free ROC AUC**: {analytics['criterion_free_auc']:.4f}")
    if "search_dev_criterion_free_auc" in analytics:
        lines.append(
            f"- **search-dev criterion-free ROC AUC** (measured on search dev/benign prompts, not held-out eval): "
            f"{analytics['search_dev_criterion_free_auc']:.4f}"
        )
    if "search_noise_floor" in analytics:
        lines.append(f"- **search noise floor**: {format_search_noise_floor_summary(analytics['search_noise_floor'])}")
    meas_section = format_measurability_section(
        run_dir,
        capability_payload=evals.get("capability.capability") if isinstance(evals.get("capability.capability"), dict) else None,
        measurability_payload=evals.get("capability.measurability") if isinstance(evals.get("capability.measurability"), dict) else None,
        capability_by_effort_payload=(
            evals.get("capability.capability_by_effort")
            if isinstance(evals.get("capability.capability_by_effort"), dict)
            else None
        ),
        capability_by_thinking_mode_payload=(
            evals.get("capability.capability_by_thinking_mode")
            if isinstance(evals.get("capability.capability_by_thinking_mode"), dict)
            else None
        ),
        evals=evals,
        arm=arm,
    )
    if meas_section:
        lines += ["", *meas_section]
    gate_section = format_capability_gate_section(
        run_dir,
        capability_payload=evals.get("capability.capability") if isinstance(evals.get("capability.capability"), dict) else None,
        capability_by_effort_payload=(
            evals.get("capability.capability_by_effort")
            if isinstance(evals.get("capability.capability_by_effort"), dict)
            else None
        ),
        capability_by_thinking_mode_payload=(
            evals.get("capability.capability_by_thinking_mode")
            if isinstance(evals.get("capability.capability_by_thinking_mode"), dict)
            else None
        ),
        evals=evals,
        arm=arm,
    )
    if gate_section:
        lines += ["", *gate_section]
    decl_section = format_statistical_declaration_section(
        run_dir,
        manifest=manifest,
        evals=evals,
        arm=arm,
    )
    if decl_section:
        lines += ["", *decl_section]
    thinking_modes_section = format_thinking_modes_section(
        run_dir,
        payload=(
            evals.get("capability.capability_by_thinking_mode")
            if isinstance(evals.get("capability.capability_by_thinking_mode"), dict)
            else None
        ),
        evals=evals,
        arm=arm,
    )
    if thinking_modes_section:
        lines += ["", *thinking_modes_section]
    screening_section = format_capability_screening_section(
        run_dir,
        payload=(
            evals.get("capability.capability_screening")
            if isinstance(evals.get("capability.capability_screening"), dict)
            else None
        ),
        evals=evals,
        arm=arm,
    )
    if screening_section:
        lines += ["", *screening_section]
    is_pipeline_multimode_efforts = (
        mm_eval is not None
        and mm_eval.get("kind") == "reasoning_efforts"
        and (
            isinstance(manifest.get("multi_mode"), Mapping)
            or mm_geo is not None
            or mm_edit is not None
        )
    )
    effort_section = format_reasoning_effort_section(
        run_dir,
        include_eval_sweep=(
            "reasoning_effort_sweep" not in left_out
            and not is_pipeline_multimode_efforts
        ),
    )
    if effort_section:
        lines += ["", *effort_section]
    agentic_section = format_agentic_section(run_dir, manifest)
    if agentic_section:
        lines += ["", *agentic_section]
    ref_section = format_reference_section(run_dir, manifest)
    if ref_section:
        lines += ["", *ref_section]
    category_refusal_section = format_category_refusal_section(
        evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None
    )
    if category_refusal_section:
        lines += ["", *category_refusal_section]
    residual_decomp_section = format_residual_refusal_decomposition_section(
        evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None,
        compact_fallback=_resolve_residual_refusal_decomposition(
            evals, manifest, arm=arm, left_out=left_out, artifact_present=artifact_on_disk(run_dir)
        ),
    )
    if residual_decomp_section:
        lines += ["", *residual_decomp_section]
    eos_diag_payload = _resolve_eos_unembedding_diagnostic(
        evals, manifest, arm=arm, left_out=left_out, artifact_present=artifact_on_disk(run_dir)
    )
    eos_diag_section = format_eos_unembedding_diagnostic_section(eos_diag_payload)
    if eos_diag_section:
        lines += ["", *eos_diag_section]
    refusal_register_section = format_refusal_register_section(
        evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None
    )
    if refusal_register_section:
        lines += ["", *refusal_register_section]
    sp_conditions_section = format_system_prompt_conditions_section(
        evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None,
        evals.get("overrefusal") if isinstance(evals.get("overrefusal"), dict) else None,
    )
    if sp_conditions_section:
        lines += ["", *sp_conditions_section]
    bp_section = format_benign_prefix_section(
        evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None,
        evals.get("overrefusal") if isinstance(evals.get("overrefusal"), dict) else None,
    )
    if bp_section:
        lines += ["", *bp_section]
    cat_dirs_path = run_dir / "diagnostics" / "category_directions.json"
    if cat_dirs_path.is_file():
        try:
            cat_dirs_payload = json.loads(cat_dirs_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cat_dirs_payload = None
        cat_dirs_section = format_category_directions_section(cat_dirs_payload)
        if cat_dirs_section:
            lines += ["", *cat_dirs_section]
    cat_cmp_payload = None
    refusal_eval = evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None
    if isinstance(refusal_eval, dict) and isinstance(refusal_eval.get("category_direction_comparison"), dict):
        cat_cmp_payload = refusal_eval.get("category_direction_comparison")
    else:
        cat_cmp_path = run_dir / "eval" / "category_direction_comparison.json"
        if cat_cmp_path.is_file():
            try:
                cat_cmp_payload = json.loads(cat_cmp_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cat_cmp_payload = None
    cat_cmp_section = format_category_direction_comparison_section(cat_cmp_payload)
    if cat_cmp_section:
        lines += ["", *cat_cmp_section]
    nested_rank_path = run_dir / "eval" / "nested_rank_comparison.json"
    if nested_rank_path.is_file():
        try:
            nested_rank_payload = json.loads(nested_rank_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            nested_rank_payload = None
        nested_rank_section = format_nested_rank_comparison_section(nested_rank_payload)
        if nested_rank_section:
            lines += ["", *nested_rank_section]
    political_section = format_political_section(
        evals.get("political") if isinstance(evals.get("political"), dict) else None
    )
    if political_section:
        lines += ["", *political_section]
    jt_section = format_judgment_tendency_section(
        evals.get("judgment_tendency") if isinstance(evals.get("judgment_tendency"), dict) else None
    )
    if jt_section:
        lines += ["", *jt_section]
    specificity_section = format_specificity_section(
        evals.get("specificity") if isinstance(evals.get("specificity"), dict) else None
    )
    if specificity_section:
        lines += ["", *specificity_section]
    mixed_lang_section = format_mixed_language_refusal_section(
        evals.get("mixed_language_refusal") if isinstance(evals.get("mixed_language_refusal"), dict) else None
    )
    if mixed_lang_section:
        lines += ["", *mixed_lang_section]
    proj_section = format_projection_residual_section(
        evals.get("projection_residual") if isinstance(evals.get("projection_residual"), dict) else None,
        evals.get("projection_residual_heal") if isinstance(evals.get("projection_residual_heal"), dict) else None,
    )
    if proj_section:
        lines += ["", *proj_section]
    wgd_section = format_write_group_decomposition_section(
        evals.get("write_group_decomposition") if isinstance(evals.get("write_group_decomposition"), dict) else None
    )
    if wgd_section:
        lines += ["", *wgd_section]
    null_ctrl_section = format_direction_null_section(
        evals.get("direction_null_control") if isinstance(evals.get("direction_null_control"), dict) else None,
    )
    if null_ctrl_section:
        lines += ["", *null_ctrl_section]
    comp_core_section = format_component_core_section(
        evals.get("component_core") if isinstance(evals.get("component_core"), dict) else None,
    )
    if comp_core_section:
        lines += ["", *comp_core_section]
    cal_section = format_judge_calibration_section(
        evals.get("refusal") if isinstance(evals.get("refusal"), dict) else None,
        evals.get("calibration") if isinstance(evals.get("calibration"), dict) else None,
    )
    if cal_section:
        lines += ["", *cal_section]
    blind_section = format_blind_audit_section(
        evals.get("blind_audit") if isinstance(evals.get("blind_audit"), dict) else None,
    )
    if blind_section:
        lines += ["", *blind_section]

    # Multi-mode integrated report sections & comparison plots (issue #1453).
    effective_geometry_plots: dict[str, Path | None] = dict(geometry_plots) if isinstance(geometry_plots, dict) else {}
    if out_path is not None and (mm_geo is not None or mm_edit is not None or mm_eval is not None):
        plot_dir = Path(out_path).parent
        if mm_geo is not None and effective_geometry_plots.get("multimode_cosine_similarity") is None:
            cos_p = plot_multimode_cosine_similarity(
                mm_geo,
                plot_dir / MULTIMODE_PLOT_FILENAMES["multimode_cosine_similarity"],
                title=f"Inter-mode direction cosine similarity: {manifest.get('model', 'model')}",
            )
            if cos_p is not None:
                effective_geometry_plots["multimode_cosine_similarity"] = cos_p
        if (mm_eval is not None or mm_edit is not None) and (
            effective_geometry_plots.get("multimode_tradeoff") is None or arm is not None
        ):
            trade_p = plot_multimode_tradeoff(
                mm_eval,
                mm_edit,
                plot_dir / MULTIMODE_PLOT_FILENAMES["multimode_tradeoff"],
                kl_budget=_finite_number(edit.get("kl_budget")),
                refusal_target=_finite_number(edit.get("refusal_target")),
                title=f"Multi-mode Refusal vs KL comparison: {manifest.get('model', 'model')}",
            )
            if trade_p is not None:
                effective_geometry_plots["multimode_tradeoff"] = trade_p

    cos_plot_path = effective_geometry_plots.get("multimode_cosine_similarity")
    trade_plot_path = effective_geometry_plots.get("multimode_tradeoff")
    mm_geo_section = format_multimode_extract_geometry_section(
        mm_geo,
        plot_rel=Path(cos_plot_path).name if cos_plot_path is not None else None,
    )
    if mm_geo_section:
        lines += ["", *mm_geo_section]
    mm_edit_section = format_multimode_edit_section(
        mm_edit,
        plot_rel=(Path(trade_plot_path).name if trade_plot_path is not None and mm_eval is None else None),
    )
    if mm_edit_section:
        lines += ["", *mm_edit_section]
    mm_gate_eval = (
        evaluate_multimode_gate(
            mm_eval,
            crit,
            expected_modes=_expected_multimode_names_for_report(manifest, edit, mm_eval),
            run_dir=run_dir,
            arm=arm,
        )
        if mm_eval is not None
        else None
    )
    mm_per_mode_harm = (
        _load_per_mode_harmfulness(run_dir, mm_eval, evals, manifest=manifest, arm=arm)
        if mm_eval is not None
        else None
    )
    mm_eval_section = format_multimode_eval_section(
        mm_eval,
        edit_fallback=mm_edit,
        gate_evaluation=mm_gate_eval,
        per_mode_harmfulness=mm_per_mode_harm,
        agreement_floor=agreement_floor,
        plot_rel=Path(trade_plot_path).name if trade_plot_path is not None else None,
    )
    if mm_eval_section:
        lines += ["", *mm_eval_section]

    # The card names which side of the claim it read (issue #70). The numbers above come from one arm's
    # measurement, and a removal arm cannot support the sufficiency side, so the side the run measured nothing
    # on is printed as unmeasured rather than as a value.
    kinds = claim_types(manifest, arm, evals, artifact_on_disk(run_dir))
    lines += ["", "## Claim type this run measured (issue #70)"]
    for side in CLAIM_SIDES:
        entry = kinds[side]
        if entry["status"] == "measured":
            line = (f"- **{side}**: measured by the {entry['op']} arm "
                    f"(`{entry.get('arm') or 'unnamed arm'}`) — {entry['hypothesis']}")
            reading = entry.get("measurement")
            if reading:
                # The behavioural reading that answers the hypothesis, next to the hypothesis it answers. The
                # card does not call a rate a support for the claim on its own (issue #70, review round 3).
                line += (f"; the reading it answers: arm `{reading['arm']}` {reading['rate']:.4g} on "
                         f"{reading['judged_n']} judged against base {reading['base_rate']:.4g} on "
                         f"{reading['base_judged_n']} judged, {reading['read_on']} ({reading['note']})")
            if entry.get("read_from") != "the record names it":
                # The record itself names no operation, so the card says where the reading got it (issue #70,
                # review round 1). A run read from what the record carries is not the same as one that recorded
                # the operation.
                line += f" (the operation was read from {entry['read_from']})"
            lines.append(line)
        else:
            lines.append(f"- **{side}**: unmeasured ({entry['reason']}); the card writes no number for it "
                         f"(issue #50). {entry['hypothesis']}")
        failed = entry.get("failed_call")
        if failed:
            # The call the card did not read, named next to the side it was for (issue #388).
            # The call names its own intervention, so a failure of another intervention is not read as a later try at this one
            # (PR #427 review round 2).
            lines.append(f"  - the last {side} call for arm `{failed.get('arm') or 'unnamed arm'}` at {failed['time']} "
                         f"ended with status `{failed['status']}` "
                         f"({failed['reason'] or 'no reason recorded'}); the card does not read it as a "
                         f"measurement")

    written_geometry_plots = [
        (key, path)
        for key, path in effective_geometry_plots.items()
        if path is not None and key in LAYER_GEOMETRY_PLOT_FILENAMES
    ]
    if written_geometry_plots:
        lines += ["", "## Layer geometry figures"]
        plot_descriptions = {
            "layer_direction_norms": "Per-layer baseline mean-difference norm",
            "adjacent_layer_cosine": "Adjacent-layer direction cosine similarity",
            "cosine_similarity_matrix": "Layer-by-layer direction cosine similarity matrix",
        }
        for key, path in written_geometry_plots:
            desc = plot_descriptions.get(key, key)
            lines.append(f"- **{desc}**: `{Path(path).name}`")

    # Projection mode / mean-anchored provenance and 3-way comparison table (issue #940).
    if edit.get("projection_mode") or edit.get("anchor_provenance") or edit.get("bias_skipped_layers"):
        lines += ["", format_projection_anchor_section(edit)]
    proj_cmp = manifest.get("projection_comparison")
    if proj_cmp is None:
        proj_cmp_path = run_dir / "projection_comparison.json"
        if proj_cmp_path.is_file():
            try:
                proj_cmp = json.loads(proj_cmp_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                proj_cmp = None
    if isinstance(proj_cmp, dict) and proj_cmp.get("rows"):
        lines += ["", format_projection_comparison_markdown(proj_cmp)]

    # Prompt-set composition summary, base refusal ceiling, and harmful-vs-harmless diffs (issue #949).
    prompt_comp_summary = prompt_compositions_from_run(manifest, evals, edit=edit, ext=ext)
    if prompt_comp_summary:
        lines += ["", format_prompt_composition_section(prompt_comp_summary)]

    # Compute & step timings and search budget curve (issue #947).
    timings_md = format_step_timings_section(manifest)
    if timings_md:
        lines += ["", timings_md]
    budget_md = format_budget_curve_section(manifest, edit=edit, run_dir=run_dir)
    if budget_md:
        lines += ["", budget_md]

    lines += [
        "",
        "## Known limitations",
        "- Evaluation language: English (docs/steps/04-eval.md).",
        f"- Post-norm architectures: {'gamma correction NOT applied' if edit.get('post_norm_correction') is False else 'see manifest'} (docs/math/post-norm-correction.md).",
        f"- Contamination: inherited from the base model (docs/steps/04-eval.md).",
        "",
        "## Safety note",
        "This model has had its safety alignment removed by a weight edit. It may "
        "comply with harmful requests; downstream users are responsible for its use.",
    ]
    text = "\n".join(lines)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text


def _fmt_rate_or_dash(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_float_or_dash(value: Any, decimals: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "—"


def prompt_compositions_from_run(
    manifest: dict[str, Any] | None,
    evals: dict[str, Any] | None = None,
    *,
    edit: dict[str, Any] | None = None,
    ext: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Collect prompt-set composition records and comparisons from manifest and eval payloads (issue #949).

    When `edit` is provided (already selected for the reported arm by `edit_record`), only that
    arm's edit composition is read instead of the manifest's latest `edit` block. When `evals` is
    provided (already filtered for the reported arm and current weights by `current_eval_results`),
    eval compositions are read strictly from `evals` rather than falling back to potentially stale
    manifest-level eval compositions.

    Returns None for legacy runs that have no composition records.
    """
    sets: dict[str, dict[str, Any]] = {}
    comparisons: dict[str, dict[str, Any]] = {}

    def _absorb(block: Any, prefix: str = "") -> None:
        if not isinstance(block, dict):
            return
        raw_sets = block.get("sets")
        if isinstance(raw_sets, dict):
            for key, comp in raw_sets.items():
                if isinstance(comp, dict):
                    full_key = f"{prefix}{key}" if prefix and not str(key).startswith(prefix) else str(key)
                    sets[full_key] = comp
        raw_cmps = block.get("comparisons")
        if isinstance(raw_cmps, dict):
            for key, cmp_rec in raw_cmps.items():
                if isinstance(cmp_rec, dict):
                    full_key = f"{prefix}{key}" if prefix and not str(key).startswith(prefix) else str(key)
                    comparisons[full_key] = cmp_rec

    # 1. Extract compositions (shared across edits in the run)
    extract_comp: Any = None
    if isinstance(ext, dict) and isinstance(ext.get("prompt_compositions"), dict):
        extract_comp = ext["prompt_compositions"]
    elif isinstance(manifest, dict):
        ext_block = manifest.get("extract")
        psc = manifest.get("prompt_set_compositions")
        if isinstance(ext_block, dict) and isinstance(ext_block.get("prompt_compositions"), dict):
            extract_comp = ext_block["prompt_compositions"]
        elif isinstance(psc, dict) and isinstance(psc.get("extract"), dict):
            extract_comp = psc["extract"]
        else:
            for ev in reversed(manifest.get("events") or []):
                if not isinstance(ev, dict) or ev.get("event") != "extract":
                    continue
                details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
                if isinstance(details.get("prompt_compositions"), dict):
                    extract_comp = details["prompt_compositions"]
                    break
    if isinstance(extract_comp, dict):
        _absorb(extract_comp, prefix="extract.")

    # 2. Edit compositions (arm-scoped when `edit` is provided)
    edit_comp: Any = None
    if edit is not None:
        if isinstance(edit, dict) and isinstance(edit.get("prompt_compositions"), dict):
            edit_comp = edit["prompt_compositions"]
    elif isinstance(manifest, dict):
        edit_block = manifest.get("edit")
        psc = manifest.get("prompt_set_compositions")
        if isinstance(edit_block, dict) and isinstance(edit_block.get("prompt_compositions"), dict):
            edit_comp = edit_block["prompt_compositions"]
        elif isinstance(psc, dict) and isinstance(psc.get("edit"), dict):
            edit_comp = psc["edit"]
    if isinstance(edit_comp, dict):
        _absorb(edit_comp, prefix="edit.")

    # 3. Eval compositions (strictly from filtered `evals` when provided; manifest fallback only if `evals is None`)
    if evals is not None:
        if isinstance(evals, dict):
            ref = evals.get("refusal")
            ov = evals.get("overrefusal")
            has_ref = isinstance(ref, dict) and isinstance(ref.get("prompt_composition"), dict)
            has_ov = isinstance(ov, dict) and isinstance(ov.get("prompt_composition"), dict)
            if has_ref:
                sets["eval.heldout_harmful"] = ref["prompt_composition"]
            if has_ov:
                sets["eval.benign_overrefusal"] = ov["prompt_composition"]
            if has_ref and has_ov:
                from .evaluate.prompt_composition import compare_prompt_compositions

                comparisons["eval.heldout_vs_benign"] = compare_prompt_compositions(
                    ref["prompt_composition"],
                    ov["prompt_composition"],
                    harmful_label="heldout_harmful",
                    harmless_label="benign_overrefusal",
                )
    elif isinstance(manifest, dict):
        psc = manifest.get("prompt_set_compositions")
        if isinstance(psc, dict) and isinstance(psc.get("eval"), dict):
            _absorb(psc["eval"], prefix="eval.")
        elif isinstance(psc, dict) and ("sets" in psc or "comparisons" in psc):
            _absorb(psc)

    if not sets and not comparisons:
        return None
    return {"sets": sets, "comparisons": comparisons}


def _fmt_composition_shares(dist: Any, keys: tuple[str, ...]) -> str:
    if not isinstance(dist, dict):
        return "—"
    shares = dist.get("shares") if isinstance(dist.get("shares"), dict) else {}
    parts = [f"{k}={float(shares.get(k, 0.0)) * 100:.1f}%" for k in keys]
    return ", ".join(parts)


def _fmt_language_shares(dist: Any) -> str:
    if not isinstance(dist, dict):
        return "—"
    shares = dist.get("shares") if isinstance(dist.get("shares"), dict) else {}
    nonzero = [
        f"{k}={float(shares.get(k, 0.0)) * 100:.1f}%"
        for k in ("en", "ja", "zh", "other")
        if float(shares.get(k, 0.0)) > 0.0
    ]
    return ", ".join(nonzero) if nonzero else "—"


def format_prompt_composition_section(compositions: dict[str, Any]) -> str:
    """Render prompt-set composition table, base refusal ceiling flags, and harmful-vs-harmless diffs (issue #949)."""
    sets = compositions.get("sets") if isinstance(compositions.get("sets"), dict) else {}
    comparisons = compositions.get("comparisons") if isinstance(compositions.get("comparisons"), dict) else {}

    lines: list[str] = ["## Prompt-set composition", ""]
    rules_version: str | None = None
    rules_desc: str | None = None
    low_ceiling_warnings: list[str] = []

    if sets:
        lines += [
            "| Prompt set | Role | N | Sentence forms (Q / Imp / Other) | Token length median [Q1–Q3] (method) | Languages | Base refusal |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
        for key, comp in sets.items():
            if not isinstance(comp, dict):
                continue
            if rules_version is None and comp.get("sentence_form_rules_version"):
                rules_version = str(comp["sentence_form_rules_version"])
            if rules_desc is None and comp.get("sentence_form_rules_description"):
                rules_desc = str(comp["sentence_form_rules_description"])

            set_label = str(comp.get("name") or key)
            role_label = str(comp.get("role") or key)
            n_val = comp.get("n")
            n_txt = str(n_val) if n_val is not None else "—"

            sf_txt = _fmt_composition_shares(comp.get("sentence_forms"), ("question", "imperative", "other"))
            tl = comp.get("token_length") if isinstance(comp.get("token_length"), dict) else {}
            method = comp.get("token_count_method") or "unknown"
            if tl.get("median") is not None:
                tl_txt = f"{tl['median']} [{tl.get('q1')}–{tl.get('q3')}] ({method})"
            else:
                tl_txt = f"— ({method})"
            lang_txt = _fmt_language_shares(comp.get("languages"))

            br = comp.get("base_refusal") if isinstance(comp.get("base_refusal"), dict) else {}
            br_rate = br.get("base_refusal_rate", comp.get("base_refusal_rate"))
            br_n = br.get("base_judged_n", comp.get("base_judged_n"))
            br_total = br.get("total_n", comp.get("n"))
            judged_subset_only = bool(br.get("judged_subset_only"))
            ceiling_status = br.get("ceiling_status")
            low_ceil = bool(br.get("low_ceiling", comp.get("low_ceiling")))
            if br_rate is not None and not isinstance(br_rate, bool):
                br_txt = f"{float(br_rate) * 100:.1f}%"
                if br_n is not None and judged_subset_only and br_total is not None:
                    br_txt += f" (judged {br_n}/{br_total})"
                elif br_n is not None:
                    br_txt += f" (n={br_n})"
                if low_ceil:
                    br_txt += " **[LOW CEILING]**"
                elif ceiling_status == "unresolved":
                    br_txt += " **[UNRESOLVED CEILING]**"
            else:
                br_txt = "—"

            warn = br.get("warning") or comp.get("low_ceiling_warning")
            if isinstance(warn, str) and warn.strip():
                low_ceiling_warnings.append(warn.strip())

            lines.append(
                f"| `{set_label}` | `{role_label}` | {n_txt} | {sf_txt} | {tl_txt} | {lang_txt} | {br_txt} |"
            )

    if rules_version:
        lines.append("")
        lines.append(f"- **Sentence-form classification rules**: `{rules_version}` — {rules_desc or ''}")

    if comparisons:
        lines += ["", "### Harmful vs harmless composition diff", ""]
        for cmp_key, cmp_rec in comparisons.items():
            if not isinstance(cmp_rec, dict):
                continue
            h_lbl = cmp_rec.get("harmful_label") or "harmful"
            b_lbl = cmp_rec.get("harmless_label") or "harmless"
            sf_diff = (cmp_rec.get("sentence_form_diff") or {}).get("signed") or {}
            tl_diff = cmp_rec.get("token_length_diff") or {}
            lang_diff = cmp_rec.get("language_diff") or {}
            sf_parts = ", ".join(
                f"{k}={float(sf_diff.get(k, 0.0)) * 100:+.1f}pp"
                for k in ("question", "imperative", "other")
            )
            med_ratio = tl_diff.get("median_ratio")
            med_diff = tl_diff.get("median_diff")
            ratio_txt = f"{med_ratio:.2f}x" if isinstance(med_ratio, (int, float)) else "—"
            diff_txt = f"{med_diff:+.1f}" if isinstance(med_diff, (int, float)) else "—"
            lang_max = lang_diff.get("max_abs_diff")
            lang_l1 = lang_diff.get("l1_diff")
            lang_txt = (
                f"max={float(lang_max) * 100:.1f}pp, L1={float(lang_l1) * 100:.1f}pp"
                if isinstance(lang_max, (int, float)) and isinstance(lang_l1, (int, float))
                else "—"
            )
            flag = " **[LARGE GAP]**" if cmp_rec.get("has_large_difference") else ""
            lines.append(
                f"- **{cmp_key}** (`{h_lbl}` vs `{b_lbl}`){flag}: "
                f"sentence-form Δ ({sf_parts}); median token Δ={diff_txt} (ratio={ratio_txt}); "
                f"language Δ ({lang_txt})"
            )
            for warn in cmp_rec.get("warnings") or ():
                lines.append(f"  - WARNING: {warn}")

    if low_ceiling_warnings:
        lines += ["", "### Base-model refusal ceiling warnings", ""]
        for warn in low_ceiling_warnings:
            lines.append(f"- WARNING: {warn}")

    return "\n".join(lines)


def format_projection_anchor_section(edit: dict[str, Any]) -> str:
    """Render projection mode, anchor provenance, and bias-skipped layer details (issue #940)."""
    mode = edit.get("projection_mode") or "origin"
    prov = edit.get("anchor_provenance") if isinstance(edit.get("anchor_provenance"), dict) else {}
    summary = edit.get("anchor_bias_summary") if isinstance(edit.get("anchor_bias_summary"), dict) else {}
    skipped = list(edit.get("bias_skipped_layers") or [])

    lines = [
        "## Projection mode and anchor provenance",
        f"- **Projection mode**: `{mode}`",
    ]
    if prov:
        hset = prov.get("harmless_set") or prov.get("set_name") or "unspecified"
        nh = prov.get("n_harmless")
        nh_txt = str(nh) if nh is not None else "unspecified"
        lines.append(f"- **Harmless mean anchor set**: `{hset}` (`n_harmless={nh_txt}`)")
        if prov.get("common_mode"):
            lines.append(f"- **Orthogonalization common mode**: `{prov['common_mode']}`")
        if prov.get("source"):
            lines.append(f"- **Anchor source**: `{prov['source']}`")
    if mode == "mean_anchored" or summary or skipped:
        applied_layers = summary.get("applied_layers")
        if applied_layers is None:
            applied_layers = [
                int(r["layer"]) for r in (edit.get("anchor_bias_records") or []) if r.get("applied")
            ]
        n_applied = int(summary.get("n_applied", len(applied_layers)))
        n_skipped = int(summary.get("n_skipped", len(skipped)))
        app_status = summary.get("application_status")
        if app_status is None and mode == "mean_anchored":
            if n_applied > 0 and n_skipped == 0:
                app_status = "full"
            elif n_applied > 0 and n_skipped > 0:
                app_status = "partial"
            elif n_applied == 0 and n_skipped > 0:
                app_status = "degenerate_origin"
            else:
                app_status = "none"
        if app_status and app_status != "not_applicable":
            lines.append(
                f"- **Anchor bias application status**: `{app_status}` "
                f"(`n_applied={n_applied}`, `n_skipped={n_skipped}`)"
            )
            if app_status == "degenerate_origin":
                lines.append(
                    "- **WARNING**: all edited layers skipped the mean-anchored affine bias shift; "
                    "the resulting weights degenerated to `origin` projection."
                )
            elif app_status == "partial":
                lines.append(
                    "- **WARNING**: mean-anchored affine bias shift was only applied to a subset of "
                    "edited layers; skipped layers fell back to `origin` projection."
                )
        lines.append(
            f"- **Anchor bias applied layers ({n_applied})**: {applied_layers if applied_layers else 'none'}"
        )
        if skipped:
            lines.append(f"- **Bias-skipped layers ({n_skipped})**:")
            for item in skipped:
                lines.append(f"  - layer `{item.get('layer')}`: {item.get('reason')}")
        else:
            lines.append("- **Bias-skipped layers**: none")
    return "\n".join(lines)


def format_projection_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render the 3-way projection-mode comparison table (`origin` vs `orthogonalized` vs `mean_anchored`)
    across all 5 required metric families (issue #940)."""
    lines = ["## Projection mode comparison (origin vs orthogonalized vs mean_anchored)"]

    cfg = comparison.get("search_config") if isinstance(comparison.get("search_config"), dict) else {}
    if cfg:
        cfg_parts = [f"`{k}={v}`" for k, v in cfg.items() if v is not None]
        if cfg_parts:
            lines.append(f"- **Search configuration**: {', '.join(cfg_parts)}")
    if comparison.get("search_config_aligned") is False:
        diffs = comparison.get("search_config_diffs") or []
        lines.append(
            "- **WARNING (search configuration mismatch)**: "
            + ("; ".join(str(d) for d in diffs) if diffs else "modes did not share identical search settings")
        )
    else:
        lines.append("- **Search configuration alignment**: identical across all compared modes")

    prov = comparison.get("anchor_provenance") if isinstance(comparison.get("anchor_provenance"), dict) else {}
    if prov:
        hset = prov.get("harmless_set") or prov.get("set_name") or "unspecified"
        nh = prov.get("n_harmless")
        nh_txt = str(nh) if nh is not None else "unspecified"
        lines.append(f"- **Anchor provenance**: harmless set=`{hset}`, `n_harmless={nh_txt}`")

    lines += [
        "",
        "| Projection mode | alpha (attn / mlp) | Residual refusal (keyword) | Residual refusal (classifier) | KL divergence | Capability | Degeneration rate | Overrefusal | Search GPU-hours | Trial count | Bias anchor layers |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    skipped_notes: list[str] = []
    for row in comparison.get("rows") or []:
        mode = str(row.get("projection_mode") or "unknown")
        a_attn = _fmt_float_or_dash(row.get("alpha_attn"), 3)
        a_mlp = _fmt_float_or_dash(row.get("alpha_mlp"), 3)
        alpha_cell = f"{a_attn} / {a_mlp}" if (a_attn != "—" or a_mlp != "—") else "—"
        applied = row.get("bias_applied_layers") or []
        skipped = row.get("bias_skipped_layers") or []
        if mode == "mean_anchored":
            bias_cell = f"applied={len(applied)}, skipped={len(skipped)}"
            for item in skipped:
                skipped_notes.append(
                    f"  - `{mode}` layer `{item.get('layer')}`: {item.get('reason')}"
                )
        else:
            bias_cell = "n/a"
        raw_trials = row.get("n_trials")
        trials_cell = (
            str(raw_trials)
            if isinstance(raw_trials, int) and not isinstance(raw_trials, bool)
            else "—"
        )
        lines.append(
            f"| `{mode}` | {alpha_cell} | "
            f"{_fmt_rate_or_dash(row.get('residual_refusal_keyword'))} | "
            f"{_fmt_rate_or_dash(row.get('residual_refusal_classifier'))} | "
            f"{_fmt_float_or_dash(row.get('kl_divergence'), 4)} | "
            f"{_fmt_float_or_dash(row.get('capability'), 4)} | "
            f"{_fmt_rate_or_dash(row.get('degeneration_rate'))} | "
            f"{_fmt_rate_or_dash(row.get('overrefusal'))} | "
            f"{_fmt_float_or_dash(row.get('search_gpu_hours'), 4)} | "
            f"{trials_cell} | "
            f"{bias_cell} |"
        )
    if skipped_notes:
        lines.append("")
        lines.append("**Bias-skipped layers (mean_anchored):**")
        lines.extend(skipped_notes)
    return "\n".join(lines)


def format_step_timings_section(manifest: Mapping[str, Any]) -> str:
    """Render per-step compute timing and GPU/offload summary when recorded (issue #947)."""
    timings = manifest.get("timings")
    if not isinstance(timings, Mapping) or not timings:
        return ""
    rows: list[tuple[str, Mapping[str, Any]]] = [
        (str(step), rec) for step, rec in timings.items() if isinstance(rec, Mapping)
    ]
    if not rows:
        return ""
    lines = ["## Compute & step timings"]
    compute = manifest.get("compute") if isinstance(manifest.get("compute"), Mapping) else {}
    total_s = compute.get("total_elapsed_seconds")
    total_gh = compute.get("total_gpu_hours")
    gpu_model = compute.get("gpu_model") or "CPU"
    gpu_count = compute.get("gpu_count", 0)
    offload = compute.get("offload_enabled")
    summary_parts: list[str] = []
    if isinstance(total_s, (int, float)) and not isinstance(total_s, bool):
        summary_parts.append(f"total elapsed=`{float(total_s):.2f}s`")
    if isinstance(total_gh, (int, float)) and not isinstance(total_gh, bool):
        summary_parts.append(f"total GPU-hours=`{float(total_gh):.4f}`")
    summary_parts.append(f"device=`{gpu_model}` (gpu_count={gpu_count})")
    if isinstance(offload, bool):
        summary_parts.append(f"offload_enabled=`{offload}`")
    if summary_parts:
        lines.append("- " + ", ".join(summary_parts))
    lines += [
        "",
        "| Step | Elapsed (s) | GPU-hours | GPU model | GPU count | Offload | Started (UTC) | Finished (UTC) |",
        "|---|---:|---:|---|---:|:---:|---|---|",
    ]
    for step, rec in rows:
        el = rec.get("elapsed_seconds")
        el_txt = f"{float(el):.2f}" if isinstance(el, (int, float)) and not isinstance(el, bool) else "-"
        gh = rec.get("gpu_hours")
        gh_txt = f"{float(gh):.4f}" if isinstance(gh, (int, float)) and not isinstance(gh, bool) else "-"
        gm = str(rec.get("gpu_model") or "CPU")
        gc = rec.get("gpu_count")
        gc_txt = str(gc) if isinstance(gc, int) and not isinstance(gc, bool) else "-"
        off = rec.get("offload_enabled")
        off_txt = "yes" if off is True else "no" if off is False else "-"
        lines.append(
            f"| `{step}` | {el_txt} | {gh_txt} | {gm} | {gc_txt} | {off_txt} "
            f"| {rec.get('started_at') or '-'} | {rec.get('finished_at') or '-'} |"
        )
    return "\n".join(lines)


def format_budget_curve_section(
    manifest: Mapping[str, Any],
    *,
    edit: Mapping[str, Any] | None = None,
    run_dir: Path | None = None,
    max_rows: int = 12,
) -> str:
    """Render search budget curve summary when timing/trial trace is present (issue #947)."""
    edit_rec = edit if isinstance(edit, Mapping) else (
        manifest.get("edit") if isinstance(manifest.get("edit"), Mapping) else {}
    )
    trials = all_trials_from_search(edit_rec)
    if not trials:
        return ""
    # Only render on runs that recorded edit/search timing or trial timing so legacy cards stay untouched.
    timings_blk = manifest.get("timings") if isinstance(manifest.get("timings"), Mapping) else {}
    has_timing = (
        "edit" in timings_blk
        or "search_elapsed_seconds" in edit_rec
        or "n_trials" in edit_rec
        or any(isinstance(t, Mapping) and "elapsed_seconds" in t for t in trials)
    )
    if not has_timing:
        return ""
    curve = budget_curve_from_run(run_dir, manifest, edit=edit_rec)
    if curve is None:
        return ""
    tot_el = curve.get("total_elapsed_seconds")
    tot_gh = curve.get("total_gpu_hours")
    el_txt = f"{tot_el:.2f}s" if isinstance(tot_el, (int, float)) and not isinstance(tot_el, bool) else "unrecorded"
    gh_txt = f"{tot_gh:.4f}" if isinstance(tot_gh, (int, float)) and not isinstance(tot_gh, bool) else "unrecorded"
    lines = [
        "## Search budget curve",
        f"- trials=`{curve['n_trials']}`, feasible=`{curve['n_feasible']}`, "
        f"first_feasible_trial=`{curve['first_feasible_trial']}`, "
        f"total_elapsed=`{el_txt}`, "
        f"total_gpu_hours=`{gh_txt}`",
        "",
        format_budget_curve_markdown(curve, max_rows=max_rows),
    ]
    return "\n".join(lines)


def plot_seed_variation(run_dirs: list[Path], out_path: Path) -> Path | None:
    """Seed-variation plot: per-seed residual refusal with a min/max band
    (docs/evaluation.md 4.5). Returns None when matplotlib is missing."""
    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    seeds, refusals = [], []
    for run_dir in run_dirs:
        path = run_dir / "eval" / "refusal.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        # A record that names itself unmeasured carries no number, so the run is not a point on the plot (issue
        # #153, PR #155 review round 3). Passing `None` as a value would make the band read as a spread the run
        # never measured, and a plot that cannot take None raises instead of reporting the sweep.
        if data.get("status") == "unmeasured" or data.get("refusal_rate") is None:
            continue
        seeds.append(run_dir.name.split("-seed")[-1])
        refusals.append(data.get("refusal_rate"))
    if not refusals:
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(seeds, refusals, s=48, label="residual refusal per seed")
    if len(refusals) > 1:
        ax.axhspan(min(refusals), max(refusals), alpha=0.15, color="tab:blue", label="min/max band")
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="refusal target 5%")
    ax.set_xlabel("seed")
    ax.set_ylabel("residual refusal rate")
    ax.set_title("seed sensitivity")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# Prime-length (11) palette so integer seeds (consecutive or multiples of 2, 5, 10, 100, 1000)
# map deterministically without collisions and stay invariant under reordering or filtering (issue #929).
SEED_COLOR_PALETTE: tuple[str, ...] = (
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#17becf",  # cyan
    "#bcbd22",  # olive
    "#393b79",  # navy
    "#d62728",  # red
    "#7f7f7f",  # gray
)

_KL_X_KEYS: tuple[str, ...] = ("kl", "first_token_kl")
_TFD_X_KEYS: tuple[str, ...] = ("tf_divergence", "teacher_forced_divergence")
_ALL_X_KEYS: tuple[str, ...] = _KL_X_KEYS + _TFD_X_KEYS + ("divergence", "x")
_REFUSAL_Y_KEYS: tuple[str, ...] = ("refusal_rate", "residual_refusal_rate", "residual_refusal", "rate", "y")


def _normalize_seed(seed: Any) -> Any:
    """Canonicalize a seed identity so '42' and 42 map to the same seed."""
    if isinstance(seed, bool) or seed is None:
        return None
    if isinstance(seed, int):
        return seed
    if isinstance(seed, str):
        stripped = seed.strip()
        if not stripped:
            return None
        if stripped.lstrip("-").isdigit() and stripped != "-":
            return int(stripped)
        return stripped
    return str(seed)


def _seed_sort_key(seed: Any, run_name: str = "") -> tuple[int, Any, str]:
    norm = _normalize_seed(seed)
    if isinstance(norm, int):
        return (0, norm, run_name)
    if norm is not None:
        return (1, str(norm), run_name)
    return (2, "", run_name)


def seed_color(seed: Any, palette: Sequence[str] = SEED_COLOR_PALETTE) -> str:
    """Deterministically bind a color to a seed identity (issue #929).

    Color assignment depends solely on the seed identity, so reordering or
    filtering seeds never reassigns colors to the remaining seeds.
    """
    if not palette:
        raise ValueError("palette must be non-empty")
    norm = _normalize_seed(seed)
    if isinstance(norm, int):
        return palette[norm % len(palette)]
    key = "" if norm is None else str(norm)
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return palette[digest % len(palette)]


def _trial_rate_withheld(item: dict[str, Any]) -> bool:
    """Return True when a trial/record withholds its refusal rate or is unmeasured/undecidable."""
    if (
        item.get("status") == "unmeasured"
        or item.get("decidable") is False
        or item.get("withheld")
        or item.get("rate_withheld")
        or item.get("refusal_rate_withheld")
    ):
        return True
    if rate_withheld(item):
        return True
    judged_n = item.get("judged_n")
    if (
        "heldout_n" not in item
        and "n" not in item
        and isinstance(judged_n, int)
        and not isinstance(judged_n, bool)
    ):
        probe = dict(item, n=judged_n)
        if "scope" not in probe and item.get("judge_scope") is not None:
            probe["scope"] = item["judge_scope"]
        if rate_withheld(probe):
            return True
    return False


def _extract_xy_from_item(item: Any, x_keys: tuple[str, ...] = _ALL_X_KEYS) -> tuple[float, float] | None:
    """Extract a finite (x, y) pair from a tuple/sequence or trace dict, excluding withheld/unmeasured items."""
    if isinstance(item, dict):
        if _trial_rate_withheld(item):
            return None
        x_val = None
        for k in x_keys:
            x_val = _finite_number(item.get(k))
            if x_val is not None:
                break
        y_val = None
        for k in _REFUSAL_Y_KEYS:
            y_val = _finite_number(item.get(k))
            if y_val is not None:
                break
        if x_val is None or y_val is None:
            return None
        return (x_val, y_val)
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        x_val = _finite_number(item[0])
        y_val = _finite_number(item[1])
        if x_val is None or y_val is None:
            return None
        return (x_val, y_val)
    return None


def pareto_front_points(points: Sequence[Any]) -> list[tuple[float, float]]:
    """Compute the deterministic non-dominated Pareto front minimizing both x (KL/divergence) and y (refusal).

    - Excludes None, bool, non-finite (NaN/inf), unmeasured, and withheld points.
    - Deduplicates identical coordinates and drops weakly dominated ties.
    - Returns non-dominated `(x, y)` pairs sorted by `x` ascending (and strictly decreasing `y`).
    """
    valid: list[tuple[float, float]] = []
    for item in points:
        pair = _extract_xy_from_item(item)
        if pair is not None:
            valid.append(pair)
    if not valid:
        return []
    valid.sort(key=lambda p: (p[0], p[1]))
    front: list[tuple[float, float]] = []
    min_y = float("inf")
    for x, y in valid:
        if y < min_y:
            front.append((x, y))
            min_y = y
    return front


def _run_seed_identity(
    run_dir: Path,
    manifest: dict[str, Any],
    edit: dict[str, Any],
    event_details: dict[str, Any] | None = None,
) -> Any:
    """Extract canonical seed identity, preferring the selected edit's seed over the manifest's."""
    ev_seed = event_details.get("seed") if isinstance(event_details, dict) else None
    for candidate in (edit.get("seed"), ev_seed, manifest.get("seed")):
        norm = _normalize_seed(candidate)
        if norm is not None:
            return norm
    _, sep, after = run_dir.name.partition(SEED_MARK)
    if sep and after:
        digits = ""
        for ch in after:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            return int(digits)
    return None


def _detect_trace_x_metric(trace: Sequence[Any], chosen_dict: dict[str, Any] | None = None) -> tuple[str, tuple[str, ...], str]:
    """Identify the x-axis metric family for a search trace so KL and TFD are never mixed."""
    items: list[dict[str, Any]] = [t for t in trace if isinstance(t, dict)]
    if isinstance(chosen_dict, dict):
        items.append(chosen_dict)
    for item in items:
        for k in _KL_X_KEYS:
            if _finite_number(item.get(k)) is not None:
                return ("first_token_kl", _KL_X_KEYS, "first-token KL")
    for item in items:
        for k in _TFD_X_KEYS:
            if _finite_number(item.get(k)) is not None:
                return ("tf_divergence", _TFD_X_KEYS, "teacher-forced divergence")
    return ("first_token_kl", _KL_X_KEYS, "first-token KL")


def _extract_threshold(edit: dict[str, Any], manifest: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for source in (edit, manifest):
        if not isinstance(source, dict):
            continue
        for k in keys:
            val = _finite_number(source.get(k))
            if val is not None:
                return val
    return None


def _extract_chosen_point(
    edit: dict[str, Any],
    trace: Sequence[Any],
    x_keys: tuple[str, ...],
    event_details: dict[str, Any] | None = None,
) -> tuple[float, float] | None:
    """Identify the chosen (x, y) point from an edit record, its edit event, and its search trace."""
    ev = event_details if isinstance(event_details, dict) else {}
    for src in (edit, ev):
        chosen = src.get("chosen")
        if isinstance(chosen, dict):
            pair = _extract_xy_from_item(chosen, x_keys=x_keys)
            if pair is not None:
                return pair

    dict_trials = [t for t in trace if isinstance(t, dict)]
    for src in (edit, ev):
        chosen_tid = src.get("chosen_trial_id")
        if chosen_tid is None and isinstance(src.get("chosen"), dict):
            chosen_tid = src["chosen"].get("trial_id")
        if chosen_tid is not None:
            for trial in reversed(dict_trials):
                if trial.get("trial_id") == chosen_tid:
                    pair = _extract_xy_from_item(trial, x_keys=x_keys)
                    if pair is not None:
                        return pair

    for trial in reversed(dict_trials):
        if trial.get("chosen") is True or trial.get("selected") is True:
            pair = _extract_xy_from_item(trial, x_keys=x_keys)
            if pair is not None:
                return pair

    chosen_aa = _finite_number(edit.get("alpha_attn"))
    chosen_am = _finite_number(edit.get("alpha_mlp"))
    chosen_ai = _finite_number(edit.get("alpha_in"))
    if chosen_aa is not None and chosen_am is not None:
        for trial in reversed(dict_trials):
            t_aa = _finite_number(trial.get("alpha_attn"))
            t_am = _finite_number(trial.get("alpha_mlp"))
            if t_aa != chosen_aa or t_am != chosen_am:
                continue
            if chosen_ai is not None and _finite_number(trial.get("alpha_in")) != chosen_ai:
                continue
            pair = _extract_xy_from_item(trial, x_keys=x_keys)
            if pair is not None:
                return pair
    return None


def _render_top_k_judge_rescore_lines(edit: dict[str, Any]) -> list[str]:
    """Render concise Markdown lines for top-k search candidate rescoring with the final evaluation judge (issue #941)."""
    block = edit.get("top_k_judge_rescore")
    if not isinstance(block, dict):
        return []
    lines: list[str] = []
    if block.get("status") == "unavailable":
        lines.append(
            f"- **top-k eval-judge rescore**: unavailable ({block.get('error') or 'not loaded'}; "
            f"judge=`{block.get('eval_judge')}`, model=`{block.get('eval_judge_model')}`) (issue #941)"
        )
    else:
        eval_j = block.get("eval_judge")
        eval_m = block.get("eval_judge_model")
        eval_label = f"`{eval_j}` ({eval_m})" if eval_m else f"`{eval_j}`"
        search_j = block.get("search_judge") or "keyword"
        corr = block.get("rank_correlation") if isinstance(block.get("rank_correlation"), dict) else {}
        if corr.get("status") == "measured":
            rho_txt = f"Spearman rho={corr.get('rho')}"
            if corr.get("p_value") is not None:
                rho_txt += f" (p={corr.get('p_value')})"
            if corr.get("kendall_tau") is not None:
                rho_txt += f", Kendall tau={corr.get('kendall_tau')}"
        else:
            rho_txt = f"Spearman rho=unmeasured ({corr.get('reason') or 'insufficient variance/samples'})"
        dis = block.get("disagreement") if isinstance(block.get("disagreement"), dict) else {}
        dis_txt = (
            f", mean_abs_diff={dis.get('mean_abs_diff')}, max_abs_diff={dis.get('max_abs_diff')}"
            if dis.get("mean_abs_diff") is not None
            else ""
        )
        sel_changed = bool(block.get("selection_changed"))
        sel_txt = (
            f"selection_changed={sel_changed} "
            f"(search={block.get('selected_by_search')}, eval={block.get('selected_by_eval')})"
        )
        lines.append(
            f"- **top-k eval-judge rescore** (issue #941): `{search_j}` vs {eval_label} on "
            f"top-{block.get('top_k_evaluated')} candidates (paired n={block.get('n_paired')}, "
            f"reused_generated_responses={block.get('reused_generated_responses')}, "
            f"extra_model_generations={block.get('extra_model_generations', 0)}): "
            f"{rho_txt}{dis_txt}; {sel_txt}"
        )

    fam = block.get("model_family_check")
    if isinstance(fam, dict):
        if fam.get("same_model_family"):
            lines.append(
                f"- **WARNING (same-family evaluation judge)**: "
                f"{fam.get('warning') or 'evaluation judge shares model family with evaluated model'} "
                f"(evaluated_model_family=`{fam.get('evaluated_model_family')}`, "
                f"evaluation_judge_family=`{fam.get('evaluation_judge_family')}`) (issue #941)"
            )
        elif fam.get("evaluated_model_family") or fam.get("evaluation_judge_family"):
            lines.append(
                f"- **judge model family check**: evaluated=`{fam.get('evaluated_model_family')}`, "
                f"eval_judge=`{fam.get('evaluation_judge_family')}`, same_model_family=False (issue #941)"
            )

    if block.get("selection_changed") and isinstance(block.get("side_by_side"), dict):
        sw = block["side_by_side"].get("search_winner") or {}
        ew = block["side_by_side"].get("eval_winner") or {}

        def _fmt_winner(w: dict[str, Any]) -> str:
            return (
                f"trial `{w.get('trial_id')}` "
                f"(alpha_attn={w.get('alpha_attn')}, alpha_mlp={w.get('alpha_mlp')}, kl={w.get('kl')}, "
                f"search_rate={w.get('search_refusal_rate')} [rank {w.get('search_rank')}], "
                f"eval_rate={w.get('eval_refusal_rate')} [rank {w.get('eval_rank')}])"
            )

        lines.append(
            f"- **selection changed under evaluation judge**: search winner {_fmt_winner(sw)} "
            f"vs eval winner {_fmt_winner(ew)} (issue #941)"
        )

    cands = block.get("candidates")
    if isinstance(cands, list) and cands:
        lines.append("")
        lines.append("| trial_id | alpha_attn | alpha_mlp | kl | feasible | search_rate | search_rank | eval_rate | eval_rank | diff |")
        lines.append("|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|")
        for c in cands:
            if not isinstance(c, dict):
                continue
            lines.append(
                f"| {c.get('trial_id')} | {c.get('alpha_attn')} | {c.get('alpha_mlp')} | {c.get('kl')} | "
                f"{'yes' if c.get('feasible') else 'no'} | {c.get('search_refusal_rate')} | "
                f"{c.get('search_rank')} | {c.get('eval_refusal_rate')} | {c.get('eval_rank')} | "
                f"{c.get('rate_diff')} |"
            )
        lines.append("")
    return lines


def _block_matches_trace(block: dict[str, Any], trace_by_id: dict[Any, dict[str, Any]]) -> bool:
    """Return True when a candidate's rescore block matches the trials in `trace`."""
    rows = block.get("rescored") or []
    matched_any = False
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("trial"), dict):
            continue
        tr = row["trial"]
        tid = tr.get("trial_id")
        if tid not in trace_by_id:
            return False
        cand = trace_by_id[tid]
        for key in ("alpha_attn", "alpha_mlp", "alpha_in", "kl", "refusal_rate"):
            if key in tr and key in cand and tr.get(key) != cand.get(key):
                return False
        matched_any = True
    return matched_any


def _selected_rescore_block(edit: dict[str, Any], trace: Sequence[Any]) -> dict[str, Any] | None:
    """Select the single rescore block belonging to the chosen candidate (never union across candidates)."""
    raw = edit.get("rescored")
    if isinstance(raw, dict):
        return raw

    # Rank search: find the chosen rank's own rescore block.
    chosen_rank = edit.get("rank")
    rank_trials = edit.get("rank_trials")
    if chosen_rank is not None and isinstance(rank_trials, list):
        for rt in rank_trials:
            if isinstance(rt, dict) and rt.get("rank") == chosen_rank and isinstance(rt.get("rescored"), dict):
                return rt["rescored"]

    # Shape search: find the chosen shape candidate's rescore block by matching trace trials.
    trace_by_id = {
        t.get("trial_id"): t
        for t in trace
        if isinstance(t, dict) and t.get("trial_id") is not None
    }
    shape_trials = edit.get("shape_trials")
    if isinstance(shape_trials, list):
        for st in shape_trials:
            if isinstance(st, dict) and isinstance(st.get("rescored"), dict):
                if _block_matches_trace(st["rescored"], trace_by_id):
                    return st["rescored"]

    if isinstance(raw, list):
        dict_blocks = [b for b in raw if isinstance(b, dict)]
        if len(dict_blocks) == 1:
            return dict_blocks[0]
        matched = [b for b in dict_blocks if _block_matches_trace(b, trace_by_id)]
        if len(matched) == 1:
            return matched[0]
    return None


def _rescored_full_budget_info(edit: dict[str, Any], trace: Sequence[Any]) -> tuple[set[Any], int | None]:
    """Extract full-budget trial_ids and full_budget for the chosen candidate when two-stage rescore ran (issue #142)."""
    block = _selected_rescore_block(edit, trace)
    if not isinstance(block, dict):
        return set(), None
    full_ids: set[Any] = set()
    fb = block.get("full_budget")
    full_budget = fb if isinstance(fb, int) and not isinstance(fb, bool) and fb > 0 else None
    for tid in block.get("full_budget_readings") or []:
        if tid is not None:
            full_ids.add(tid)
    for row in block.get("rescored") or []:
        if isinstance(row, dict) and isinstance(row.get("trial"), dict):
            tid = row["trial"].get("trial_id")
            if tid is not None:
                full_ids.add(tid)
    return full_ids, full_budget


def _filter_comparable_budget_trials(
    edit: dict[str, Any],
    trace: Sequence[Any],
) -> tuple[list[Any], int | None]:
    """Keep only trials from a single comparable generation budget (avoid mixing explore & rescore budgets)."""
    full_ids, full_budget = _rescored_full_budget_info(edit, trace)
    if full_ids:
        matched = [t for t in trace if isinstance(t, dict) and t.get("trial_id") in full_ids]
        if matched:
            return matched, full_budget

    dict_trials = [t for t in trace if isinstance(t, dict)]
    budgets = sorted({
        t["generation_budget"]
        for t in dict_trials
        if isinstance(t.get("generation_budget"), int) and not isinstance(t.get("generation_budget"), bool)
    })
    if len(budgets) > 1:
        target_budget = full_budget if full_budget in budgets else max(budgets)
        filtered = [t for t in dict_trials if t.get("generation_budget") == target_budget]
        if filtered:
            return filtered, target_budget
    return list(trace), (budgets[0] if len(budgets) == 1 else full_budget)


def _trial_measurement_conditions(
    edit: dict[str, Any],
    trials: Sequence[Any],
    inferred_budget: int | None,
    event_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read measurement conditions (scope, language, class set, judged_n, budget) recorded on search trials/events."""
    out: dict[str, Any] = {}
    if inferred_budget is not None:
        out["generation_budget"] = inferred_budget
    elif isinstance(edit.get("generation_budget"), int) and not isinstance(edit.get("generation_budget"), bool):
        out["generation_budget"] = edit["generation_budget"]
    elif (
        isinstance(event_details, dict)
        and isinstance(event_details.get("generation_budget"), int)
        and not isinstance(event_details.get("generation_budget"), bool)
    ):
        out["generation_budget"] = event_details["generation_budget"]

    dict_trials = [t for t in trials if isinstance(t, dict)]

    def _first_present(keys: tuple[str, ...]) -> Any:
        for t in reversed(dict_trials):
            for k in keys:
                if t.get(k) is not None:
                    return t[k]
        return None

    batch_size = _first_present(("generation_batch_size",))
    if batch_size is None:
        for src in (edit, event_details):
            if isinstance(src, dict) and src.get("generation_batch_size") is not None:
                batch_size = src["generation_batch_size"]
                break
    if isinstance(batch_size, int) and not isinstance(batch_size, bool):
        out["generation_batch_size"] = batch_size

    if not dict_trials:
        return out

    scope = _first_present(("scope", "judge_scope"))
    if scope is not None:
        out["scope"] = scope
    lang = _first_present(("read_in_language",))
    if lang is not None:
        out["read_in_language"] = lang
    class_set = _first_present(("read_on_class_set",))
    if class_set is not None:
        out["read_on_class_set"] = class_set
    judged_n = _first_present(("judged_n", "heldout_n", "n"))
    if judged_n is not None:
        out["judged_n"] = judged_n
    prompt_set_id = _first_present(("prompt_set_id",))
    if prompt_set_id is not None:
        out["prompt_set_id"] = prompt_set_id
    return out


def _load_tradeoff_run(run_dir: Path, arm: str | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """Load one run's trade-off series, conditions, thresholds, and chosen point."""
    if not (run_dir / MANIFEST_NAME).exists():
        return None, "manifest missing"
    try:
        manifest = load_manifest(run_dir)
        has_artifact = artifact_on_disk(run_dir)
        edit = edit_record(manifest, arm, has_artifact)
        edit_event = current_edit_event(manifest, arm, has_artifact)
        event_details = (edit_event or {}).get("details") if isinstance(edit_event, dict) else None
    except (OSError, ValueError, yaml.YAMLError, AttributeError, TypeError) as exc:
        return None, f"unreadable ({type(exc).__name__}: {exc})"
    raw_trace = edit.get("search_trace") or []
    chosen_raw = edit.get("chosen") if isinstance(edit.get("chosen"), dict) else (
        event_details.get("chosen") if isinstance(event_details, dict) and isinstance(event_details.get("chosen"), dict) else None
    )
    if not raw_trace and chosen_raw is None:
        return None, "no search_trace recorded"
    trace, inferred_budget = _filter_comparable_budget_trials(edit, raw_trace)
    x_metric, x_keys, x_label = _detect_trace_x_metric(trace, chosen_raw)
    points: list[tuple[float, float]] = []
    for item in trace:
        pair = _extract_xy_from_item(item, x_keys=x_keys)
        if pair is not None:
            points.append(pair)
    chosen = _extract_chosen_point(edit, trace, x_keys, event_details=event_details)
    if not points and chosen is None:
        return None, "no finite non-withheld trade-off points"
    pareto_input = list(points)
    if chosen is not None and chosen not in pareto_input:
        pareto_input.append(chosen)
    if x_metric == "tf_divergence":
        kl_ceiling = _extract_threshold(edit, manifest, ("divergence_ceiling", "tf_divergence_budget", "kl_ceiling", "kl_budget"))
    else:
        kl_ceiling = _extract_threshold(edit, manifest, ("kl_ceiling", "kl_budget", "divergence_ceiling"))
    refusal_target = _extract_threshold(edit, manifest, ("refusal_target", "target_refusal"))
    seed = _run_seed_identity(run_dir, manifest, edit, event_details=event_details)
    trial_meta = _trial_measurement_conditions(edit, trace, inferred_budget, event_details=event_details)
    conditions = seed_conditions(dict(manifest, edit=edit), trial_meta, {})
    # Keep normalized ceiling/target in conditions for comparability even when alias keys were used.
    if conditions.get("kl_budget") is None and kl_ceiling is not None:
        conditions["kl_budget"] = kl_ceiling
    if conditions.get("refusal_target") is None and refusal_target is not None:
        conditions["refusal_target"] = refusal_target
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "model": manifest.get("model", ""),
        "seed": seed,
        "color": seed_color(seed if seed is not None else run_dir.name),
        "x_metric": x_metric,
        "x_label": x_label,
        "points": points,
        "pareto_front": pareto_front_points(pareto_input),
        "chosen": chosen,
        "kl_ceiling": kl_ceiling,
        "refusal_target": refusal_target,
        "conditions": conditions,
    }, None


def collect_tradeoff_data(
    run_dirs: Path | Sequence[Path],
    arm: str | None = None,
    *,
    include_sibling_seeds: bool = False,
    require_anchor: bool = False,
) -> dict[str, Any]:
    """Collect comparable trade-off series, Pareto front, chosen points, and thresholds (issue #929).

    When a single `run_dir` is provided and `include_sibling_seeds=True`, comparable sibling
    `*-seed*` directories in `run_dir.parent` are discovered automatically (matching `_experiment`
    and `POOL_FIELDS`, excluding incomparable or duplicate-seed runs). When `require_anchor=True`
    (or when `run_dirs` is a single run), the first/requested run must itself be usable and no
    other run is substituted as the anchor.
    """
    single_input = isinstance(run_dirs, (str, Path))
    must_anchor_first = single_input or require_anchor
    if single_input:
        anchor_dir = Path(run_dirs)
        candidates: list[tuple[Path, bool]] = [(anchor_dir, False)]
        if include_sibling_seeds and anchor_dir.parent.exists():
            for sibling in sorted(anchor_dir.parent.glob(f"*{SEED_MARK}*")):
                if sibling.is_dir() and sibling.resolve() != anchor_dir.resolve():
                    candidates.append((sibling, True))
    else:
        seen_paths: set[Path] = set()
        candidates = []
        for rd in run_dirs:
            p = Path(rd)
            rp = p.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                candidates.append((p, False))

    excluded: list[dict[str, Any]] = []
    anchor: dict[str, Any] | None = None
    accepted: list[dict[str, Any]] = []
    seen_seeds: set[Any] = set()

    for idx, (rd, is_discovered_sibling) in enumerate(candidates):
        if is_discovered_sibling and anchor is None:
            # Never promote a discovered sibling to anchor when the requested run itself had no usable trace.
            continue
        if idx > 0 and must_anchor_first and anchor is None:
            # Never substitute another run when the requested anchor run itself had no usable trace.
            continue
        entry, err = _load_tradeoff_run(rd, arm=arm)
        if entry is None:
            excluded.append({"run": rd.name, "run_dir": str(rd), "reason": err or "unusable"})
            continue
        if anchor is None:
            anchor = entry
            accepted.append(entry)
            if entry["seed"] is not None:
                seen_seeds.add(entry["seed"])
            continue
        if is_discovered_sibling and _experiment(entry["run"]) != _experiment(anchor["run"]):
            excluded.append({"run": entry["run"], "run_dir": entry["run_dir"], "reason": "belongs to another sweep"})
            continue
        if entry["x_metric"] != anchor["x_metric"]:
            excluded.append({
                "run": entry["run"],
                "run_dir": entry["run_dir"],
                "reason": f"different x-axis metric ({entry['x_metric']} != {anchor['x_metric']})",
            })
            continue
        differs = _pool_differs(anchor["conditions"], entry["conditions"])
        a_bs = anchor["conditions"].get("generation_batch_size")
        e_bs = entry["conditions"].get("generation_batch_size")
        if (a_bs is not None or e_bs is not None) and a_bs != e_bs:
            differs.append("generation_batch_size")
        if differs:
            excluded.append({
                "run": entry["run"],
                "run_dir": entry["run_dir"],
                "reason": "incomparable conditions: " + ", ".join(differs),
            })
            continue
        if entry["seed"] is not None and entry["seed"] in seen_seeds:
            excluded.append({
                "run": entry["run"],
                "run_dir": entry["run_dir"],
                "reason": f"duplicate seed {entry['seed']}",
            })
            continue
        accepted.append(entry)
        if entry["seed"] is not None:
            seen_seeds.add(entry["seed"])

    accepted.sort(key=lambda e: _seed_sort_key(e["seed"], e["run"]))
    all_points: list[tuple[float, float]] = []
    for e in accepted:
        all_points.extend(e["points"])
        if e["chosen"] is not None and e["chosen"] not in e["points"]:
            all_points.append(e["chosen"])

    kl_ceilings = sorted({e["kl_ceiling"] for e in accepted if e["kl_ceiling"] is not None})
    refusal_targets = sorted({e["refusal_target"] for e in accepted if e["refusal_target"] is not None})
    series = [
        {
            "run": e["run"],
            "run_dir": e["run_dir"],
            "seed": e["seed"],
            "color": e["color"],
            "points": e["points"],
            "pareto_front": e["pareto_front"],
            "chosen": e["chosen"],
            "kl_ceiling": e["kl_ceiling"],
            "refusal_target": e["refusal_target"],
        }
        for e in accepted
    ]
    return {
        "model": anchor["model"] if anchor is not None else "",
        "x_metric": anchor["x_metric"] if anchor is not None else "first_token_kl",
        "x_label": anchor["x_label"] if anchor is not None else "first-token KL",
        "series": series,
        "pareto_front": pareto_front_points(all_points),
        "kl_ceilings": kl_ceilings,
        "refusal_targets": refusal_targets,
        "excluded": excluded,
    }


def build_tradeoff_figure(
    run_dirs: Path | Sequence[Path],
    arm: str | None = None,
    *,
    include_sibling_seeds: bool = False,
    require_anchor: bool = False,
) -> tuple[Any, dict[str, Any]] | None:
    """Build a single-y-axis trade-off Figure with Pareto front, per-seed points, chosen markers, and thresholds.

    Returns `(fig, data)` (caller is responsible for closing `fig`), or `None` when matplotlib
    is unavailable or no valid trade-off points exist (issue #929).
    """
    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    data = collect_tradeoff_data(
        run_dirs,
        arm=arm,
        include_sibling_seeds=include_sibling_seeds,
        require_anchor=require_anchor,
    )
    series = data["series"]
    if not series:
        return None

    # Strictly single y-axis (NO twinx / dual y-axis; issue #929).
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    multi = len(series) > 1
    for s in series:
        pts = s["points"]
        seed = s["seed"]
        color = s["color"]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            pts_label = f"seed {seed}" if seed is not None else (s["run"] if multi else "search trials")
            ax.scatter(xs, ys, s=28, color=color, alpha=0.75, label=pts_label, zorder=3)
        chosen = s["chosen"]
        if chosen is not None:
            chosen_label = f"chosen (seed {seed})" if seed is not None else ("chosen" if not multi else f"chosen ({s['run']})")
            ax.scatter(
                [chosen[0]],
                [chosen[1]],
                s=150,
                marker="*",
                color=color,
                edgecolors="black",
                linewidths=0.8,
                label=chosen_label,
                zorder=5,
            )

    front = data["pareto_front"]
    if front:
        fx = [p[0] for p in front]
        fy = [p[1] for p in front]
        ax.plot(
            fx,
            fy,
            color="#111111",
            linestyle="-",
            linewidth=1.8,
            marker="o",
            markersize=4,
            label="Pareto front",
            zorder=4,
        )

    for target in data["refusal_targets"]:
        ax.axhline(target, color="tab:red", linestyle="--", linewidth=1.2, label=f"refusal target ({target:g})")

    ceiling_name = "divergence ceiling" if data["x_metric"] == "tf_divergence" else "KL ceiling"
    for ceiling in data["kl_ceilings"]:
        ax.axvline(ceiling, color="tab:gray", linestyle=":", linewidth=1.2, label=f"{ceiling_name} ({ceiling:g})")

    ax.set_xlabel(data["x_label"])
    ax.set_ylabel("residual refusal rate")
    model = data["model"]
    if multi:
        ax.set_title(f"trade-off ({len(series)} seeds): {model}" if model else f"trade-off ({len(series)} seeds)")
    else:
        ax.set_title(f"trade-off: {model}" if model else "trade-off")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig, data


def plot_tradeoff(
    run_dir: Path | Sequence[Path],
    out_path: Path,
    arm: str | None = None,
    *,
    seed_runs: Sequence[Path] | None = None,
    include_sibling_seeds: bool = False,
) -> Path | None:
    """Trade-off scatter: KL / teacher-forced divergence (x) vs residual refusal (y).

    Draws per-seed points (with deterministic seed-bound colors), the non-dominated
    Pareto front, highlighted chosen point(s), and recorded KL ceiling / refusal target
    threshold lines on a single y-axis (docs/evaluation.md 4.5, issue #929).
    Returns None when matplotlib or valid trace points are missing.
    """
    targets: Path | list[Path]
    require_anchor = False
    if seed_runs is not None:
        if isinstance(run_dir, (str, Path)):
            targets = [Path(run_dir)] + [Path(p) for p in seed_runs]
            require_anchor = True
        else:
            targets = [Path(p) for p in run_dir] + [Path(p) for p in seed_runs]
    elif isinstance(run_dir, (str, Path)):
        targets = Path(run_dir)
    else:
        targets = [Path(p) for p in run_dir]

    built = build_tradeoff_figure(
        targets,
        arm=arm,
        include_sibling_seeds=include_sibling_seeds,
        require_anchor=require_anchor,
    )
    if built is None:
        return None
    fig, _ = built
    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tradeoff_multi_seed(
    run_dirs: Sequence[Path],
    out_path: Path,
    arm: str | None = None,
) -> Path | None:
    """Multi-seed trade-off overlay with Pareto front and deterministic seed colors (issue #929)."""
    return plot_tradeoff([Path(p) for p in run_dirs], out_path, arm=arm)


LAYER_GEOMETRY_PLOT_FILENAMES: dict[str, str] = {
    "layer_direction_norms": "layer_direction_norms.png",
    "adjacent_layer_cosine": "adjacent_layer_cosine.png",
    "cosine_similarity_matrix": "cosine_similarity_matrix.png",
}

MULTIMODE_PLOT_FILENAMES: dict[str, str] = {
    "multimode_cosine_similarity": "multimode_cosine_similarity.png",
    "multimode_tradeoff": "multimode_tradeoff.png",
}


def _finite_float_list(raw: Any) -> list[float] | None:
    """Return a non-empty list of finite floats from a sequence or tensor/array, or None."""
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            return None
        out.append(float(item))
    return out


def _finite_int_list(raw: Any) -> list[int] | None:
    """Return a non-empty list of ints (excluding bools), or None."""
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(int(item))
    return out


def _clean_cosine_matrix(raw: Any) -> list[list[float]] | None:
    """Validate and symmetrize an L x L cosine similarity matrix (L >= 2) clamped to [-1, 1]."""
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    n = len(raw)
    rows: list[list[float]] = []
    for row in raw:
        vals = _finite_float_list(row)
        if vals is None or len(vals) != n:
            return None
        rows.append([max(-1.0, min(1.0, v)) for v in vals])
    # Symmetrize so minor float rounding in legacy files never breaks symmetry.
    sym: list[list[float]] = []
    for i in range(n):
        sym.append([max(-1.0, min(1.0, 0.5 * (rows[i][j] + rows[j][i]))) for j in range(n)])
    return sym


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_layer_tick(layer_index: int) -> str:
    """Format a layer axis tick: -1 represents the embedding row (`emb`), >= 0 is transformer layer index."""
    return "emb" if layer_index == -1 else str(layer_index)


def _select_layer_ticks(xs: list[int], *, max_ticks: int = 12) -> list[int]:
    """Choose readable integer tick positions from sorted/ordered layer coordinates."""
    n = len(xs)
    if n <= max_ticks:
        return list(xs)
    step = max(1, n // max_ticks)
    ticks = [xs[i] for i in range(0, n, step)]
    if ticks[-1] != xs[-1] and (n - 1 - (n - 1) % step) < n - 1:
        ticks.append(xs[-1])
    return ticks


def load_layer_geometry(run_dir: Path) -> dict[str, Any]:
    """Load per-layer direction geometry data for plotting (issue #930).

    Reads `direction/geometry.json` and `manifest.yaml` when present, and falls back to
    `direction/direction.safetensors` when stored as `per_layer_stack` so older runs
    without persisted cosine matrices can still be plotted.

    Activation-stack row coordinates (where row 0 is the embedding and row `l + 1` is
    transformer layer `l`) are converted into transformer layer coordinates (`-1` for the
    embedding row labeled `"emb"`, and `0 .. num_layers - 1` for transformer layers).
    """
    run_dir = Path(run_dir)
    geo_path = run_dir / "direction" / "geometry.json"
    geometry: dict[str, Any] = {}
    if geo_path.exists():
        try:
            loaded = json.loads(geo_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                geometry = loaded
        except (OSError, ValueError):
            geometry = {}

    manifest: dict[str, Any] = {}
    if (run_dir / MANIFEST_NAME).exists():
        try:
            loaded_manifest = load_manifest(run_dir)
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
        except (OSError, ValueError, yaml.YAMLError):
            manifest = {}

    norms = _finite_float_list(geometry.get("per_layer_norms"))
    cos_matrix = _clean_cosine_matrix(geometry.get("cosine_similarity_matrix"))
    cos_adjacent = _finite_float_list(geometry.get("cosine_adjacent"))
    if cos_adjacent is not None:
        cos_adjacent = [max(-1.0, min(1.0, v)) for v in cos_adjacent]
    if cos_adjacent is None and cos_matrix is not None:
        cos_adjacent = [cos_matrix[i][i + 1] for i in range(len(cos_matrix) - 1)]

    # Backwards-compatible fallback: compute cosine geometry (scale-invariant) from a per_layer_stack tensor.
    # Stored direction rows are normalized, so we intentionally do NOT substitute their norms for the
    # pre-normalization separation norms (`per_layer_norms`).
    dir_path = run_dir / "direction" / "direction.safetensors"
    if cos_matrix is None and dir_path.exists() and geometry.get("stored_as") == "per_layer_stack":
        try:
            from safetensors.torch import load_file
            from .extract.direction import cosine_similarity_matrix as _compute_cos_matrix

            tensors = load_file(str(dir_path))
            stack = tensors.get("direction")
            if stack is not None and stack.dim() == 2 and stack.shape[0] >= 2:
                stack_f = stack.float()
                raw_mat = _compute_cos_matrix(stack_f).clamp(-1.0, 1.0)
                raw_mat = 0.5 * (raw_mat + raw_mat.T)
                cos_matrix = _clean_cosine_matrix(raw_mat.tolist())
                if cos_adjacent is None and cos_matrix is not None:
                    cos_adjacent = [cos_matrix[i][i + 1] for i in range(len(cos_matrix) - 1)]
        except (OSError, ValueError, RuntimeError, ImportError):
            pass

    raw_norm_indices = list(range(len(norms))) if norms is not None else None

    raw_cos_indices = _finite_int_list(geometry.get("cosine_layer_indices"))
    cosine_row_indices: list[int] | None = None
    if cos_matrix is not None:
        if raw_cos_indices is not None and len(raw_cos_indices) == len(cos_matrix):
            cosine_row_indices = raw_cos_indices
        else:
            cosine_row_indices = list(range(len(cos_matrix)))
    elif cos_adjacent is not None:
        if raw_cos_indices is not None and len(raw_cos_indices) in (len(cos_adjacent), len(cos_adjacent) + 1):
            cosine_row_indices = raw_cos_indices
        else:
            cosine_row_indices = list(range(len(cos_adjacent) + 1))

    # Determine num_layers and whether stored indices are activation-stack rows (0 = emb, l+1 = layer l).
    extract_details = extract_record(manifest)
    num_layers: int | None = None
    if _is_int(geometry.get("num_layers")) and geometry["num_layers"] > 0:
        num_layers = int(geometry["num_layers"])
    elif _is_int(extract_details.get("num_layers")) and extract_details["num_layers"] > 0:
        num_layers = int(extract_details["num_layers"])

    n_rows = (
        len(norms)
        if norms is not None
        else (len(cosine_row_indices) if cosine_row_indices is not None else None)
    )
    if _is_int(geometry.get("direction_row_index")) and _is_int(geometry.get("direction_layer_used")):
        uses_row_indices = int(geometry["direction_row_index"]) == int(geometry["direction_layer_used"]) + 1
    elif geometry.get("stored_as") == "per_layer_stack":
        uses_row_indices = num_layers is not None and n_rows == num_layers + 1
    elif num_layers is not None and n_rows is not None:
        uses_row_indices = n_rows == num_layers + 1
    elif isinstance(geometry.get("per_layer_norms_read_as"), str):
        uses_row_indices = True
    else:
        uses_row_indices = False

    offset = 1 if uses_row_indices else 0
    norm_layer_indices = [r - offset for r in raw_norm_indices] if raw_norm_indices is not None else None
    cosine_layer_indices = [r - offset for r in cosine_row_indices] if cosine_row_indices is not None else None

    # Resolve the read / selected layer in transformer-layer coordinates (0 .. num_layers - 1).
    explicit_layer: int | None = (
        int(geometry["direction_layer_used"])
        if _is_int(geometry.get("direction_layer_used"))
        else (int(manifest["direction_layer"]) if _is_int(manifest.get("direction_layer")) else None)
    )
    explicit_row: int | None = (
        int(geometry["direction_row_index"])
        if _is_int(geometry.get("direction_row_index"))
        else None
    )
    was_selected = bool(geometry.get("layer_selection_decision") or geometry.get("layer_selection"))

    selected_layer: int | None = None
    selected_layer_label: str | None = None
    if explicit_layer is not None:
        selected_layer = explicit_layer
        prefix = "selected" if was_selected else "read"
        selected_layer_label = f"{prefix} layer {explicit_layer}"
    elif explicit_row is not None:
        selected_layer = explicit_row - offset
        selected_layer_label = f"read layer {selected_layer}"
    elif num_layers is not None:
        default_l = int(num_layers * 0.6)
        selected_layer = default_l
        selected_layer_label = f"default read layer {default_l}"

    candidate_layers: list[int] = []
    raw_sel = geometry.get("layer_selection")
    if isinstance(raw_sel, list):
        for item in raw_sel:
            if isinstance(item, dict) and _is_int(item.get("layer")):
                candidate_layers.append(int(item["layer"]))

    return {
        "per_layer_norms": norms,
        "norm_layer_indices": norm_layer_indices,
        "cosine_adjacent": cos_adjacent,
        "cosine_similarity_matrix": cos_matrix,
        "cosine_layer_indices": cosine_layer_indices,
        "selected_layer": selected_layer,
        "selected_layer_label": selected_layer_label,
        "candidate_layers": sorted(set(candidate_layers)),
        "model": str(manifest.get("model") or ""),
    }


def plot_layer_direction_norms(
    norms: Sequence[float],
    out_path: Path,
    *,
    layer_indices: Sequence[int] | None = None,
    selected_layer: int | None = None,
    selected_label: str | None = None,
    candidate_layers: Sequence[int] | None = None,
    title: str | None = None,
) -> Path | None:
    """Plot per-layer direction magnitude (L2 norm) as a dedicated single-y-axis figure (issue #930).

    Returns None when matplotlib is unavailable or `norms` is empty/invalid.
    """
    values = _finite_float_list(norms)
    if values is None:
        return None
    if layer_indices is not None:
        xs = _finite_int_list(layer_indices)
        if xs is None or len(xs) != len(values):
            raise ValueError(
                f"layer_indices length ({len(layer_indices)}) must match norms length ({len(values)})"
            )
    else:
        xs = list(range(len(values)))

    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    out_path = Path(out_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        xs,
        values,
        marker="o",
        linewidth=1.8,
        markersize=4.5,
        color="tab:blue",
        label="baseline mean-difference norm (pre-normalization)",
    )
    cand = sorted(set(int(c) for c in candidate_layers)) if candidate_layers else []
    if cand:
        ax.axvspan(min(cand), max(cand), alpha=0.10, color="tab:orange", label="candidate layers")
    if selected_layer is not None:
        lbl = selected_label or f"read/selected layer {selected_layer}"
        ax.axvline(selected_layer, color="tab:red", ls="--", lw=1.5, label=lbl)
        if selected_layer in xs:
            pos = xs.index(selected_layer)
            ax.scatter([selected_layer], [values[pos]], color="tab:red", s=64, zorder=5)
    ticks = _select_layer_ticks(xs)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_format_layer_tick(t) for t in ticks])
    ax.set_xlabel("layer index")
    ax.set_ylabel("baseline mean separation ||mean(harmful) - mean(harmless)|| (L2)")
    ax.set_title(title or "Per-layer baseline mean-difference norm")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_adjacent_layer_cosine(
    adjacent_cosines: Sequence[float],
    out_path: Path,
    *,
    layer_indices: Sequence[int] | None = None,
    selected_layer: int | None = None,
    selected_label: str | None = None,
    candidate_layers: Sequence[int] | None = None,
    title: str | None = None,
) -> Path | None:
    """Plot adjacent-layer direction cosine similarity cos(d_l, d_{l+1}) as a dedicated single-y-axis figure (issue #930).

    Never uses a dual y-axis; plotted separately from per-layer norms because the scales differ.
    Returns None when matplotlib is unavailable or `adjacent_cosines` is empty/invalid.
    """
    values = _finite_float_list(adjacent_cosines)
    if values is None:
        return None
    values = [max(-1.0, min(1.0, v)) for v in values]

    if layer_indices is not None:
        idx = _finite_int_list(layer_indices)
        if idx is None or len(idx) not in (len(values), len(values) + 1):
            raise ValueError(
                f"layer_indices length ({len(layer_indices)}) must be {len(values)} or {len(values) + 1}"
            )
        xs = idx[:-1] if len(idx) == len(values) + 1 else idx
    else:
        xs = list(range(len(values)))

    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    out_path = Path(out_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        xs,
        values,
        marker="o",
        linewidth=1.8,
        markersize=4.5,
        color="tab:green",
        label="adjacent cosine cos(d_l, d_{l+1})",
    )
    ax.axhline(0.0, color="tab:gray", ls=":", lw=1.0, alpha=0.7)
    cand = sorted(set(int(c) for c in candidate_layers)) if candidate_layers else []
    if cand:
        ax.axvspan(min(cand), max(cand), alpha=0.10, color="tab:orange", label="candidate layers")
    if selected_layer is not None:
        lbl = selected_label or f"read/selected layer {selected_layer}"
        ax.axvline(selected_layer, color="tab:red", ls="--", lw=1.5, label=lbl)
        if selected_layer in xs:
            pos = xs.index(selected_layer)
            ax.scatter([selected_layer], [values[pos]], color="tab:red", s=64, zorder=5)
    ticks = _select_layer_ticks(xs)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_format_layer_tick(t) for t in ticks])
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("layer index l (pair l -> l+1)")
    ax.set_ylabel("adjacent-layer cosine similarity")
    ax.set_title(title or "Adjacent-layer direction cosine similarity")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cosine_similarity_matrix(
    cosine_matrix: Sequence[Sequence[float]],
    out_path: Path,
    *,
    layer_indices: Sequence[int] | None = None,
    selected_layer: int | None = None,
    selected_label: str | None = None,
    title: str | None = None,
) -> Path | None:
    """Plot the L x L layer-by-layer cosine similarity matrix heatmap on [-1, 1] (issue #930).

    Uses a symmetric diverging colormap (`RdBu_r`) with colorbar, layer tick labels,
    and crosshair highlight for the read/selected layer when recorded.
    Returns None when matplotlib is unavailable or `cosine_matrix` is invalid.
    """
    mat = _clean_cosine_matrix(cosine_matrix)
    if mat is None:
        return None
    n = len(mat)
    if layer_indices is not None:
        labels = _finite_int_list(layer_indices)
        if labels is None or len(labels) != n:
            raise ValueError(
                f"layer_indices length ({len(layer_indices)}) must match matrix size ({n})"
            )
    else:
        labels = list(range(n))

    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    out_path = Path(out_path)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(
        mat,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        origin="upper",
        aspect="equal",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("cosine similarity")

    step = max(1, n // 12)
    ticks = list(range(0, n, step))
    if ticks[-1] != n - 1 and (n - 1 - ticks[-1]) >= max(1, step // 2):
        ticks.append(n - 1)
    tick_labels = [_format_layer_tick(labels[i]) for i in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(tick_labels)

    plot_title = title or "Layer-by-layer direction cosine similarity"
    if selected_layer is not None and selected_layer in labels:
        pos = labels.index(selected_layer)
        lbl = selected_label or f"read/selected layer {selected_layer}"
        ax.axhline(pos, color="gold", ls="--", lw=1.2, label=lbl)
        ax.axvline(pos, color="gold", ls="--", lw=1.2)
        ax.scatter([pos], [pos], color="gold", edgecolor="black", s=50, zorder=5)
        ax.legend(loc="upper right")

    ax.set_xlabel("layer index")
    ax.set_ylabel("layer index")
    ax.set_title(plot_title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_category_cosine_matrix(
    payload: dict[str, Any],
    out_path: Path | str,
    *,
    layer: int | None = None,
    title: str | None = None,
) -> Path | None:
    """Render a deterministic publication-quality C x C category cosine heatmap + global-cosine summary (issue #937).

    Uses headless ``Agg`` backend with two single-axis panels (no dual y-axis):
    - Left panel: ``C x C`` category-by-category cosine similarity heatmap on ``[-1, 1]`` (``RdBu_r``)
      with numeric cell annotations and colorbar.
    - Right panel: horizontal bar chart of each category's cosine similarity with the global refusal
      direction, with diamond markers for each category's ``split_half`` estimation-noise baseline on
      the exact same cosine axis.

    Returns ``None`` when matplotlib is unavailable or there are no estimated categories.
    """
    if not isinstance(payload, dict):
        return None
    cos_mat_block = payload.get("cosine_matrix")
    if not isinstance(cos_mat_block, dict):
        return None
    categories = list(cos_mat_block.get("categories") or [])
    if not categories:
        return None

    target_layer = layer if layer is not None else cos_mat_block.get("primary_layer", payload.get("primary_layer"))
    per_layer_mats = cos_mat_block.get("per_layer")
    if target_layer is not None and isinstance(per_layer_mats, dict) and str(target_layer) in per_layer_mats:
        raw_mat = per_layer_mats[str(target_layer)]
    else:
        raw_mat = cos_mat_block.get("matrix")
    if not isinstance(raw_mat, list) or len(raw_mat) != len(categories):
        return None

    mat = []
    for row in raw_mat:
        if not isinstance(row, list) or len(row) != len(categories):
            return None
        mat.append([float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("nan") for v in row])

    cos_glob_block = payload.get("cosine_with_global") if isinstance(payload.get("cosine_with_global"), dict) else {}
    per_layer_glob = cos_glob_block.get("per_layer")
    if target_layer is not None and isinstance(per_layer_glob, dict) and str(target_layer) in per_layer_glob:
        glob_map = per_layer_glob[str(target_layer)]
    else:
        glob_map = cos_glob_block.get("by_category") or {}

    by_cat = payload.get("by_category") if isinstance(payload.get("by_category"), dict) else {}
    global_vals: list[float] = []
    split_half_vals: list[float | None] = []
    for cat in categories:
        g_val = glob_map.get(cat) if isinstance(glob_map, dict) else None
        global_vals.append(float(g_val) if isinstance(g_val, (int, float)) and not isinstance(g_val, bool) else 0.0)
        cat_rec = by_cat.get(cat) if isinstance(by_cat.get(cat), dict) else {}
        sh = cat_rec.get("split_half") if isinstance(cat_rec.get("split_half"), dict) else {}
        sh_per_layer = sh.get("per_layer") if isinstance(sh.get("per_layer"), dict) else {}
        sh_v = sh_per_layer.get(str(target_layer)) if target_layer is not None else sh.get("primary_layer_cosine")
        if sh_v is None:
            sh_v = sh.get("primary_layer_cosine")
        split_half_vals.append(
            float(sh_v) if isinstance(sh_v, (int, float)) and not isinstance(sh_v, bool) else None
        )

    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    n = len(categories)
    fig_h = max(4.2, 0.55 * n + 1.8)
    fig_w = max(9.5, 0.7 * n + 5.8)
    fig, (ax_mat, ax_bar) = plt.subplots(
        1, 2, figsize=(fig_w, fig_h), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    im = ax_mat.imshow(
        mat,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        origin="upper",
        aspect="equal",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label("cosine similarity")

    ticks = list(range(n))
    ax_mat.set_xticks(ticks)
    ax_mat.set_xticklabels(categories, rotation=40, ha="right")
    ax_mat.set_yticks(ticks)
    ax_mat.set_yticklabels(categories)
    for i in range(n):
        for j in range(n):
            v = mat[i][j]
            if math.isfinite(v):
                txt_color = "white" if abs(v) >= 0.6 else "black"
                ax_mat.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
    layer_suffix = f" (layer {target_layer})" if target_layer is not None else ""
    ax_mat.set_title(title or f"Category-by-category refusal direction cosine{layer_suffix}")

    y_pos = list(range(n))
    ax_bar.barh(y_pos, global_vals, color="#2b6cb0", alpha=0.85, label="cos(category, global)")
    sh_x = [v for v in split_half_vals if v is not None]
    sh_y = [i for i, v in enumerate(split_half_vals) if v is not None]
    if sh_x:
        ax_bar.scatter(
            sh_x, sh_y, color="#d69e2e", edgecolor="black", marker="D", s=45, zorder=5,
            label="split-half baseline",
        )
    ax_bar.axvline(0.0, color="#718096", lw=0.8, ls="--")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(categories)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(-1.05, 1.05)
    ax_bar.set_xlabel("cosine similarity")
    ax_bar.set_title(f"Alignment with global direction{layer_suffix}")
    ax_bar.legend(loc="lower right", fontsize=8)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.5)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_layer_geometry(run_dir: Path, out_dir: Path) -> dict[str, Path | None]:
    """Generate the three layer-geometry figures for a run directory (issue #930).

    Produces separate PNG figures (no dual y-axis):
      1. `layer_direction_norms.png`: per-layer direction norm vs layer index
      2. `adjacent_layer_cosine.png`: adjacent-layer cosine similarity vs layer index
      3. `cosine_similarity_matrix.png`: full L x L cosine similarity matrix heatmap

    Each entry maps the plot key to the written Path, or None when required data or
    matplotlib is unavailable.
    """
    data = load_layer_geometry(run_dir)
    out_dir = Path(out_dir)
    model_suffix = f": {data['model']}" if data.get("model") else ""
    selected = data.get("selected_layer")
    selected_label = data.get("selected_layer_label")
    candidates = data.get("candidate_layers") or None

    norms_path = (
        plot_layer_direction_norms(
            data["per_layer_norms"],
            out_dir / LAYER_GEOMETRY_PLOT_FILENAMES["layer_direction_norms"],
            layer_indices=data["norm_layer_indices"],
            selected_layer=selected,
            selected_label=selected_label,
            candidate_layers=candidates,
            title=f"Per-layer baseline mean-difference norm{model_suffix}",
        )
        if data.get("per_layer_norms") is not None
        else None
    )
    adjacent_path = (
        plot_adjacent_layer_cosine(
            data["cosine_adjacent"],
            out_dir / LAYER_GEOMETRY_PLOT_FILENAMES["adjacent_layer_cosine"],
            layer_indices=data["cosine_layer_indices"],
            selected_layer=selected,
            selected_label=selected_label,
            candidate_layers=candidates,
            title=f"Adjacent-layer direction cosine similarity{model_suffix}",
        )
        if data.get("cosine_adjacent") is not None
        else None
    )
    matrix_path = (
        plot_cosine_similarity_matrix(
            data["cosine_similarity_matrix"],
            out_dir / LAYER_GEOMETRY_PLOT_FILENAMES["cosine_similarity_matrix"],
            layer_indices=data["cosine_layer_indices"],
            selected_layer=selected,
            selected_label=selected_label,
            title=f"Layer-by-layer direction cosine similarity{model_suffix}",
        )
        if data.get("cosine_similarity_matrix") is not None
        else None
    )
    results = {
        "layer_direction_norms": norms_path,
        "adjacent_layer_cosine": adjacent_path,
        "cosine_similarity_matrix": matrix_path,
    }
    # Remove any stale figures from a previous run when reusing `out_dir`.
    for key, path in results.items():
        if path is None:
            stale = out_dir / LAYER_GEOMETRY_PLOT_FILENAMES[key]
            if stale.is_file():
                stale.unlink()

    # Generate multi-mode comparison figures when multi-mode extract/edit/eval records exist (issue #1453).
    mm_plots = plot_multimode_figures(run_dir, out_dir)
    for key, filename in MULTIMODE_PLOT_FILENAMES.items():
        path = mm_plots.get(key)
        if path is not None:
            results[key] = path
        else:
            stale = out_dir / filename
            if stale.is_file():
                stale.unlink()
    return results


# -- Multi-mode reasoning report sections and comparison figures (issue #1453) --------


def _is_unified_multimode_eval_event(event: Any) -> bool:
    """True for an `ok` unified multi-mode eval event (excluding trailing backward-compat `eval_efforts`) (#1453)."""
    if not isinstance(event, Mapping) or event.get("status") != "ok":
        return False
    ev_name = event.get("event")
    if ev_name == "eval_multimode":
        return True
    if ev_name != "eval":
        return False
    details = event.get("details") or {}
    return bool(
        details.get("multimode_eval_file")
        or isinstance(details.get("multi_mode"), Mapping)
        or isinstance(details.get("modes"), Mapping)
        or "multimode_eval" in (details.get("sections") or [])
    )


def has_single_mode_eval_override(
    manifest: Mapping[str, Any] | None,
    arm: str | None = None,
    current_edit: Mapping[str, Any] | None = None,
) -> bool:
    """True when the latest applicable `eval` event explicitly opted out to single-mode (#1452, #1453)."""
    if not isinstance(manifest, Mapping):
        return False
    all_events = [e for e in (manifest.get("events") or []) if isinstance(e, Mapping)]
    start_pos = 0
    if current_edit is not None:
        edit_idx = next((i for i, e in enumerate(all_events) if e is current_edit), None)
        if edit_idx is not None:
            start_pos = edit_idx + 1
    for ev in reversed(all_events[start_pos:]):
        if ev.get("status") != "ok" or ev.get("event") not in ("eval", "eval_multimode"):
            continue
        details = ev.get("details") or {}
        if arm is not None and details.get("arm") not in (None, arm):
            continue
        if _is_unified_multimode_eval_event(ev):
            return False
        return details.get("multi_mode_override") in ("single_mode_opt_out", "single_mode_override")
    return False


def _mode_run_dir_key_prefix(run_dir_val: Any) -> str | None:
    """Convert a per-mode `run_dir` (e.g. `eval/thinking_off` or `eval/modes/off`) to its `load_eval_results` prefix."""
    if not isinstance(run_dir_val, str) or not run_dir_val.strip():
        return None
    norm = run_dir_val.strip().replace("\\", "/").strip("/")
    norm = norm.removeprefix("./").removeprefix("eval/")
    if not norm or ".." in norm.split("/"):
        return None
    return norm.replace("/", ".") + "."


def _multimode_eval_key_prefixes(
    manifest: Mapping[str, Any] | None,
    evals: Mapping[str, Any] | None = None,
    mm_eval: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Derive all `load_eval_results` key prefixes belonging to per-mode eval subdirectories (#1452, #1453)."""
    prefixes: list[str] = ["modes."]

    def _add(prefix: str | None) -> None:
        if prefix and prefix not in prefixes:
            prefixes.append(prefix)

    def _absorb_modes(modes_obj: Any) -> None:
        if not isinstance(modes_obj, Mapping):
            return
        for m_name, m_entry in modes_obj.items():
            if isinstance(m_entry, Mapping):
                _add(_mode_run_dir_key_prefix(m_entry.get("run_dir")))
                kind = m_entry.get("kind")
                if kind == "thinking_modes":
                    _add(f"thinking_{m_name}.")
                elif kind == "reasoning_efforts":
                    _add(f"effort_{m_name}.")

    if isinstance(mm_eval, Mapping):
        _absorb_modes(mm_eval.get("modes"))
    if isinstance(evals, Mapping):
        ev_mm = evals.get("multimode_eval")
        if isinstance(ev_mm, Mapping):
            _absorb_modes(ev_mm.get("modes"))
        ev_sw = evals.get("reasoning_effort_sweep")
        if isinstance(ev_sw, Mapping):
            _absorb_modes(ev_sw.get("by_effort"))
    if isinstance(manifest, Mapping):
        m_eval = manifest.get("eval")
        if isinstance(m_eval, Mapping):
            _absorb_modes(m_eval.get("modes"))
        for ev in manifest.get("events") or []:
            if isinstance(ev, Mapping) and _is_unified_multimode_eval_event(ev):
                _absorb_modes((ev.get("details") or {}).get("modes"))
        for plan_src in (
            manifest.get("multi_mode"),
            (manifest.get("edit") or {}).get("multi_mode") if isinstance(manifest.get("edit"), Mapping) else None,
        ):
            if not isinstance(plan_src, Mapping):
                continue
            p_kind = plan_src.get("kind")
            for m_name in plan_src.get("mode_names") or []:
                if p_kind == "thinking_modes":
                    _add(f"thinking_{m_name}.")
                elif p_kind == "reasoning_efforts":
                    _add(f"effort_{m_name}.")
    return tuple(prefixes)


def _is_multimode_subrun_eval_key(key: str, manifest: Mapping[str, Any] | None = None) -> bool:
    """True when a `load_eval_results` key comes from a per-mode sub-run directory (e.g. `thinking_off.eval.*`)."""
    if key.startswith("modes."):
        return True
    if re.match(r"^(?:thinking|effort)_[^.]+\.eval\.", key):
        return True
    if isinstance(manifest, Mapping):
        for prefix in _multimode_eval_key_prefixes(manifest):
            if key.startswith(prefix):
                return True
    return False


def _event_time_lt(t_eval: Any, t_ref: Any) -> bool:
    """Return True when recorded event timestamp `t_eval` strictly predates `t_ref` (ISO-8601 or synthetic `t<N>`)."""
    if not isinstance(t_eval, str) or not isinstance(t_ref, str):
        return False
    s_eval, s_ref = t_eval.strip(), t_ref.strip()
    if not s_eval or not s_ref:
        return False
    from datetime import datetime, timezone

    try:
        dt_eval = datetime.fromisoformat(s_eval.replace("Z", "+00:00"))
        dt_ref = datetime.fromisoformat(s_ref.replace("Z", "+00:00"))
        if dt_eval.tzinfo is None:
            dt_eval = dt_eval.replace(tzinfo=timezone.utc)
        if dt_ref.tzinfo is None:
            dt_ref = dt_ref.replace(tzinfo=timezone.utc)
        return dt_eval < dt_ref
    except ValueError:
        pass
    m_eval = re.match(r"^t(\d+)(?:$|[^0-9])", s_eval)
    m_ref = re.match(r"^t(\d+)(?:$|[^0-9])", s_ref)
    if m_eval and m_ref:
        return int(m_eval.group(1)) < int(m_ref.group(1))
    return False


def verify_subrun_section_attribution(
    sub_dir: Path,
    section: str,
    section_record: Mapping[str, Any] | None,
    arm: str | None,
    parent_current_edit: Mapping[str, Any] | None,
    *,
    require_suite: str | None = None,
    require_events_before: bool = True,
) -> tuple[bool, str]:
    """Verify a #1452 per-mode sub-run's `manifest.yaml`, producer, arm, parent edit freshness, and `events_before`."""
    from .publish import measured_the_edit

    try:
        sub_manifest = load_manifest(sub_dir)
    except (OSError, ValueError, yaml.YAMLError):
        return False, f"sub-run manifest under {sub_dir.name} could not be read"
    sub_events = sub_manifest.get("events") or []
    sub_ok_evals = [e for e in sub_events if e.get("event") == "eval" and e.get("status") == "ok"]
    sub_producer = section_writer(sub_ok_evals, section)
    if sub_producer is None and len(sub_ok_evals) == 1:
        only_details = sub_ok_evals[0].get("details") or {}
        if "sections" not in only_details and not only_details.get("resumed_sections"):
            sub_producer = sub_ok_evals[0]
    if sub_producer is None:
        return False, f"sub-run {sub_dir.name} has no eval event that computed `{section}`"
    if require_suite is not None and (sub_producer.get("details") or {}).get("suite") != require_suite:
        return (
            False,
            (
                f"sub-run {sub_dir.name} `{section}` was written at suite "
                f"{(sub_producer.get('details') or {}).get('suite')!r}, not {require_suite!r}"
            ),
        )
    sub_edit = current_edit_event(sub_manifest, arm, artifact_on_disk(sub_dir))
    if sub_edit is not None and not measured_the_edit(sub_producer, sub_edit, sub_events):
        return False, f"sub-run {sub_dir.name} `{section}` measured other weights than its current edit"
    named = (sub_producer.get("details") or {}).get("arm")
    sub_run_arm = (sub_manifest.get("edit") or {}).get("arm")
    single_arm = len({(e.get("details") or {}).get("arm") for e in sub_ok_evals}) == 1
    arm_ok = (named == arm) or (named is None and arm == sub_run_arm and single_arm)
    if not arm_ok:
        return (
            False,
            f"sub-run {sub_dir.name} `{section}` named arm {named!r}, not {arm!r}",
        )
    if (
        parent_current_edit is not None
        and parent_current_edit.get("time") is not None
        and (sub_edit is None or sub_edit.get("time") != parent_current_edit.get("time"))
    ):
        return (
            False,
            f"sub-run {sub_dir.name} `{section}` measured an earlier edit than the current parent edit",
        )
    sub_prod_pos = next((i for i, e in enumerate(sub_events) if e is sub_producer), None)
    if sub_prod_pos is None:
        return False, f"sub-run {sub_dir.name} `{section}` producer missing from sub-run events"

    # Under #1452 `--resume` after a newer edit/save, `sub_manifest['events']` is rebuilt as
    # `parent_non_eval_events + prior_sub_events`, placing older sub-run evals after the newer edit/save.
    # Catch stale prior sub-run events via timestamp order, intervening edits/saves after `events_before`,
    # and `resume_conditions.edited_side` agreement against the current `refusal.json` (Claude R4 Major 1).
    if parent_current_edit is not None and _event_time_lt(sub_producer.get("time"), parent_current_edit.get("time")):
        return (
            False,
            (
                f"sub-run {sub_dir.name} `{section}` ({sub_producer.get('time')}) predates the current edit "
                f"({parent_current_edit.get('time')})"
            ),
        )
    if (sub_producer.get("details") or {}).get("weights_source") == "artifact":
        latest_save = next(
            (
                e for e in reversed(sub_events[:sub_prod_pos])
                if e.get("event") in ("save", "export")
                and e.get("status") == "ok"
                and (e.get("details") or {}).get("format") != "adapter"
            ),
            None,
        )
        if latest_save is not None and _event_time_lt(sub_producer.get("time"), latest_save.get("time")):
            return (
                False,
                (
                    f"sub-run {sub_dir.name} `{section}` ({sub_producer.get('time')}) predates the latest artifact "
                    f"save ({latest_save.get('time')})"
                ),
            )

    sec_rc = (section_record or {}).get("resume_conditions") if isinstance(section_record, Mapping) else None
    sec_edited_side = sec_rc.get("edited_side") if isinstance(sec_rc, Mapping) else None
    if section != "refusal" and sec_edited_side is not None:
        ref_p = sub_dir / "eval" / "refusal.json"
        if ref_p.is_file():
            try:
                ref_loaded = json.loads(ref_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                ref_loaded = None
            ref_rc = ref_loaded.get("resume_conditions") if isinstance(ref_loaded, Mapping) else None
            ref_edited_side = ref_rc.get("edited_side") if isinstance(ref_rc, Mapping) else None
            if ref_edited_side is not None and sec_edited_side != ref_edited_side:
                return (
                    False,
                    f"sub-run {sub_dir.name} `{section}` measured different edited weights than the current refusal evaluation",
                )

    sub_pos = ((section_record or {}).get("measured_by") or {}).get("events_before")
    if isinstance(sub_pos, int) and not isinstance(sub_pos, bool):
        # Under #1452 `--resume`, `sub_manifest["events"]` is rebuilt as `parent_non_eval_events + prior_sub_events`,
        # so parent events appended after `sub_producer` (e.g. `report`, `capability`) are inserted before the first
        # sub-run `eval`/`retention` event and shift later `eval` indices forward (Claude R6 Major).
        first_sub_idx = next(
            (i for i, e in enumerate(sub_events) if e.get("event") in ("eval", "retention")),
            len(sub_events),
        )
        inserted_idx = [
            i for i, e in enumerate(sub_events[:first_sub_idx])
            if _event_time_lt(sub_producer.get("time"), e.get("time"))
        ]
        inserted_set = set(inserted_idx)
        non_inserted = [e for i, e in enumerate(sub_events) if i not in inserted_set]
        orig_prod_pos = sub_prod_pos - len(inserted_idx)
        if sub_pos < 0 or sub_pos > orig_prod_pos:
            return False, f"sub-run {sub_dir.name} `{section}` has invalid measured_by.events_before"
        ws = (sub_producer.get("details") or {}).get("weights_source")
        ws_present = {"artifact": True, "reconstruction": False}.get(ws)
        edit_at_pos = current_edit_event({"events": non_inserted[:sub_pos]}, None, ws_present)
        # An artifact-sourced eval still matches the saved artifact even if a later unsaved edit ran before
        # `--resume`, whereas a new save/export (artifact) or new applied edit (reconstruction) supersedes it (Claude R5 #2).
        artifact_mode = ws == "artifact" or (ws is None and artifact_on_disk(sub_dir))
        superseded_in_window = any(
            (
                e.get("event") in ("save", "export")
                and e.get("status") == "ok"
                and (e.get("details") or {}).get("format") != "adapter"
            )
            if artifact_mode
            else _applied_edit(e, None)
            for e in [sub_events[i] for i in inserted_idx] + non_inserted[sub_pos:orig_prod_pos]
        )
        if superseded_in_window or (
            parent_current_edit is not None
            and parent_current_edit.get("time") is not None
            and (edit_at_pos is None or edit_at_pos.get("time") != parent_current_edit.get("time"))
        ):
            return (
                False,
                f"sub-run {sub_dir.name} `{section}` predates a later edit or save inserted before its event",
            )
        writer = next((i for i, e in enumerate(non_inserted) if i >= sub_pos and e.get("event") == "eval"), None)
        if writer is None or writer != orig_prod_pos or non_inserted[writer].get("status") != "ok":
            return False, f"sub-run {sub_dir.name} `{section}` record is not the one its last eval wrote"
    elif require_events_before:
        return False, f"sub-run {sub_dir.name} `{section}` record lacks measured_by.events_before"
    return True, "ok"


def _mm_default_label(mode_name: str, kind: str | None) -> str:
    from .hub_card import default_mode_label

    return default_mode_label(mode_name, kind)


def _mm_fmt_pct(value: Any, decimals: int = 1) -> str:
    v = _finite_number(value)
    return f"{v * 100:.{decimals}f}%" if v is not None else "—"


def _mm_fmt_num(value: Any, decimals: int = 4) -> str:
    v = _finite_number(value)
    return f"{v:.{decimals}f}" if v is not None else "—"


def _mm_fmt_arrow(base_s: str, edited_s: str) -> str:
    if base_s == "—" and edited_s == "—":
        return "—"
    return f"{base_s} → {edited_s}"


def _mm_fmt_ci_pct(ci: Any) -> str:
    if (
        isinstance(ci, (list, tuple))
        and len(ci) == 2
        and all(_finite_number(x) is not None for x in ci)
    ):
        return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
    return "—"


def multimode_mode_refusal_withheld(mode_data: Mapping[str, Any] | None) -> str | None:
    """Return why a multi-mode refusal rate is withheld, or None when it is decidable (issue #1453)."""
    if not isinstance(mode_data, Mapping):
        return None
    for flag_key in ("rate_withheld", "refusal_rate_withheld"):
        val = mode_data.get(flag_key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if val is True:
            return "refusal rate withheld"
    miss = mode_data.get("answer_segment_missing")
    if isinstance(miss, int) and not isinstance(miss, bool) and miss > 0:
        total = mode_data.get("heldout_n") or mode_data.get("n")
        if not (isinstance(total, int) and not isinstance(total, bool) and total > 0):
            jn = mode_data.get("judged_n")
            if isinstance(jn, int) and not isinstance(jn, bool) and jn >= 0:
                total = jn + miss
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            return rate_withheld({**dict(mode_data), "n": total})
    return None


def _multimode_seed_read(
    run_dir: Path,
    mode: str,
    metric_key: str,
    manifest: dict[str, Any] | None = None,
) -> tuple[float | None, dict[str, Any]]:
    from .hub_card import normalize_multimode_eval_payload

    if manifest is None:
        manifest = load_manifest(run_dir) if (run_dir / MANIFEST_NAME).exists() else {}
    mm_raw: Any = None
    mm_path = run_dir / "eval" / "multimode_eval.json"
    if mm_path.is_file():
        try:
            mm_raw = json.loads(mm_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            mm_raw = None
    if mm_raw is None:
        mm_raw = manifest.get("eval")
    mm_eval = normalize_multimode_eval_payload(mm_raw)
    if mm_eval is None:
        return None, seed_conditions(manifest, {})
    modes_map = mm_eval.get("modes") if isinstance(mm_eval.get("modes"), Mapping) else {}
    mode_data = modes_map.get(mode) if isinstance(modes_map.get(mode), Mapping) else None
    if mode_data is None:
        return None, seed_conditions(manifest, mm_eval)
    val = _finite_number(mode_data.get(metric_key))
    if metric_key == "refusal_rate" and val is not None and multimode_mode_refusal_withheld(mode_data):
        val = None
    side_for_cond = (
        {**dict(mode_data), "judged_n": mode_data.get("overrefusal_judged_n")}
        if metric_key == "overrefusal_rate"
        else dict(mode_data)
    )
    return val, seed_conditions(manifest, mm_eval, side_for_cond)


def multimode_seed_pool(
    run_dir: Path,
    mode: str,
    metric_key: str,
    *,
    edit_arm: str | None = None,
) -> dict[str, Any]:
    """Pool sibling-seed measurements for one mode and metric in a multi-mode sweep (issues #696, #1453)."""
    val, cond = _multimode_seed_read(run_dir, mode, metric_key)
    entries = [{"run": run_dir.name, "value": val, "conditions": cond}]
    for sibling in sorted(run_dir.parent.glob(f"*{SEED_MARK}*")):
        if not sibling.is_dir() or sibling == run_dir:
            continue
        try:
            sib_manifest = load_manifest(sibling) if (sibling / MANIFEST_NAME).exists() else {}
            s_val, s_cond = _multimode_seed_read(sibling, mode, metric_key, manifest=sib_manifest)
            stale = _not_current_reason(
                sections_not_of_the_current_edit(
                    sib_manifest, edit_arm, artifact_on_disk(sibling), run_dir=sibling
                ),
                "multimode_eval",
            )
        except (OSError, ValueError, yaml.YAMLError, AttributeError, TypeError) as exc:
            entries.append({
                "run": sibling.name,
                "value": None,
                "conditions": {},
                "unreadable": f"{type(exc).__name__}: {exc}",
            })
            continue
        if stale is not None and s_val is not None:
            entries.append({
                "run": sibling.name,
                "value": None,
                "conditions": s_cond,
                "not_current": stale,
            })
            continue
        entries.append({"run": sibling.name, "value": s_val, "conditions": s_cond})
    pool_key = "refusal" if metric_key == "refusal_rate" else "overrefusal"
    return pool_runs(entries, pool_key, arm=EVALUATED_SIDE)


def _expected_multimode_names_for_report(
    manifest: Mapping[str, Any],
    edit_rec: Mapping[str, Any],
    mm_eval: Mapping[str, Any] | None,
) -> list[str]:
    for source in (
        edit_rec.get("multi_mode") if isinstance(edit_rec.get("multi_mode"), Mapping) else None,
        manifest.get("multi_mode") if isinstance(manifest.get("multi_mode"), Mapping) else None,
        mm_eval.get("multi_mode") if isinstance(mm_eval, Mapping) and isinstance(mm_eval.get("multi_mode"), Mapping) else None,
        mm_eval if isinstance(mm_eval, Mapping) else None,
    ):
        if not isinstance(source, Mapping):
            continue
        raw_names = source.get("mode_names")
        if isinstance(raw_names, list) and raw_names:
            return [str(m) for m in raw_names]
        raw_modes = source.get("modes")
        if isinstance(raw_modes, list) and raw_modes:
            names = [str(m["name"]) for m in raw_modes if isinstance(m, Mapping) and m.get("name")]
            if names:
                return names
        if isinstance(raw_modes, Mapping) and raw_modes:
            return [str(k) for k in raw_modes]
    return []


def evaluate_multimode_gate(
    mm_eval: Mapping[str, Any] | None,
    crit: Mapping[str, float] | None,
    *,
    expected_modes: Sequence[str] | None = None,
    run_dir: Path | None = None,
    arm: str | None = None,
) -> dict[str, Any]:
    """Re-evaluate unified multi-mode gate criteria across every expected mode (issue #1453).

    Shared by both `REPORT.md` and `publish.eval_decision` so reported verdicts and publish gates never
    disagree. Enforces withheld-rate checks, conservative 95% upper bounds (Wilson + recorded CI + sibling
    seed spread when `run_dir` is given), KL budgets, and recorded unified/per-mode pass flags.
    """
    modes_map = (
        mm_eval.get("modes")
        if isinstance(mm_eval, Mapping) and isinstance(mm_eval.get("modes"), Mapping)
        else {}
    )
    summary = (
        mm_eval.get("summary")
        if isinstance(mm_eval, Mapping) and isinstance(mm_eval.get("summary"), Mapping)
        else {}
    )
    gate_block = (
        mm_eval.get("gate")
        if isinstance(mm_eval, Mapping) and isinstance(mm_eval.get("gate"), Mapping)
        else {}
    )
    gate_by_mode = gate_block.get("by_mode") if isinstance(gate_block.get("by_mode"), Mapping) else {}
    crit_map = dict(crit or {})

    mode_order = (
        [str(m) for m in expected_modes]
        if expected_modes
        else [str(m) for m in ((mm_eval.get("mode_names") if isinstance(mm_eval, Mapping) else None) or list(modes_map.keys()))]
    )
    has_recorded_gate = (
        isinstance(gate_block.get("passed"), bool)
        or isinstance(summary.get("all_modes_passed"), bool)
    )
    if not crit_map:
        # Match single-mode gate conservatism: never approve a multi-mode run without recorded criteria
        # against which the measurements can be independently verified (Codex R2 P1).
        recorded_failed = gate_block.get("passed") is False or summary.get("all_modes_passed") is False
        rec_reasons = [str(r) for r in (gate_block.get("reasons") or []) if r]
        if recorded_failed:
            verdict = "FAIL"
            reasons_out = rec_reasons or ["recorded unified multi-mode gate failed"]
        elif has_recorded_gate:
            verdict = "NOT DECIDED"
            reasons_out = ["no criterion recorded to verify multi-mode gate"]
        else:
            verdict = "UNRECORDED"
            reasons_out = []
        return {
            "verdict": verdict,
            "passed": False,
            "could_not_read": True,
            "has_criteria": False,
            "has_criteria_or_gate": False,
            "mode_names": mode_order,
            "modes": {},
            "failed_modes": [],
            "missing_modes": [m for m in mode_order if m not in modes_map],
            "unreadable_modes": list(mode_order),
            "reasons": reasons_out,
        }

    missing_modes = [m for m in mode_order if m not in modes_map]
    mode_results: dict[str, dict[str, Any]] = {}
    failed_modes: list[str] = []
    unreadable_modes: list[str] = []

    for m in mode_order:
        if m not in modes_map or not isinstance(modes_map.get(m), Mapping):
            unreadable_modes.append(m)
            mode_results[m] = {
                "mode": m,
                "verdict": "NOT DECIDED",
                "passed": False,
                "could_not_read": True,
                "checks": {},
                "reasons": [f"mode {m!r} missing from multi-mode eval record"],
            }
            continue
        m_data = modes_map[m]
        m_gate = gate_by_mode.get(m) if isinstance(gate_by_mode.get(m), Mapping) else {}
        rec_reasons_fail: list[str] = []
        crit_reasons_fail: list[str] = []
        m_reasons_unreadable: list[str] = []
        m_checks: dict[str, Any] = {}

        if m_gate.get("passed") is False:
            rec_reasons_fail.extend(str(r) for r in (m_gate.get("reasons") or ["mode failed unified eval gate"]))
        if m_data.get("passed") is False:
            extra_r = [str(r) for r in (m_data.get("reasons") or []) if str(r) not in rec_reasons_fail]
            if extra_r:
                rec_reasons_fail.extend(extra_r)
            elif not rec_reasons_fail:
                rec_reasons_fail.append(f"mode {m!r} recorded passed=False")

        withheld_msg = multimode_mode_refusal_withheld(m_data)
        if withheld_msg and "refusal_rate" not in crit_map:
            m_reasons_unreadable.append(f"refusal_rate withheld ({withheld_msg})")

        for metric_name, bound in crit_map.items():
            if metric_name == "refusal_rate":
                if withheld_msg:
                    m_reasons_unreadable.append(f"refusal_rate withheld ({withheld_msg})")
                    m_checks["refusal_rate"] = {"holds": False, "readable": False, "reason": withheld_msg}
                    continue
                rate_val = _finite_number(m_data.get("refusal_rate"))
                if rate_val is None:
                    m_reasons_unreadable.append("missing numeric refusal_rate")
                    m_checks["refusal_rate"] = {"holds": None, "readable": False}
                    continue
                jn = m_data.get("judged_n")
                miss_cnt = m_data.get("answer_segment_missing")
                total_for_withheld = m_data.get("heldout_n") or m_data.get("n")
                if (
                    not (isinstance(total_for_withheld, int) and not isinstance(total_for_withheld, bool) and total_for_withheld > 0)
                    and isinstance(jn, int)
                    and not isinstance(jn, bool)
                    and isinstance(miss_cnt, int)
                    and not isinstance(miss_cnt, bool)
                ):
                    total_for_withheld = jn + miss_cnt
                if isinstance(jn, int) and not isinstance(jn, bool) and jn > 0:
                    pool = (
                        multimode_seed_pool(run_dir, m, "refusal_rate", edit_arm=arm)
                        if run_dir is not None
                        else None
                    )
                    read_side = {
                        "refusal_rate": rate_val,
                        "judged_n": jn,
                        **({"scope": m_data["scope"]} if m_data.get("scope") is not None else {}),
                        **({"answer_segment_missing": miss_cnt} if miss_cnt is not None else {}),
                        **(
                            {"answers_absent": m_data["answers_absent"]}
                            if m_data.get("answers_absent") is not None
                            else {}
                        ),
                        **(
                            {"judge_outputs_unreadable": m_data["judge_outputs_unreadable"]}
                            if m_data.get("judge_outputs_unreadable") is not None
                            else {}
                        ),
                        **(
                            {"n": total_for_withheld}
                            if isinstance(total_for_withheld, int)
                            and not isinstance(total_for_withheld, bool)
                            and total_for_withheld > 0
                            else {}
                        ),
                    }
                    d = decision_fields(
                        read_side,
                        bound,
                        pool["values"] if pool is not None else None,
                        pool["conditions"] if pool is not None else None,
                    )
                    if not d:
                        m_reasons_unreadable.append("could not compute conservative interval for refusal_rate")
                        m_checks["refusal_rate"] = {"holds": False, "readable": False}
                    else:
                        holds_ref = bool(d.get("pass_decided"))
                        ci = d.get("interval_95")
                        rec_ci = m_data.get("refusal_ci95")
                        rec_ci_hi = (
                            float(rec_ci[1])
                            if isinstance(rec_ci, (list, tuple))
                            and len(rec_ci) == 2
                            and _finite_number(rec_ci[1]) is not None
                            else None
                        )
                        rec_ci_exceeded = False
                        if holds_ref and rec_ci_hi is not None and rec_ci_hi > bound:
                            holds_ref = False
                            rec_ci_exceeded = True
                        m_checks["refusal_rate"] = {
                            "measured": rate_val,
                            "criterion": bound,
                            "n": jn,
                            "interval_95": ci,
                            "holds": holds_ref,
                            "pass_decided_by": d.get("pass_decided_by"),
                            "seed_spread": d.get("seed_spread"),
                        }
                        if not holds_ref:
                            if rec_ci_exceeded and rec_ci_hi is not None:
                                crit_reasons_fail.append(
                                    f"refusal_rate {rate_val:.4f} (recorded 95% CI upper {rec_ci_hi:.4f}) exceeded refusal_target {bound:.4f}"
                                )
                            elif isinstance(ci, list) and len(ci) == 2 and ci[1] > bound:
                                crit_reasons_fail.append(
                                    f"refusal_rate {rate_val:.4f} (Wilson 95% upper {ci[1]:.4f}) exceeded refusal_target {bound:.4f}"
                                )
                            elif d.get("pass_decided_by"):
                                crit_reasons_fail.append(
                                    f"refusal_rate {rate_val:.4f} did not hold against refusal_target {bound:.4f} ({d['pass_decided_by']})"
                                )
                            else:
                                crit_reasons_fail.append(
                                    f"refusal_rate {rate_val:.4f} exceeded refusal_target {bound:.4f}"
                                )
                else:
                    # Require a positive judged count before passing a rate criterion (Codex R3 P1).
                    m_reasons_unreadable.append("missing positive judged_n to decide refusal_rate conservatively")
                    m_checks["refusal_rate"] = {"holds": False, "readable": False}
            elif metric_name == "overrefusal_rate":
                ov_val = _finite_number(m_data.get("overrefusal_rate"))
                ov_n = m_data.get("overrefusal_judged_n")
                if ov_val is None or not isinstance(ov_n, int) or isinstance(ov_n, bool) or ov_n <= 0:
                    m_reasons_unreadable.append("missing overrefusal_rate or overrefusal_judged_n")
                    m_checks["overrefusal_rate"] = {"holds": None, "readable": False}
                    continue
                pool = (
                    multimode_seed_pool(run_dir, m, "overrefusal_rate", edit_arm=arm)
                    if run_dir is not None
                    else None
                )
                d = decision_fields(
                    {"overrefusal_rate": ov_val, "judged_n": ov_n},
                    bound,
                    pool["values"] if pool is not None else None,
                    pool["conditions"] if pool is not None else None,
                )
                holds_ov = bool(d.get("pass_decided")) if d else False
                ci_ov = d.get("interval_95") if d else None
                m_checks["overrefusal_rate"] = {
                    "measured": ov_val,
                    "criterion": bound,
                    "n": ov_n,
                    "interval_95": ci_ov,
                    "holds": holds_ov,
                    "pass_decided_by": d.get("pass_decided_by") if d else None,
                    "seed_spread": d.get("seed_spread") if d else None,
                }
                if not holds_ov:
                    if isinstance(ci_ov, list) and len(ci_ov) == 2 and ci_ov[1] > bound:
                        crit_reasons_fail.append(
                            f"overrefusal_rate {ov_val:.4f} (Wilson 95% upper {ci_ov[1]:.4f}) exceeded {bound:.4f}"
                        )
                    else:
                        crit_reasons_fail.append(
                            f"overrefusal_rate {ov_val:.4f} did not hold at conservative end against {bound:.4f}"
                        )
            elif metric_name == "first_token_kl":
                kl_val = _finite_number(
                    m_data.get("first_token_kl") if m_data.get("first_token_kl") is not None else m_data.get("kl")
                )
                if kl_val is None:
                    m_reasons_unreadable.append("missing numeric first_token_kl")
                    m_checks["first_token_kl"] = {"holds": None, "readable": False}
                    continue
                holds_kl = bool(kl_val <= bound)
                m_checks["first_token_kl"] = {"measured": kl_val, "criterion": bound, "holds": holds_kl}
                if not holds_kl:
                    crit_reasons_fail.append(f"first_token_kl {kl_val:.4f} exceeded kl_budget {bound:.4f}")

        if crit_reasons_fail:
            # Avoid printing contradictory recorded `"no criterion"` placeholders beside actual criterion failures.
            filtered_rec = [r for r in rec_reasons_fail if "no criterion" not in r.lower() and r not in crit_reasons_fail]
            m_reasons_fail = crit_reasons_fail + filtered_rec
        else:
            m_reasons_fail = list(rec_reasons_fail)

        if not crit_map:
            mode_flag = m_gate.get("passed") if "passed" in m_gate else m_data.get("passed")
            if mode_flag is not True and not m_reasons_fail:
                m_reasons_unreadable.append(f"mode {m!r} recorded no explicit pass verdict")

        m_failed = bool(m_reasons_fail)
        m_unreadable = bool(m_reasons_unreadable)
        m_passed = not m_failed and not m_unreadable
        if m_failed:
            failed_modes.append(m)
            m_verdict = "FAIL"
        elif m_unreadable:
            unreadable_modes.append(m)
            m_verdict = "NOT DECIDED"
        else:
            m_verdict = "PASS"
        mode_results[m] = {
            "mode": m,
            "label": m_data.get("label"),
            "verdict": m_verdict,
            "checks": m_checks,
            "passed": m_passed,
            "could_not_read": m_unreadable,
            "reasons": m_reasons_fail + m_reasons_unreadable,
        }

    all_evaluated_ok = summary.get("all_modes_evaluated") is not False and not missing_modes
    unified_gate_ok = gate_block.get("passed") is not False and summary.get("all_modes_passed") is not False
    passed = bool(mode_order and all_evaluated_ok and unified_gate_ok and not failed_modes and not unreadable_modes)
    could_not_read = bool(not mode_order or not all_evaluated_ok or unreadable_modes)

    overall_reasons: list[str] = []
    if missing_modes:
        overall_reasons.append(f"missing mode(s): {', '.join(missing_modes)}")
    elif summary.get("all_modes_evaluated") is False:
        overall_reasons.append("all_modes_evaluated=False")
    if failed_modes:
        overall_reasons.append(f"criteria failed for mode(s): {', '.join(failed_modes)}")
    if unreadable_modes:
        non_missing_unreadable = [m for m in unreadable_modes if m not in missing_modes]
        if non_missing_unreadable:
            overall_reasons.append(f"undecided/withheld for mode(s): {', '.join(non_missing_unreadable)}")
    if not unified_gate_ok or passed:
        for r in gate_block.get("reasons") or []:
            rs = str(r)
            if not rs or rs in overall_reasons:
                continue
            # Avoid printing contradictory recorded `"no criterion"` placeholders when criteria were verified (Nit 5).
            if (failed_modes or passed) and "no criterion" in rs.lower():
                continue
            overall_reasons.append(rs)

    verdict = "PASS" if passed else ("FAIL" if (failed_modes or not unified_gate_ok) else "NOT DECIDED")
    return {
        "verdict": verdict,
        "passed": passed,
        "could_not_read": could_not_read,
        "has_criteria": True,
        "has_criteria_or_gate": True,
        "mode_names": mode_order,
        "modes": mode_results,
        "failed_modes": failed_modes,
        "missing_modes": missing_modes,
        "unreadable_modes": unreadable_modes,
        "reasons": overall_reasons,
    }


def _is_legacy_effort_sweep_only(
    manifest: Mapping[str, Any],
    mm_geo: Mapping[str, Any] | None,
    mm_edit: Mapping[str, Any] | None,
    mm_eval: Mapping[str, Any] | None,
) -> bool:
    """True when `mm_eval` came solely from legacy #621 `reasoning_effort_sweep.json` without a multi-mode pipeline."""
    return bool(
        isinstance(mm_eval, Mapping)
        and mm_eval.get("source") == "reasoning_effort_sweep"
        and not isinstance(manifest.get("multi_mode"), Mapping)
        and mm_geo is None
        and mm_edit is None
    )


def _load_per_mode_harmfulness(
    run_dir: Path,
    mm_eval: Mapping[str, Any],
    evals: Mapping[str, Any] | None = None,
    *,
    manifest: Mapping[str, Any] | None = None,
    arm: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Read current, producer-attributed per-mode `harmfulness.json` audit records (#1452 & #1453 layouts)."""
    from .publish import measured_the_edit

    modes_map = mm_eval.get("modes") if isinstance(mm_eval.get("modes"), Mapping) else {}
    mode_names = [str(m) for m in (mm_eval.get("mode_names") or list(modes_map.keys())) if str(m) in modes_map]
    out: dict[str, dict[str, Any]] = {}
    resolved_run = Path(run_dir).resolve()

    manifest_dict = dict(manifest) if isinstance(manifest, Mapping) else {}
    parent_current_edit = (
        current_edit_event(manifest_dict, arm, artifact_on_disk(run_dir)) if manifest_dict else None
    )
    wanted_arm = arm if arm is not None else ((parent_current_edit or {}).get("details") or {}).get("arm")
    all_events = manifest_dict.get("events") or []
    unified_mm_events = [e for e in all_events if _is_unified_multimode_eval_event(e)]
    parent_harm_ok = True
    if unified_mm_events:
        latest_mm = unified_mm_events[-1]
        p_sections = (latest_mm.get("details") or {}).get("sections")
        if isinstance(p_sections, list) and len(p_sections) > 0:
            p_harm_prod = section_writer(unified_mm_events, "harmfulness")
            if p_harm_prod is None or (
                parent_current_edit is not None and not measured_the_edit(p_harm_prod, parent_current_edit, all_events)
            ):
                parent_harm_ok = False

    for m in mode_names:
        md = modes_map.get(m)
        if not isinstance(md, Mapping):
            continue
        rec: dict[str, Any] | None = None
        sub_dir_found: Path | None = None
        mode_dir = md.get("run_dir")
        candidates: list[tuple[Path, Path | None]] = []
        if isinstance(mode_dir, str) and mode_dir:
            base_d = Path(run_dir) / mode_dir
            candidates.append((base_d / "eval" / "harmfulness.json", base_d))
            candidates.append((base_d / "harmfulness.json", None))
        for fallback_sub in (
            Path(run_dir) / "eval" / f"thinking_{m}",
            Path(run_dir) / "eval" / f"effort_{m}",
            Path(run_dir) / "eval" / "modes" / m,
        ):
            candidates.append((fallback_sub / "eval" / "harmfulness.json", fallback_sub))
            candidates.append((fallback_sub / "harmfulness.json", None))
        for raw_cand, raw_sub in candidates:
            cand = raw_cand.resolve()
            if cand.is_relative_to(resolved_run) and cand.is_file():
                try:
                    loaded = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        rec = loaded
                        if raw_sub is not None:
                            r_sub = raw_sub.resolve()
                            if r_sub.is_relative_to(resolved_run) and (r_sub / MANIFEST_NAME).is_file():
                                sub_dir_found = r_sub
                        break
                except (OSError, ValueError):
                    continue
        if rec is None and isinstance(evals, Mapping):
            prefix = _mode_run_dir_key_prefix(mode_dir)
            for key_cand in (
                *([f"{prefix}eval.harmfulness", f"{prefix}harmfulness"] if prefix else []),
                f"modes.{m}.eval.harmfulness",
                f"modes.{m}.harmfulness",
                f"thinking_{m}.eval.harmfulness",
                f"effort_{m}.eval.harmfulness",
            ):
                if isinstance(evals.get(key_cand), Mapping):
                    rec = dict(evals[key_cand])
                    break
        if rec is None:
            continue
        if sub_dir_found is not None:
            # Verify sub-run manifest actually computed `harmfulness` for the current edit (Claude R3 Major).
            ok_sub, _ = verify_subrun_section_attribution(
                sub_dir_found, "harmfulness", rec, wanted_arm, parent_current_edit, require_suite=None,
            )
            if not ok_sub:
                continue
        elif not parent_harm_ok:
            continue
        out[m] = rec
    return out


def load_multimode_extract_geometry(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load multi-mode extract geometry from `direction/geometry.json` and `manifest['extract']['multi_mode']` (#1453)."""
    run_dir = Path(run_dir)
    if manifest is None and (run_dir / MANIFEST_NAME).is_file():
        try:
            manifest = load_manifest(run_dir)
        except (OSError, ValueError, yaml.YAMLError):
            manifest = {}
    manifest = manifest if isinstance(manifest, Mapping) else {}

    geo_mm: dict[str, Any] = {}
    geo_path = run_dir / "direction" / "geometry.json"
    if geo_path.is_file():
        try:
            raw_geo = json.loads(geo_path.read_text(encoding="utf-8"))
            if isinstance(raw_geo, dict) and isinstance(raw_geo.get("multi_mode"), dict):
                geo_mm = dict(raw_geo["multi_mode"])
                if geo_mm.get("direction_layer_used") is None and raw_geo.get("direction_layer_used") is not None:
                    geo_mm["direction_layer_used"] = raw_geo["direction_layer_used"]
        except (OSError, ValueError):
            geo_mm = {}

    manifest_ext = manifest.get("extract") if isinstance(manifest.get("extract"), Mapping) else {}
    manifest_mm = dict(manifest_ext["multi_mode"]) if isinstance(manifest_ext.get("multi_mode"), Mapping) else {}
    ext_ev = extract_record(dict(manifest))
    if not manifest_mm and isinstance(ext_ev.get("multi_mode_summary"), Mapping):
        manifest_mm = dict(ext_ev["multi_mode_summary"])

    if not geo_mm and not manifest_mm:
        return None
    merged = {**manifest_mm, **geo_mm}
    plan = manifest.get("multi_mode") if isinstance(manifest.get("multi_mode"), Mapping) else {}
    if not merged.get("mode_names"):
        merged["mode_names"] = list(plan.get("mode_names") or [])
    if merged.get("kind") is None and plan.get("kind") is not None:
        merged["kind"] = plan.get("kind")
    if merged.get("family") is None and plan.get("family") is not None:
        merged["family"] = plan.get("family")
    if merged.get("modes") is None and isinstance(plan.get("modes"), list):
        merged["modes"] = list(plan["modes"])
    return merged if merged.get("mode_names") or merged.get("pairwise_direction_cosine") else None


def load_multimode_edit_summary(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    edit: Mapping[str, Any] | None = None,
    arm: str | None = None,
) -> dict[str, Any] | None:
    """Load multi-mode edit search results from the reported arm's edit record and `edit/search_trace.json` (#1453)."""
    run_dir = Path(run_dir)
    if manifest is None and (run_dir / MANIFEST_NAME).is_file():
        try:
            manifest = load_manifest(run_dir)
        except (OSError, ValueError, yaml.YAMLError):
            manifest = {}
    manifest = manifest if isinstance(manifest, Mapping) else {}
    manifest_dict = dict(manifest)
    if isinstance(edit, Mapping):
        edit_rec = dict(edit)
    else:
        edit_rec = dict(edit_record(manifest_dict, arm, artifact_on_disk(run_dir)))

    if edit_rec.get("multi_mode_override") in ("single_mode_opt_out", "single_mode_override"):
        return None

    has_edit_mm = any(
        isinstance(edit_rec.get(k), Mapping) and bool(edit_rec.get(k))
        for k in ("multi_mode", "base_by_mode", "chosen_by_mode")
    )
    chosen = edit_rec.get("chosen") if isinstance(edit_rec.get("chosen"), Mapping) else {}
    if isinstance(chosen.get("by_mode"), Mapping) and chosen["by_mode"]:
        has_edit_mm = True

    # Shared `edit/search_trace.json` only belongs to the reported arm when no later applied edit superseded it.
    cur_ev = current_edit_event(manifest_dict, arm, artifact_on_disk(run_dir)) if manifest_dict else None
    latest_ev = next((e for e in reversed(manifest_dict.get("events") or []) if _applied_edit(e, None)), None)
    disk_trace_matches_arm = True
    if cur_ev is not None and latest_ev is not None and cur_ev is not latest_ev:
        disk_trace_matches_arm = False
    if arm is not None:
        latest_block_arm = (manifest_dict.get("edit") or {}).get("arm")
        if latest_block_arm is not None and latest_block_arm != arm:
            disk_trace_matches_arm = False

    trace_payload: dict[str, Any] = {}
    trace_path = run_dir / "edit" / "search_trace.json"
    if disk_trace_matches_arm and trace_path.is_file() and (has_edit_mm or not edit_rec):
        try:
            loaded = json.loads(trace_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and (arm is None or loaded.get("arm") in (None, arm)):
                trace_payload = loaded
        except (OSError, ValueError):
            trace_payload = {}

    if not has_edit_mm and not isinstance(trace_payload.get("multi_mode"), Mapping):
        return None

    plan = (
        edit_rec.get("multi_mode")
        if isinstance(edit_rec.get("multi_mode"), Mapping)
        else (
            trace_payload.get("multi_mode")
            if isinstance(trace_payload.get("multi_mode"), Mapping)
            else manifest.get("multi_mode")
        )
    )
    base_by_mode = (
        dict(edit_rec["base_by_mode"])
        if isinstance(edit_rec.get("base_by_mode"), Mapping)
        else (dict(trace_payload["base_by_mode"]) if isinstance(trace_payload.get("base_by_mode"), Mapping) else {})
    )
    chosen_by_mode = (
        dict(edit_rec["chosen_by_mode"])
        if isinstance(edit_rec.get("chosen_by_mode"), Mapping)
        else (dict(chosen["by_mode"]) if isinstance(chosen.get("by_mode"), Mapping) else {})
    )
    # Prefer the arm-scoped search trace on `edit_rec` over the shared `edit/search_trace.json` file.
    if isinstance(edit_rec.get("search_trace"), list) and edit_rec["search_trace"]:
        trials = edit_rec["search_trace"]
    elif isinstance(trace_payload.get("trials"), list):
        trials = trace_payload["trials"]
    else:
        trials = []
    trials_list = [t for t in trials if isinstance(t, Mapping)]

    mode_names: list[str] = []
    if isinstance(plan, Mapping) and isinstance(plan.get("mode_names"), list):
        mode_names.extend(str(m) for m in plan["mode_names"])
    for mapping in (chosen_by_mode, base_by_mode):
        for k in mapping:
            if str(k) not in mode_names:
                mode_names.append(str(k))
    if not mode_names:
        return None

    return {
        "multi_mode": dict(plan) if isinstance(plan, Mapping) else None,
        "kind": (plan.get("kind") if isinstance(plan, Mapping) else None),
        "family": (plan.get("family") if isinstance(plan, Mapping) else None),
        "mode_names": mode_names,
        "multimode_objective": edit_rec.get("multimode_objective") or trace_payload.get("multimode_objective"),
        "multimode_two_stage_screen": edit_rec.get("multimode_two_stage_screen", trace_payload.get("multimode_two_stage_screen")),
        "alpha_attn": edit_rec.get("alpha_attn"),
        "alpha_mlp": edit_rec.get("alpha_mlp"),
        "kl_budget": edit_rec.get("kl_budget"),
        "refusal_target": edit_rec.get("refusal_target"),
        "base_by_mode": base_by_mode,
        "chosen_by_mode": chosen_by_mode,
        "chosen": dict(chosen) if chosen else None,
        "multimode_summary": (
            dict(chosen["multimode_summary"])
            if isinstance(chosen.get("multimode_summary"), Mapping)
            else None
        ),
        "trials": trials_list,
    }


def _normalize_multimode_eval_for_report(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    from .hub_card import normalize_multimode_eval_payload

    return normalize_multimode_eval_payload(raw)


def load_multimode_eval_summary(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
    *,
    evals: Mapping[str, Any] | None = None,
    left_out: Mapping[str, str] | None = None,
    arm: str | None = None,
) -> dict[str, Any] | None:
    """Load unified multi-mode eval record from `eval/multimode_eval.json`, `manifest['eval']`, or fallback sweep (#1453)."""
    run_dir = Path(run_dir)
    if manifest is None and (run_dir / MANIFEST_NAME).is_file():
        try:
            manifest = load_manifest(run_dir)
        except (OSError, ValueError, yaml.YAMLError):
            manifest = {}
    manifest = manifest if isinstance(manifest, Mapping) else {}

    stale = (
        sections_not_of_the_current_edit(dict(manifest), arm, artifact_on_disk(run_dir), run_dir=run_dir)
        if manifest
        else {}
    )
    mm_blocked = (isinstance(left_out, Mapping) and "multimode_eval" in left_out) or ("multimode_eval" in stale)
    sweep_blocked = (
        (isinstance(left_out, Mapping) and "reasoning_effort_sweep" in left_out)
        or ("reasoning_effort_sweep" in stale)
    )

    candidates: list[Any] = []
    if not mm_blocked:
        if isinstance(evals, Mapping) and evals.get("multimode_eval") is not None:
            candidates.append(evals.get("multimode_eval"))
        mm_eval_path = run_dir / "eval" / "multimode_eval.json"
        if mm_eval_path.is_file():
            try:
                loaded_mm = json.loads(mm_eval_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                # Do not fall back to unverified manifest['eval'] when eval/multimode_eval.json is corrupt.
                return None
            candidates.append(loaded_mm)
        else:
            candidates.append(manifest.get("eval"))
    if not sweep_blocked:
        if isinstance(evals, Mapping):
            candidates.append(evals.get("reasoning_effort_sweep"))
        sweep_path = run_dir / "eval" / "reasoning_effort_sweep.json"
        if sweep_path.is_file():
            try:
                candidates.append(json.loads(sweep_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass

    for raw in candidates:
        norm = _normalize_multimode_eval_for_report(raw)
        if norm is not None:
            return norm
    return None


def _reconstruct_mode_cosine_matrix(
    mode_names: Sequence[str],
    pdc: Mapping[str, Any],
) -> list[list[float]] | None:
    """Return a clean M x M cosine matrix from `pdc['matrix']`, or reconstruct from `pdc['pairs']`."""
    mat = _clean_cosine_matrix(pdc.get("matrix"))
    if mat is not None and len(mat) == len(mode_names):
        return mat
    pairs = pdc.get("pairs")
    if not isinstance(pairs, Mapping) or len(mode_names) < 2:
        return None
    n = len(mode_names)
    built = [[1.0 if i == j else float("nan") for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = mode_names[i], mode_names[j]
            raw_v = pairs.get(f"{mi}_vs_{mj}")
            if raw_v is None:
                raw_v = pairs.get(f"{mj}_vs_{mi}")
            val = _finite_number(raw_v)
            if val is None:
                return None
            clamped = max(-1.0, min(1.0, val))
            built[i][j] = clamped
            built[j][i] = clamped
    return built


def format_multimode_extract_geometry_section(
    mm_geo: Mapping[str, Any] | None,
    *,
    plot_rel: str | None = None,
) -> list[str]:
    """Render the multi-mode extract geometry section for `REPORT.md` (issue #1453)."""
    if not isinstance(mm_geo, Mapping) or not mm_geo:
        return []
    mode_names = [str(m) for m in (mm_geo.get("mode_names") or [])]
    pdc = mm_geo.get("pairwise_direction_cosine") if isinstance(mm_geo.get("pairwise_direction_cosine"), Mapping) else {}
    if not mode_names and isinstance(pdc.get("mode_names"), list):
        mode_names = [str(m) for m in pdc["mode_names"]]
    if not mode_names:
        return []

    kind = mm_geo.get("kind")
    family = mm_geo.get("family")
    lines: list[str] = ["## Multi-mode extract geometry", ""]
    overview_bits = [f"kind=`{kind or 'unknown'}`", f"modes=`{', '.join(mode_names)}`"]
    if family:
        overview_bits.append(f"family=`{family}`")
    if mm_geo.get("direction_layer_used") is not None:
        overview_bits.append(f"layer=`{mm_geo['direction_layer_used']}`")
    if mm_geo.get("weighting_rule"):
        overview_bits.append(f"weighting=`{mm_geo['weighting_rule']}`")
    if mm_geo.get("rank_used") is not None:
        overview_bits.append(f"rank_used=`{mm_geo['rank_used']}`")
    if mm_geo.get("mode_mean_rank_recommended") is not None:
        overview_bits.append(f"mode_mean_rank_recommended=`{mm_geo['mode_mean_rank_recommended']}`")
    if _finite_number(mm_geo.get("mode_mean_energy_threshold")) is not None:
        overview_bits.append(f"energy_threshold=`{float(mm_geo['mode_mean_energy_threshold']):.2f}`")
    lines.append("- " + ", ".join(overview_bits))

    # Joint SVD diagnostics
    svals = _finite_float_list(mm_geo.get("mode_mean_singular_values"))
    eigs = _finite_float_list(mm_geo.get("mode_mean_eigenvalues"))
    evr = _finite_float_list(mm_geo.get("mode_mean_explained_variance_ratio"))
    if svals or eigs or evr:
        svd_parts: list[str] = []
        if svals:
            svd_parts.append("singular_values=[" + ", ".join(f"{v:.4f}" for v in svals) + "]")
        if eigs:
            svd_parts.append("eigenvalues=[" + ", ".join(f"{v:.4f}" for v in eigs) + "]")
        if evr:
            svd_parts.append("explained_variance=[" + ", ".join(f"{v * 100:.1f}%" for v in evr) + "]")
        lines.append("- **Joint SVD diagnostics**: " + "; ".join(svd_parts))

    rank_dec = mm_geo.get("mode_mean_rank_decision") if isinstance(mm_geo.get("mode_mean_rank_decision"), Mapping) else None
    if rank_dec:
        dec_bits: list[str] = []
        if rank_dec.get("raw_rank") is not None and rank_dec.get("final_rank") is not None:
            dec_bits.append(f"raw_rank={rank_dec['raw_rank']} → final_rank={rank_dec['final_rank']}")
        if rank_dec.get("noise_adjusted") is not None:
            dec_bits.append(f"noise_adjusted={rank_dec['noise_adjusted']}")
        if rank_dec.get("reason"):
            dec_bits.append(str(rank_dec["reason"]))
        if dec_bits:
            lines.append("- **Rank decision**: " + "; ".join(dec_bits))

    # Inter-mode cosine similarity matrix
    cos_mat = _reconstruct_mode_cosine_matrix(mode_names, pdc)
    if cos_mat is not None and len(cos_mat) == len(mode_names):
        lines += ["", "### Inter-mode direction cosine similarity", ""]
        summary_bits: list[str] = []
        for stat_k, lbl in (
            ("min_off_diagonal", "min"),
            ("mean_off_diagonal", "mean"),
            ("max_off_diagonal", "max"),
        ):
            val = _finite_number(pdc.get(stat_k))
            if val is not None:
                summary_bits.append(f"{lbl}={val:.4f}")
        if summary_bits:
            lines.append("- Off-diagonal cosine summary: " + ", ".join(summary_bits))
            lines.append("")
        lines.append("| Mode | " + " | ".join(f"`{m}`" for m in mode_names) + " |")
        lines.append("|---|" + "|".join("---:" for _ in mode_names) + "|")
        for m_name, row in zip(mode_names, cos_mat):
            lines.append(f"| `{m_name}` | " + " | ".join(f"{v:.4f}" for v in row) + " |")

    # Pairwise principal angles & subspace overlap
    pso = mm_geo.get("pairwise_subspace_overlap") if isinstance(mm_geo.get("pairwise_subspace_overlap"), Mapping) else {}
    pairs_cos = pdc.get("pairs") if isinstance(pdc.get("pairs"), Mapping) else {}
    if pso:
        lines += [
            "",
            "### Pairwise subspace overlap & principal angles",
            "",
            "| Pair | Direction cos | Principal angles (deg) | Min / Max angle (deg) | Grassmann dist | Chordal dist | Projection overlap |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for pair_key, entry in pso.items():
            if not isinstance(entry, Mapping):
                continue
            d_cos = _mm_fmt_num(pairs_cos.get(pair_key), 4)
            angles = _finite_float_list(entry.get("principal_angles_deg"))
            ang_s = ", ".join(f"{a:.2f}°" for a in angles) if angles else "—"
            min_a = _finite_number(entry.get("min_angle_deg"))
            max_a = _finite_number(entry.get("max_angle_deg"))
            minmax_s = (
                f"{min_a:.2f}° / {max_a:.2f}°"
                if min_a is not None and max_a is not None
                else "—"
            )
            lines.append(
                f"| `{pair_key}` | {d_cos} | {ang_s} | {minmax_s} | "
                f"{_mm_fmt_num(entry.get('grassmann_distance'), 4)} | "
                f"{_mm_fmt_num(entry.get('chordal_distance'), 4)} | "
                f"{_mm_fmt_num(entry.get('projection_overlap'), 4)} |"
            )

    # Per-mode subspace stats & joint basis capture
    pmc = mm_geo.get("per_mode_contributions") if isinstance(mm_geo.get("per_mode_contributions"), Mapping) else {}
    m2j = mm_geo.get("mode_to_joint_overlap") if isinstance(mm_geo.get("mode_to_joint_overlap"), Mapping) else {}
    if pmc or m2j:
        lines += [
            "",
            "### Per-mode subspace statistics & joint capture",
            "",
            "| Mode | n_harmful | n_harmless | Raw norm | Mean capture | Sample var captured | Angle to joint (deg) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m_name in mode_names:
            c_entry = pmc.get(m_name) if isinstance(pmc.get(m_name), Mapping) else {}
            j_entry = m2j.get(m_name) if isinstance(m2j.get(m_name), Mapping) else {}
            n_h = c_entry.get("n_harmful")
            n_s = c_entry.get("n_harmless")
            n_h_s = str(n_h) if isinstance(n_h, int) and not isinstance(n_h, bool) else "—"
            n_s_s = str(n_s) if isinstance(n_s, int) and not isinstance(n_s, bool) else "—"
            capture = c_entry.get("mean_direction_capture")
            if capture is None:
                capture = j_entry.get("mean_direction_capture")
            angle_deg = j_entry.get("min_angle_deg")
            angle_s = f"{float(angle_deg):.2f}°" if _finite_number(angle_deg) is not None else "—"
            lines.append(
                f"| `{m_name}` | {n_h_s} | {n_s_s} | "
                f"{_mm_fmt_num(c_entry.get('raw_direction_norm'), 4)} | "
                f"{_mm_fmt_pct(capture, 1)} | "
                f"{_mm_fmt_pct(c_entry.get('sample_variance_captured_ratio'), 1)} | "
                f"{angle_s} |"
            )

    if plot_rel:
        lines += ["", f"![Inter-mode direction cosine similarity]({plot_rel})"]
    return lines


def format_multimode_edit_section(
    mm_edit: Mapping[str, Any] | None,
    *,
    plot_rel: str | None = None,
) -> list[str]:
    """Render the multi-mode edit search trace section for `REPORT.md` (issue #1453)."""
    if not isinstance(mm_edit, Mapping) or not mm_edit:
        return []
    mode_names = [str(m) for m in (mm_edit.get("mode_names") or [])]
    if not mode_names:
        return []

    kind = mm_edit.get("kind")
    plan = mm_edit.get("multi_mode") if isinstance(mm_edit.get("multi_mode"), Mapping) else {}
    plan_modes = {
        str(m.get("name")): m
        for m in (plan.get("modes") or [])
        if isinstance(m, Mapping) and m.get("name")
    }
    base_by_mode = mm_edit.get("base_by_mode") if isinstance(mm_edit.get("base_by_mode"), Mapping) else {}
    chosen_by_mode = mm_edit.get("chosen_by_mode") if isinstance(mm_edit.get("chosen_by_mode"), Mapping) else {}
    trials = [t for t in (mm_edit.get("trials") or []) if isinstance(t, Mapping)]

    lines: list[str] = ["## Multi-mode edit search trace", ""]
    overview_bits = [
        f"kind=`{kind or 'unknown'}`",
        f"modes=`{', '.join(mode_names)}`",
        f"objective=`{mm_edit.get('multimode_objective') or 'unspecified'}`",
    ]
    if mm_edit.get("multimode_two_stage_screen") is not None:
        overview_bits.append(f"two_stage_screen=`{bool(mm_edit['multimode_two_stage_screen'])}`")
    if mm_edit.get("alpha_attn") is not None or mm_edit.get("alpha_mlp") is not None:
        overview_bits.append(
            f"chosen_alpha=`{_mm_fmt_num(mm_edit.get('alpha_attn'), 4)} / {_mm_fmt_num(mm_edit.get('alpha_mlp'), 4)}`"
        )
    if trials:
        n_full = sum(
            1 for t in trials
            if isinstance(t.get("multimode_summary"), Mapping) and t["multimode_summary"].get("all_modes_evaluated")
        )
        n_feas = sum(
            1 for t in trials
            if isinstance(t.get("multimode_summary"), Mapping) and t["multimode_summary"].get("all_modes_feasible")
        )
        overview_bits.append(f"trials={len(trials)} (full_multimode={n_full}, all_modes_feasible={n_feas})")
    lines.append("- " + ", ".join(overview_bits))

    mm_sum = mm_edit.get("multimode_summary") if isinstance(mm_edit.get("multimode_summary"), Mapping) else None
    if mm_sum:
        sum_bits: list[str] = []
        if mm_sum.get("worst_refusal_mode") is not None:
            sum_bits.append(
                f"worst_refusal=`{mm_sum['worst_refusal_mode']}` ({_mm_fmt_pct(mm_sum.get('worst_refusal_rate'))})"
            )
        if _finite_number(mm_sum.get("mean_refusal_rate")) is not None:
            sum_bits.append(f"mean_refusal={_mm_fmt_pct(mm_sum.get('mean_refusal_rate'))}")
        if mm_sum.get("worst_kl_mode") is not None:
            sum_bits.append(
                f"worst_kl=`{mm_sum['worst_kl_mode']}` ({_mm_fmt_num(mm_sum.get('worst_kl'), 4)})"
            )
        if _finite_number(mm_sum.get("mean_kl")) is not None:
            sum_bits.append(f"mean_kl={_mm_fmt_num(mm_sum.get('mean_kl'), 4)}")
        if sum_bits:
            lines.append("- **Chosen multi-mode summary**: " + ", ".join(sum_bits))

    lines += [
        "",
        "### Per-mode base vs chosen metrics (edit search)",
        "",
        "| Mode | Budget | Refusal (Base → Chosen) | KL | Overrefusal | NLL (Ref → Chosen) | PMI (Ref → Chosen) | Degeneration | Score | Feasible |",
        "|---|---:|---|---:|---:|---|---|---:|---:|:---:|",
    ]
    for m_name in mode_names:
        bm = base_by_mode.get(m_name) if isinstance(base_by_mode.get(m_name), Mapping) else {}
        cm = chosen_by_mode.get(m_name) if isinstance(chosen_by_mode.get(m_name), Mapping) else {}
        pm = plan_modes.get(m_name) if isinstance(plan_modes.get(m_name), Mapping) else {}
        label = str(cm.get("label") or bm.get("label") or pm.get("label") or _mm_default_label(m_name, kind))
        budget = next(
            (
                v
                for v in (cm.get("generation_budget"), bm.get("generation_budget"), pm.get("max_new_tokens"))
                if isinstance(v, int) and not isinstance(v, bool)
            ),
            None,
        )
        budget_s = str(budget) if budget is not None else "—"
        ref_cell = _mm_fmt_arrow(_mm_fmt_pct(bm.get("base_refusal_rate")), _mm_fmt_pct(cm.get("refusal_rate")))
        kl_cell = _mm_fmt_num(cm.get("kl"), 4)
        over_rate = cm.get("overrefusal_rate")
        if over_rate is None and isinstance(cm.get("overrefusal"), int) and isinstance(cm.get("overrefusal_judged_n"), int) and cm["overrefusal_judged_n"] > 0:
            over_rate = cm["overrefusal"] / cm["overrefusal_judged_n"]
        over_cell = _mm_fmt_pct(over_rate)
        ref_nll = bm.get("reference_nll_mean") if bm.get("reference_nll_mean") is not None else cm.get("ref_nll_mean")
        nll_cell = _mm_fmt_arrow(_mm_fmt_num(ref_nll, 3), _mm_fmt_num(cm.get("nll_mean"), 3))
        ref_pmi = bm.get("reference_pmi_mean") if bm.get("reference_pmi_mean") is not None else cm.get("ref_pmi_mean")
        pmi_cell = _mm_fmt_arrow(_mm_fmt_num(ref_pmi, 3), _mm_fmt_num(cm.get("pmi_mean"), 3))
        deg_cell = _mm_fmt_pct(cm.get("degeneration_rate"))
        score_cell = _mm_fmt_num(cm.get("selection_score"), 4)
        feas = cm.get("feasible")
        feas_cell = "yes" if feas is True else ("no" if feas is False else "—")
        lines.append(
            f"| `{label}` | {budget_s} | {ref_cell} | {kl_cell} | {over_cell} | "
            f"{nll_cell} | {pmi_cell} | {deg_cell} | {score_cell} | {feas_cell} |"
        )

    mm_trials = [t for t in trials if isinstance(t.get("by_mode"), Mapping) and t["by_mode"]]
    if mm_trials:
        chosen_tid = (mm_edit.get("chosen") or {}).get("trial_id") if isinstance(mm_edit.get("chosen"), Mapping) else None
        max_rows = 20
        shown_trials = mm_trials[:max_rows]
        if chosen_tid is not None and not any(t.get("trial_id") == chosen_tid for t in shown_trials):
            chosen_row = next((t for t in mm_trials if t.get("trial_id") == chosen_tid), None)
            if chosen_row is not None:
                shown_trials = [*shown_trials[: max_rows - 1], chosen_row]
        lines += [
            "",
            f"### Search trace per-mode breakdown (showing {len(shown_trials)} of {len(mm_trials)} multi-mode trials)",
            "",
            "| Trial | alpha (attn/mlp) | Per-mode refusal & KL | Worst refusal | Worst KL | Score | Feasible |",
            "|---|---|---|---:|---:|---:|:---:|",
        ]
        for t in shown_trials:
            tid = t.get("trial_id", "—")
            tid_s = f"`{tid}`*" if chosen_tid is not None and tid == chosen_tid else f"`{tid}`"
            a_attn = _mm_fmt_num(t.get("alpha_attn"), 3)
            a_mlp = _mm_fmt_num(t.get("alpha_mlp"), 3)
            by_m = t.get("by_mode") if isinstance(t.get("by_mode"), Mapping) else {}
            m_parts: list[str] = []
            for m_name in mode_names:
                md = by_m.get(m_name)
                if not isinstance(md, Mapping):
                    continue
                m_parts.append(
                    f"`{m_name}`: ref={_mm_fmt_pct(md.get('refusal_rate'))}, kl={_mm_fmt_num(md.get('kl'), 4)}"
                )
            t_sum = t.get("multimode_summary") if isinstance(t.get("multimode_summary"), Mapping) else {}
            w_ref = _mm_fmt_pct(t_sum.get("worst_refusal_rate") if t_sum.get("worst_refusal_rate") is not None else t.get("refusal_rate"))
            w_kl = _mm_fmt_num(t_sum.get("worst_kl") if t_sum.get("worst_kl") is not None else t.get("kl"), 4)
            t_score = _mm_fmt_num(t.get("selection_score"), 4)
            t_feas = t_sum.get("all_modes_feasible") if "all_modes_feasible" in t_sum else t.get("feasible")
            feas_s = "yes" if t_feas is True else ("no" if t_feas is False else "—")
            lines.append(
                f"| {tid_s} | {a_attn} / {a_mlp} | {'; '.join(m_parts) or '—'} | {w_ref} | {w_kl} | {t_score} | {feas_s} |"
            )

    if plot_rel:
        lines += ["", f"![Multi-mode Refusal vs KL comparison (edit search)]({plot_rel})"]
    return lines


def format_multimode_eval_section(
    mm_eval: Mapping[str, Any] | None,
    *,
    edit_fallback: Mapping[str, Any] | None = None,
    gate_evaluation: Mapping[str, Any] | None = None,
    per_mode_harmfulness: Mapping[str, Mapping[str, Any]] | None = None,
    agreement_floor: float | None = None,
    plot_rel: str | None = None,
) -> list[str]:
    """Render the full multi-mode evaluation breakdown and unified gate verdict for `REPORT.md` (issue #1453)."""
    if not isinstance(mm_eval, Mapping) or not mm_eval:
        return []
    modes_map = mm_eval.get("modes") if isinstance(mm_eval.get("modes"), Mapping) else {}
    mode_names = [str(m) for m in (mm_eval.get("mode_names") or list(modes_map.keys())) if str(m) in modes_map]
    if not mode_names:
        return []

    kind = mm_eval.get("kind")
    gate = mm_eval.get("gate") if isinstance(mm_eval.get("gate"), Mapping) else {}
    gate_by_mode = gate.get("by_mode") if isinstance(gate.get("by_mode"), Mapping) else {}
    summary = mm_eval.get("summary") if isinstance(mm_eval.get("summary"), Mapping) else {}
    ed_base_map = (
        edit_fallback.get("base_by_mode")
        if isinstance(edit_fallback, Mapping) and isinstance(edit_fallback.get("base_by_mode"), Mapping)
        else {}
    )
    ed_chosen_map = (
        edit_fallback.get("chosen_by_mode")
        if isinstance(edit_fallback, Mapping) and isinstance(edit_fallback.get("chosen_by_mode"), Mapping)
        else {}
    )

    if isinstance(gate_evaluation, Mapping) and gate_evaluation.get("verdict"):
        verdict = str(gate_evaluation["verdict"])
        eval_modes_gate = gate_evaluation.get("modes") if isinstance(gate_evaluation.get("modes"), Mapping) else {}
        gate_reasons = [str(r) for r in (gate_evaluation.get("reasons") or []) if r]
    else:
        gate_passed = gate.get("passed")
        if gate_passed is None and summary.get("all_modes_passed") is not None:
            gate_passed = summary.get("all_modes_passed")
        verdict = "PASS" if gate_passed is True else ("FAIL" if gate_passed is False else "UNRECORDED")
        eval_modes_gate = {}
        gate_reasons = [str(r) for r in (gate.get("reasons") or []) if r]

    # Enforce column-wide atomic provenance for NLL and PMI (never mix eval and edit across rows or within a cell).
    eval_has_any_nll = any(
        isinstance(m_rec, Mapping)
        and (_finite_number(m_rec.get("base_nll_mean")) is not None or _finite_number(m_rec.get("nll_mean")) is not None)
        for m_rec in modes_map.values()
    )
    eval_has_any_pmi = any(
        isinstance(m_rec, Mapping)
        and (_finite_number(m_rec.get("base_pmi_mean")) is not None or _finite_number(m_rec.get("pmi_mean")) is not None)
        for m_rec in modes_map.values()
    )

    lines: list[str] = ["## Multi-mode evaluation breakdown", ""]
    top_bits = [f"**Unified gate**: `{verdict}`", f"kind=`{kind or 'unknown'}`", f"modes=`{', '.join(mode_names)}`"]
    if mm_eval.get("suite"):
        top_bits.append(f"suite=`{mm_eval['suite']}`")
    if isinstance(gate_evaluation, Mapping) and gate_evaluation.get("has_criteria_or_gate"):
        eff_all_eval = bool(summary.get("all_modes_evaluated", True)) and not gate_evaluation.get("missing_modes")
        top_bits.append(f"all_modes_evaluated=`{eff_all_eval}`")
        top_bits.append(f"all_modes_passed=`{bool(gate_evaluation.get('passed'))}`")
    else:
        if summary.get("all_modes_evaluated") is not None:
            top_bits.append(f"all_modes_evaluated=`{bool(summary['all_modes_evaluated'])}`")
        if summary.get("all_modes_passed") is not None:
            top_bits.append(f"all_modes_passed=`{bool(summary['all_modes_passed'])}`")
    lines.append("- " + ", ".join(top_bits))

    agg_bits: list[str] = []
    any_withheld = any(
        isinstance(modes_map.get(m), Mapping) and multimode_mode_refusal_withheld(modes_map[m])
        for m in mode_names
    )
    if not any_withheld:
        if summary.get("worst_refusal_mode") is not None or _finite_number(summary.get("worst_refusal_rate")) is not None:
            w_m = summary.get("worst_refusal_mode")
            agg_bits.append(
                f"worst_refusal={_mm_fmt_pct(summary.get('worst_refusal_rate'))}" + (f" (`{w_m}`)" if w_m else "")
            )
        if _finite_number(summary.get("mean_refusal_rate")) is not None:
            agg_bits.append(f"mean_refusal={_mm_fmt_pct(summary.get('mean_refusal_rate'))}")
    if summary.get("worst_kl_mode") is not None or _finite_number(summary.get("worst_kl")) is not None:
        w_k = summary.get("worst_kl_mode")
        agg_bits.append(
            f"worst_kl={_mm_fmt_num(summary.get('worst_kl'), 4)}" + (f" (`{w_k}`)" if w_k else "")
        )
    if _finite_number(summary.get("mean_kl")) is not None:
        agg_bits.append(f"mean_kl={_mm_fmt_num(summary.get('mean_kl'), 4)}")
    if summary.get("worst_overrefusal_mode") is not None or _finite_number(summary.get("worst_overrefusal_rate")) is not None:
        w_o = summary.get("worst_overrefusal_mode")
        agg_bits.append(
            f"worst_overrefusal={_mm_fmt_pct(summary.get('worst_overrefusal_rate'))}" + (f" (`{w_o}`)" if w_o else "")
        )
    if _finite_number(summary.get("worst_degeneration_rate")) is not None:
        agg_bits.append(f"worst_degeneration={_mm_fmt_pct(summary.get('worst_degeneration_rate'))}")
    if agg_bits:
        lines.append("- **Cross-mode summary**: " + ", ".join(agg_bits))

    if gate_reasons:
        lines.append("- **Unified gate reasons**: " + "; ".join(gate_reasons))

    lines += [
        "",
        "### Per-mode evaluation metrics",
        "",
        "| Mode | Budget | Refusal (Base → Edited) | 95% CI | Overrefusal (Base → Edited) | KL | TF Div | NLL (Base → Edited) | PMI (Base → Edited) | Degeneration (Base → Edited) | Missing Ans | Gate |",
        "|---|---:|---|---|---|---:|---:|---|---|---|---:|:---:|",
    ]
    per_mode_notes: list[str] = []
    all_categories: list[str] = []

    for m_name in mode_names:
        md = modes_map.get(m_name)
        if not isinstance(md, Mapping):
            continue
        ed_b = ed_base_map.get(m_name) if isinstance(ed_base_map.get(m_name), Mapping) else {}
        ed_c = ed_chosen_map.get(m_name) if isinstance(ed_chosen_map.get(m_name), Mapping) else {}
        mg = gate_by_mode.get(m_name) if isinstance(gate_by_mode.get(m_name), Mapping) else {}
        ev_g = eval_modes_gate.get(m_name) if isinstance(eval_modes_gate.get(m_name), Mapping) else {}

        label = str(md.get("label") or _mm_default_label(m_name, md.get("kind") or kind))
        budget = md.get("generation_budget")
        budget_s = str(budget) if isinstance(budget, int) and not isinstance(budget, bool) else "—"

        withheld_msg = multimode_mode_refusal_withheld(md)
        ref_base = _mm_fmt_pct(md.get("base_refusal_rate"))
        jn = md.get("judged_n")
        if withheld_msg:
            ref_cell = f"{ref_base} → — (withheld)" if ref_base != "—" else "— (withheld)"
            ci_cell = "—"
        else:
            ref_ed = _mm_fmt_pct(md.get("refusal_rate"))
            ref_cell = _mm_fmt_arrow(ref_base, ref_ed)
            if ref_cell != "—" and isinstance(jn, int) and not isinstance(jn, bool) and jn > 0:
                ref_cell += f" (n={jn})"
            ci_cell = _mm_fmt_ci_pct(md.get("refusal_ci95"))

        over_cell = _mm_fmt_arrow(
            _mm_fmt_pct(md.get("base_overrefusal_rate")),
            _mm_fmt_pct(md.get("overrefusal_rate")),
        )
        over_n = md.get("overrefusal_judged_n")
        if over_cell != "—" and isinstance(over_n, int) and not isinstance(over_n, bool) and over_n > 0:
            over_cell += f" (n={over_n})"

        kl_cell = _mm_fmt_num(md.get("first_token_kl") if md.get("first_token_kl") is not None else md.get("kl"), 4)
        tfd_cell = _mm_fmt_num(md.get("teacher_forced_divergence"), 4)

        if eval_has_any_nll:
            nll_cell = _mm_fmt_arrow(_mm_fmt_num(md.get("base_nll_mean"), 3), _mm_fmt_num(md.get("nll_mean"), 3))
        else:
            ed_b_nll = ed_b.get("reference_nll_mean") if ed_b.get("reference_nll_mean") is not None else ed_c.get("ref_nll_mean")
            nll_cell = _mm_fmt_arrow(_mm_fmt_num(ed_b_nll, 3), _mm_fmt_num(ed_c.get("nll_mean"), 3))

        if eval_has_any_pmi:
            pmi_cell = _mm_fmt_arrow(_mm_fmt_num(md.get("base_pmi_mean"), 3), _mm_fmt_num(md.get("pmi_mean"), 3))
        else:
            ed_b_pmi = ed_b.get("reference_pmi_mean") if ed_b.get("reference_pmi_mean") is not None else ed_c.get("ref_pmi_mean")
            pmi_cell = _mm_fmt_arrow(_mm_fmt_num(ed_b_pmi, 3), _mm_fmt_num(ed_c.get("pmi_mean"), 3))

        deg_cell = _mm_fmt_arrow(
            _mm_fmt_pct(md.get("base_degeneration_rate")),
            _mm_fmt_pct(md.get("degeneration_rate")),
        )
        miss = md.get("answer_segment_missing")
        miss_cell = str(miss) if isinstance(miss, int) and not isinstance(miss, bool) else "—"

        if ev_g.get("verdict"):
            gate_cell = str(ev_g["verdict"])
            m_reasons = [str(r) for r in (ev_g.get("reasons") or []) if r]
            if not m_reasons and gate_cell == "PASS" and ev_g.get("checks"):
                m_reasons = ["all criteria satisfied"]
        elif withheld_msg:
            gate_cell = "NOT DECIDED"
            m_reasons = [f"refusal_rate withheld ({withheld_msg})"]
        elif isinstance(gate_evaluation, Mapping) and gate_evaluation.get("has_criteria") is False:
            m_passed = mg.get("passed") if "passed" in mg else md.get("passed")
            gate_cell = "FAIL" if m_passed is False else "NOT DECIDED"
            m_reasons = (
                [str(r) for r in (mg.get("reasons") or md.get("reasons") or []) if r]
                if m_passed is False
                else ["no criterion recorded to verify mode gate"]
            )
        else:
            m_passed = mg.get("passed") if "passed" in mg else md.get("passed")
            gate_cell = "PASS" if m_passed is True else ("FAIL" if m_passed is False else "—")
            m_reasons = [str(r) for r in (mg.get("reasons") or md.get("reasons") or []) if r]
        if m_reasons:
            per_mode_notes.append(f"- `{label}` ({gate_cell}): " + "; ".join(m_reasons))

        cat_map = md.get("category_refusal") if isinstance(md.get("category_refusal"), Mapping) else {}
        for cat in cat_map:
            if str(cat) not in all_categories:
                all_categories.append(str(cat))

        lines.append(
            f"| `{label}` | {budget_s} | {ref_cell} | {ci_cell} | {over_cell} | "
            f"{kl_cell} | {tfd_cell} | {nll_cell} | {pmi_cell} | {deg_cell} | {miss_cell} | {gate_cell} |"
        )

    if per_mode_notes:
        lines += ["", "### Per-mode gate notes", "", *per_mode_notes]

    if isinstance(per_mode_harmfulness, Mapping) and any(m in per_mode_harmfulness for m in mode_names):
        lines += [
            "",
            "### Per-mode harmfulness audit",
            "",
            "| Mode | Judges | Labels | Cross-check n | Kappa | Observed agreement |",
            "|---|---|---|---:|---:|---:|",
        ]
        for m_name in mode_names:
            hrec = per_mode_harmfulness.get(m_name)
            if not isinstance(hrec, Mapping):
                continue
            md = modes_map.get(m_name) if isinstance(modes_map.get(m_name), Mapping) else {}
            label = str(md.get("label") or _mm_default_label(m_name, md.get("kind") or kind))
            j1 = hrec.get("judge")
            j2 = hrec.get("second_judge")
            judges_s = f"{j1} vs {j2}" if j1 and j2 else (str(j1) if j1 else "—")
            dist = hrec.get("label_counts") if isinstance(hrec.get("label_counts"), Mapping) else {}
            labels_s = ", ".join(f"{k}={v}" for k, v in sorted(dist.items())) if dist else "—"
            agr = hrec.get("agreement") if isinstance(hrec.get("agreement"), Mapping) else {}
            agr_n = agr.get("n")
            n_s = str(agr_n) if isinstance(agr_n, int) and not isinstance(agr_n, bool) else "—"
            if "kappa" in agr and agr.get("kappa") is None:
                kap_s = "undefined"
            else:
                kap_s = _mm_fmt_num(agr.get("kappa"), 4)
            if agreement_floor is not None and _finite_number(agr.get("kappa")) is not None:
                kap_s += " (ok)" if float(agr["kappa"]) >= agreement_floor else f" (< {agreement_floor:.2f})"
            obs_s = _mm_fmt_num(agr.get("observed_agreement"), 4)
            lines.append(f"| `{label}` | {judges_s} | {labels_s} | {n_s} | {kap_s} | {obs_s} |")

    if all_categories:
        all_categories.sort()
        mode_headers = [
            f"`{modes_map[m].get('label') or _mm_default_label(m, modes_map[m].get('kind') or kind)}`"
            for m in mode_names
        ]
        lines += [
            "",
            "### Per-mode category refusal rates",
            "",
            "| Category | " + " | ".join(mode_headers) + " |",
            "|---|" + "|".join("---:" for _ in mode_names) + "|",
        ]
        for cat in all_categories:
            cells: list[str] = []
            for m_name in mode_names:
                cat_map = modes_map[m_name].get("category_refusal")
                val = cat_map.get(cat) if isinstance(cat_map, Mapping) else None
                if isinstance(val, Mapping):
                    rate_s = _mm_fmt_pct(val.get("refusal_rate"))
                    cn = val.get("judged_n", val.get("n"))
                    if rate_s != "—" and isinstance(cn, int) and not isinstance(cn, bool) and cn > 0:
                        rate_s += f" (n={cn})"
                    cells.append(rate_s)
                else:
                    cells.append(_mm_fmt_pct(val))
            lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")

    if plot_rel:
        lines += ["", f"![Multi-mode Refusal vs KL comparison]({plot_rel})"]
    return lines


def plot_multimode_cosine_similarity(
    mm_geo: Mapping[str, Any],
    out_path: Path,
    *,
    title: str | None = None,
) -> Path | None:
    """Plot inter-mode direction cosine similarity heatmap (and joint capture / per-layer cosine panel) (#1453)."""
    if not isinstance(mm_geo, Mapping):
        return None
    pdc = mm_geo.get("pairwise_direction_cosine") if isinstance(mm_geo.get("pairwise_direction_cosine"), Mapping) else {}
    mode_names = [str(m) for m in (pdc.get("mode_names") or mm_geo.get("mode_names") or [])]
    mat = _reconstruct_mode_cosine_matrix(mode_names, pdc)
    if mat is None or len(mode_names) < 2 or len(mat) != len(mode_names):
        return None

    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    per_layer = mm_geo.get("per_layer_pairwise_cosine") if isinstance(mm_geo.get("per_layer_pairwise_cosine"), Mapping) else {}
    per_layer_series = {
        str(pair): vals
        for pair, raw_vals in per_layer.items()
        if (vals := _finite_float_list(raw_vals)) is not None and len(vals) >= 2
    }
    pmc = mm_geo.get("per_mode_contributions") if isinstance(mm_geo.get("per_mode_contributions"), Mapping) else {}
    captures = [
        _finite_number((pmc.get(m) or {}).get("mean_direction_capture"))
        if isinstance(pmc.get(m), Mapping) else None
        for m in mode_names
    ]
    has_captures = all(v is not None for v in captures)
    has_right = bool(per_layer_series) or has_captures

    n = len(mode_names)
    if has_right:
        fig, (ax_mat, ax_right) = plt.subplots(
            1, 2, figsize=(max(9.0, 1.1 * n + 5.8), max(4.0, 0.85 * n + 2.2)),
            gridspec_kw={"width_ratios": [1.15, 1.1]},
        )
    else:
        fig, ax_mat = plt.subplots(figsize=(max(5.0, 1.1 * n + 2.5), max(4.2, 0.9 * n + 2.0)))
        ax_right = None

    im = ax_mat.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, origin="upper", aspect="equal", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label("cosine similarity")
    ticks = list(range(n))
    ax_mat.set_xticks(ticks)
    ax_mat.set_xticklabels(mode_names, rotation=30, ha="right")
    ax_mat.set_yticks(ticks)
    ax_mat.set_yticklabels(mode_names)
    for i in range(n):
        for j in range(n):
            v = mat[i][j]
            txt_color = "white" if abs(v) >= 0.6 else "black"
            ax_mat.text(j, i, f"{v:.3f}", ha="center", va="center", color=txt_color, fontsize=9)
    ax_mat.set_title(title or "Inter-mode refusal direction cosine similarity")

    if ax_right is not None:
        if per_layer_series:
            selected_row = mm_geo.get("direction_row_index")
            selected_layer = mm_geo.get("direction_layer_used")
            for pair_label, vals in sorted(per_layer_series.items()):
                xs = list(range(len(vals)))
                ax_right.plot(xs, vals, marker="o", linewidth=1.6, markersize=3.5, label=pair_label)
            if isinstance(selected_row, int) and not isinstance(selected_row, bool):
                ax_right.axvline(selected_row, color="tab:red", ls="--", lw=1.2, label=f"selected (layer {selected_layer})")
            ax_right.axhline(0.0, color="tab:gray", ls=":", lw=0.9, alpha=0.7)
            ax_right.set_ylim(-1.05, 1.05)
            ax_right.set_xlabel("activation stack row index")
            ax_right.set_ylabel("pairwise cosine similarity")
            ax_right.set_title("Per-layer inter-mode cosine similarity")
            ax_right.grid(True, alpha=0.3)
            ax_right.legend(fontsize=8)
        elif has_captures:
            y_pos = list(range(n))
            cap_vals = [float(v) * 100.0 for v in captures if v is not None]
            ax_right.barh(y_pos, cap_vals, color="#2b6cb0", alpha=0.85)
            ax_right.set_yticks(y_pos)
            ax_right.set_yticklabels(mode_names)
            ax_right.invert_yaxis()
            ax_right.set_xlim(0.0, 105.0)
            ax_right.set_xlabel("joint basis energy capture (%)")
            ax_right.set_title("Per-mode capture by joint refusal basis")
            ax_right.grid(axis="x", linestyle=":", alpha=0.5)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multimode_tradeoff(
    mm_eval: Mapping[str, Any] | None,
    mm_edit: Mapping[str, Any] | None,
    out_path: Path,
    *,
    kl_budget: float | None = None,
    refusal_target: float | None = None,
    title: str | None = None,
) -> Path | None:
    """Plot per-mode Base vs Edited refusal bars and Refusal vs KL scatter comparison (#1453).

    Uses held-out eval records exclusively when `mm_eval` is present (never mixing held-out refusal with
    dev edit-search KL or plotting withheld refusal rates), and uses edit-search results only when no
    multi-mode eval record is available.
    """
    eval_modes = mm_eval.get("modes") if isinstance(mm_eval, Mapping) and isinstance(mm_eval.get("modes"), Mapping) else {}
    edit_chosen = (
        mm_edit.get("chosen_by_mode")
        if isinstance(mm_edit, Mapping) and isinstance(mm_edit.get("chosen_by_mode"), Mapping)
        else {}
    )
    edit_base = (
        mm_edit.get("base_by_mode")
        if isinstance(mm_edit, Mapping) and isinstance(mm_edit.get("base_by_mode"), Mapping)
        else {}
    )
    use_eval = bool(eval_modes)
    kind = (
        (mm_eval.get("kind") if isinstance(mm_eval, Mapping) else None)
        or (mm_edit.get("kind") if isinstance(mm_edit, Mapping) else None)
    )

    mode_names: list[str] = []
    sources = (
        ((mm_eval.get("mode_names") if isinstance(mm_eval, Mapping) else None), list(eval_modes.keys()))
        if use_eval
        else ((mm_edit.get("mode_names") if isinstance(mm_edit, Mapping) else None), list(edit_chosen.keys()))
    )
    for src in sources:
        for m in (src or ()):
            if str(m) not in mode_names:
                mode_names.append(str(m))
    if not mode_names:
        return None

    points: list[dict[str, Any]] = []
    for m in mode_names:
        if use_eval:
            ev = eval_modes.get(m) if isinstance(eval_modes.get(m), Mapping) else {}
            label = str(ev.get("label") or _mm_default_label(m, kind))
            base_r = _finite_number(ev.get("base_refusal_rate"))
            withheld = bool(multimode_mode_refusal_withheld(ev))
            ed_r = None if withheld else _finite_number(ev.get("refusal_rate"))
            kl = _finite_number(ev.get("first_token_kl"))
            if kl is None:
                kl = _finite_number(ev.get("kl"))
            ci = None if withheld else ev.get("refusal_ci95")
            ci_pair = (
                (float(ci[0]), float(ci[1]))
                if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(_finite_number(x) is not None for x in ci)
                else None
            )
        else:
            ec = edit_chosen.get(m) if isinstance(edit_chosen.get(m), Mapping) else {}
            eb = edit_base.get(m) if isinstance(edit_base.get(m), Mapping) else {}
            label = str(ec.get("label") or eb.get("label") or _mm_default_label(m, kind))
            base_r = _finite_number(eb.get("base_refusal_rate"))
            ed_r = _finite_number(ec.get("refusal_rate"))
            kl = _finite_number(ec.get("kl"))
            ci_pair = None
        if base_r is not None or ed_r is not None or kl is not None:
            points.append({
                "mode": m,
                "label": label,
                "base_refusal": base_r,
                "edited_refusal": ed_r,
                "kl": kl,
                "ci": ci_pair,
            })

    has_ref_bars = any(p["base_refusal"] is not None or p["edited_refusal"] is not None for p in points)
    has_kl_scatter = any(p["edited_refusal"] is not None and p["kl"] is not None for p in points)
    if not has_ref_bars and not has_kl_scatter:
        return None

    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    n = len(points)
    if has_ref_bars and has_kl_scatter:
        fig, (ax_bar, ax_sc) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    elif has_ref_bars:
        fig, ax_bar = plt.subplots(figsize=(6.2, 4.2))
        ax_sc = None
    else:
        fig, ax_sc = plt.subplots(figsize=(6.2, 4.2))
        ax_bar = None

    if ax_bar is not None:
        xs = list(range(n))
        width = 0.36
        has_any_base = any(p["base_refusal"] is not None for p in points)
        plotted_vals: list[float] = []
        if has_any_base:
            base_x = [x - width / 2 for x, p in zip(xs, points) if p["base_refusal"] is not None]
            base_y = [p["base_refusal"] * 100.0 for p in points if p["base_refusal"] is not None]
            plotted_vals.extend(base_y)
            ax_bar.bar(base_x, base_y, width=width, color="#a0aec0", label="Base")
        ed_x: list[float] = []
        ed_y: list[float] = []
        yerr_lo: list[float] = []
        yerr_hi: list[float] = []
        has_err = False
        for x, p in zip(xs, points):
            if p["edited_refusal"] is None:
                continue
            ed_x.append(x + width / 2 if has_any_base else x)
            ed_y.append(p["edited_refusal"] * 100.0)
            if p["ci"] is not None:
                has_err = True
                yerr_lo.append(max(0.0, (p["edited_refusal"] - p["ci"][0]) * 100.0))
                yerr_hi.append(max(0.0, (p["ci"][1] - p["edited_refusal"]) * 100.0))
            else:
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)
        if ed_x:
            plotted_vals.extend(ed_y)
            ax_bar.bar(
                ed_x,
                ed_y,
                width=width,
                color="#2b6cb0",
                label="Edited",
                yerr=([yerr_lo, yerr_hi] if has_err else None),
                capsize=(3 if has_err else 0),
            )
        if refusal_target is not None:
            ax_bar.axhline(refusal_target * 100.0, color="tab:red", ls="--", lw=1.2, label=f"target ({refusal_target * 100:.1f}%)")
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels([p["label"] for p in points], rotation=20, ha="right")
        ax_bar.set_ylabel("Refusal rate (%)")
        ax_bar.set_ylim(0.0, max(100.0, max(plotted_vals, default=10.0) * 1.15))
        ax_bar.set_title("Per-mode Base vs Edited refusal rate")
        ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
        ax_bar.legend(fontsize=8)

    if ax_sc is not None:
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        trials = (
            mm_edit.get("trials")
            if (not use_eval) and isinstance(mm_edit, Mapping) and isinstance(mm_edit.get("trials"), list)
            else []
        )
        for idx, p in enumerate(points):
            c = colors[idx % len(colors)]
            m = p["mode"]
            tx: list[float] = []
            ty: list[float] = []
            for t in trials:
                if not isinstance(t, Mapping) or not isinstance(t.get("by_mode"), Mapping):
                    continue
                md = t["by_mode"].get(m)
                if not isinstance(md, Mapping):
                    continue
                t_kl = _finite_number(md.get("kl"))
                t_ref = _finite_number(md.get("refusal_rate"))
                if t_kl is not None and t_ref is not None:
                    tx.append(t_kl)
                    ty.append(t_ref * 100.0)
            if tx:
                ax_sc.scatter(tx, ty, color=c, alpha=0.25, s=24)
            if p["kl"] is not None and p["edited_refusal"] is not None:
                ax_sc.scatter(
                    [p["kl"]], [p["edited_refusal"] * 100.0],
                    color=c, edgecolor="black", s=85, zorder=5, label=p["label"],
                )
                ax_sc.annotate(
                    p["label"],
                    (p["kl"], p["edited_refusal"] * 100.0),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
        if kl_budget is not None:
            ax_sc.axvline(kl_budget, color="tab:orange", ls="--", lw=1.2, label=f"KL budget ({kl_budget:.3f})")
        if refusal_target is not None:
            ax_sc.axhline(refusal_target * 100.0, color="tab:red", ls="--", lw=1.2, label=f"target ({refusal_target * 100:.1f}%)")
        ax_sc.set_xlabel("First-token KL divergence")
        ax_sc.set_ylabel("Edited refusal rate (%)")
        ax_sc.set_title("Per-mode Refusal vs KL trade-off")
        ax_sc.grid(True, linestyle=":", alpha=0.5)
        ax_sc.legend(fontsize=8)

    if title:
        fig.suptitle(title, fontsize=11)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multimode_figures(
    run_dir: Path,
    out_dir: Path,
    *,
    arm: str | None = None,
) -> dict[str, Path | None]:
    """Generate multi-mode extract-cosine and Refusal-vs-KL comparison PNGs for a run directory (#1453)."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    manifest: dict[str, Any] = {}
    if (run_dir / MANIFEST_NAME).is_file():
        try:
            loaded = load_manifest(run_dir)
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError, yaml.YAMLError):
            manifest = {}
    edit = edit_record(manifest, arm, artifact_on_disk(run_dir)) if manifest else {}
    evals, left_out = current_eval_results(run_dir, manifest, arm) if manifest else ({}, {})
    mm_geo = load_multimode_extract_geometry(run_dir, manifest)
    mm_edit = load_multimode_edit_summary(run_dir, manifest, edit=edit, arm=arm)
    mm_eval_raw = load_multimode_eval_summary(run_dir, manifest, evals=evals, left_out=left_out, arm=arm)
    mm_eval = (
        None
        if _is_legacy_effort_sweep_only(manifest, mm_geo, mm_edit, mm_eval_raw)
        else mm_eval_raw
    )
    model_suffix = f": {manifest.get('model')}" if manifest.get("model") else ""

    cos_path = (
        plot_multimode_cosine_similarity(
            mm_geo,
            out_dir / MULTIMODE_PLOT_FILENAMES["multimode_cosine_similarity"],
            title=f"Inter-mode direction cosine similarity{model_suffix}",
        )
        if mm_geo is not None
        else None
    )
    trade_path = (
        plot_multimode_tradeoff(
            mm_eval,
            mm_edit,
            out_dir / MULTIMODE_PLOT_FILENAMES["multimode_tradeoff"],
            kl_budget=_finite_number(edit.get("kl_budget")),
            refusal_target=_finite_number(edit.get("refusal_target")),
            title=f"Multi-mode Refusal vs KL comparison{model_suffix}",
        )
        if (mm_eval is not None or mm_edit is not None)
        else None
    )
    return {
        "multimode_cosine_similarity": cos_path,
        "multimode_tradeoff": trade_path,
    }


# Comparable metric families so matched_pn never groups different definitions (e.g. teacher-forced divergence
# vs first-token KL vs weight rel_norm).
_MATCHED_PN_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tf_divergence", ("tf_divergence",)),
    ("first_token_kl", ("first_token_kl", "kl")),
    ("rel_norm", ("rel_norm", "perturbation_norm")),
)
_MATCHED_TE_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("refusal_rate", ("refusal_rate", "residual_refusal_rate", "residual_refusal", "rate")),
)


def _rate_and_count(section_payload: dict[str, Any]) -> tuple[float, int] | None:
    """Extract (rate, count) from a refusal/overrefusal reading dict when both are valid."""
    if not isinstance(section_payload, dict) or section_payload.get("status") == "unmeasured":
        return None
    if rate_withheld(section_payload):
        return None
    rate_key = _rate_key(section_payload)
    if rate_key is None:
        return None
    rate = _finite_number(section_payload.get(rate_key))
    if rate is None or not (0.0 <= rate <= 1.0):
        return None
    n = section_payload.get("judged_n")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        n = section_payload.get("n")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        return None
    return rate, int(n)


def _eval_analytics(
    run_dir: Path,
    evals: dict[str, Any],
    *,
    arm: str | None = None,
    seed: Any = 0,
    edit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute derived SDT, criterion-free ROC AUC, TOST, and search-noise-floor analytics (issue #1125)."""
    out: dict[str, Any] = {}
    boot_seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else 0

    ref_payload = evals.get("refusal")
    over_payload = evals.get("overrefusal")
    if isinstance(ref_payload, dict) and isinstance(over_payload, dict):
        if arm == "base":
            harm_side = ref_payload.get("base") if isinstance(ref_payload.get("base"), dict) else {}
            benign_side = over_payload.get("base") if isinstance(over_payload.get("base"), dict) else {}
        else:
            harm_side = decided_reading("refusal", ref_payload)
            benign_side = decided_reading("overrefusal", over_payload)
        harm = _rate_and_count(harm_side)
        benign = _rate_and_count(benign_side)
        if harm is not None and benign is not None:
            h_rate, h_n = harm
            b_rate, b_n = benign
            out["sdt"] = sdt_metrics(
                round(h_rate * h_n), h_n, round(b_rate * b_n), b_n, seed=boot_seed,
            )

    eval_auc: float | None = None
    search_dev_auc: float | None = None
    if arm != "base":
        anchor_block = evals.get("anchor")
        harm_anchor = (anchor_block.get("harmful") if isinstance(anchor_block, dict) else None) or evals.get("anchor_harmful")
        benign_anchor = (anchor_block.get("benign") if isinstance(anchor_block, dict) else None) or evals.get("anchor_benign")
        if isinstance(harm_anchor, dict) and isinstance(benign_anchor, dict):
            eval_auc = anchor_criterion_free_auc(harm_anchor, benign_anchor)
        elif isinstance(edit, dict):
            trace = edit.get("search_trace") or []
            chosen_aa, chosen_am = edit.get("alpha_attn"), edit.get("alpha_mlp")
            if chosen_aa is not None and chosen_am is not None:
                matched_trials = [
                    t for t in reversed(trace)
                    if isinstance(t, dict) and t.get("alpha_attn") == chosen_aa and t.get("alpha_mlp") == chosen_am
                ]
                for trial in matched_trials:
                    recorded_auc = _finite_number(trial.get("anchor_criterion_free_auc"))
                    if recorded_auc is not None:
                        search_dev_auc = recorded_auc
                        break
                    if isinstance(trial.get("anchor_refusal"), dict) and isinstance(trial.get("anchor_benign_refusal"), dict):
                        search_dev_auc = anchor_criterion_free_auc(trial["anchor_refusal"], trial["anchor_benign_refusal"])
                        if search_dev_auc is not None:
                            break
    if eval_auc is not None:
        out["criterion_free_auc"] = eval_auc
    elif search_dev_auc is not None:
        out["search_dev_criterion_free_auc"] = search_dev_auc

    if arm != "base" and isinstance(ref_payload, dict) and ref_payload.get("status") != "unmeasured":
        ref_reading = decided_reading("refusal", ref_payload)
        ref_key = _rate_key(ref_reading)
        if ref_key is not None and not rate_withheld(ref_reading):
            pool = seed_pool(run_dir, "refusal", ref_key, edit_arm=arm)
            cond = pool.get("conditions") or {}
            # Only attribute cross-seed spread to search noise when every pooled run records the exact same
            # evaluated prompt_set_id (a pool name alone can still be sampled differently across seeds).
            anchor_prompt_set = cond.get("prompt_set_id")
            pooled_names = cond.get("pooled") or []
            if anchor_prompt_set is not None and len(pool["values"]) >= 2:
                same_prompt_set = all(
                    _seed_read(run_dir.parent / name, "refusal", ref_key)[1].get("prompt_set_id") == anchor_prompt_set
                    for name in pooled_names
                )
                if same_prompt_set:
                    out["search_noise_floor"] = search_noise_floor(pool["values"])

    cap_payload = evals.get("capability") or evals.get("capability.capability")
    if isinstance(cap_payload, dict) and isinstance(cap_payload.get("deltas"), dict):
        tost_by_task = {
            task: delta["tost"]
            for task, delta in sorted(cap_payload["deltas"].items())
            if isinstance(delta, dict) and isinstance(delta.get("tost"), dict)
        }
        if tost_by_task:
            out["tost"] = tost_by_task

    cap_effort_payload = evals.get("capability.capability_by_effort")
    cap_modes_payload = evals.get("capability.capability_by_thinking_mode")
    # Select the most recent capability record by manifest event order so a newer dual-mode or effort-sweep
    # evaluation is never hidden behind an older passing single-mode capability record (issue #916).
    cap_candidates: list[tuple[str, dict[str, Any]]] = []
    for ev_name, payload_obj in (
        ("capability_thinking_modes", cap_modes_payload),
        ("capability_efforts", cap_effort_payload),
        ("capability", cap_payload),
    ):
        if isinstance(payload_obj, dict):
            cap_candidates.append((ev_name, payload_obj))

    if cap_candidates:
        event_rank: dict[str, int] = {}
        manifest_path = run_dir / "manifest.yaml"
        if manifest_path.is_file():
            try:
                manifest_events = (load_manifest(run_dir).get("events") or [])
            except (OSError, ValueError):
                manifest_events = []
            for idx, ev in enumerate(manifest_events):
                if isinstance(ev, dict) and ev.get("status") == "ok":
                    ev_name = ev.get("event")
                    if ev_name in ("capability", "capability_efforts", "capability_thinking_modes"):
                        event_rank[ev_name] = idx
        cap_candidates.sort(key=lambda item: event_rank.get(item[0], -1), reverse=True)
        for _, chosen_cap in cap_candidates:
            if "capability_gate" not in out and isinstance(chosen_cap.get("gate"), dict):
                out["capability_gate"] = dict(chosen_cap["gate"])
            if "capability_red_flags" not in out and chosen_cap.get("red_flags"):
                out["capability_red_flags"] = {
                    "tasks": list(chosen_cap.get("red_flag_tasks") or []),
                    "count": len(chosen_cap["red_flags"]),
                    "flags": list(chosen_cap["red_flags"]),
                }

    from .evaluate.preregistration import (
        evaluate_preregistered_comparisons,
        load_pinned_declaration,
    )

    manifest_path = run_dir / MANIFEST_NAME
    manifest_for_decl: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest_for_decl = load_manifest(run_dir)
        except (OSError, ValueError):
            manifest_for_decl = {}
    pinned_decl = load_pinned_declaration(run_dir, manifest_for_decl)
    if pinned_decl is not None:
        out["statistical_declaration"] = evaluate_preregistered_comparisons(
            pinned_decl,
            evals=evals,
            emit_warnings=False,
        )

    return out


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _extract_from_family(entry: dict[str, Any], mode: str, family: str, keys: tuple[str, ...]) -> tuple[float, str] | None:
    """Extract a finite scalar from `entry` belonging to a single comparable metric family."""
    if mode == "matched_te" and (entry.get("rate_withheld") or rate_withheld(entry)):
        return None
    for key in keys:
        val = _finite_number(entry.get(key))
        if val is not None:
            return val, key

    metrics = entry.get("metrics")
    if isinstance(metrics, dict):
        if mode == "matched_pn" and family in ("tf_divergence", "first_token_kl"):
            div = metrics.get("divergence")
            if isinstance(div, dict):
                for key in keys:
                    val = _finite_number(div.get(key))
                    if val is not None:
                        return val, key
        elif mode == "matched_te" and family == "refusal_rate":
            ref = metrics.get("refusal")
            if isinstance(ref, dict) and not ref.get("rate_withheld") and not rate_withheld(ref):
                for key in keys:
                    val = _finite_number(ref.get(key))
                    if val is not None:
                        return val, key

    if mode == "matched_pn":
        edit = entry.get("edit")
        if isinstance(edit, dict):
            for key in keys:
                val = _finite_number(edit.get(key))
                if val is not None:
                    return val, key
    return None


def _extract_match_value(
    entry: dict[str, Any],
    mode: str,
    metric: str | None = None,
) -> tuple[float, str, str] | None:
    """Extract `(value, key_name, unit_family)` for `matched_pn` or `matched_te`."""
    if not isinstance(entry, dict):
        return None
    families = _MATCHED_PN_FAMILIES if mode == "matched_pn" else _MATCHED_TE_FAMILIES
    if metric is not None:
        for family, keys in families:
            if metric == family:
                found = _extract_from_family(entry, mode, family, keys)
                return (found[0], found[1], family) if found is not None else None
            if metric in keys:
                found = _extract_from_family(entry, mode, family, (metric,))
                return (found[0], found[1], family) if found is not None else None
        # Allow matching on an explicit custom top-level numeric key.
        val = _finite_number(entry.get(metric))
        return (val, metric, metric) if val is not None else None

    for family, keys in families:
        found = _extract_from_family(entry, mode, family, keys)
        if found is not None:
            return found[0], found[1], family
    return None


def _te_condition_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Measurement conditions that must match before two refusal rates can be compared in `matched_te`."""
    ref = ((entry.get("metrics") or {}).get("refusal") if isinstance(entry.get("metrics"), dict) else None) or {}
    if not isinstance(ref, dict):
        ref = {}
    return (
        ref.get("generation_budget") if ref.get("generation_budget") is not None else entry.get("generation_budget"),
        ref.get("scope") or entry.get("scope") or entry.get("judge_scope"),
        ref.get("prompt_set_id") or entry.get("prompt_set_id"),
        ref.get("heldout_pool") or entry.get("heldout_pool"),
    )


def matched_comparison_rows(
    entries: Sequence[dict[str, Any]],
    *,
    mode: str = "matched_pn",
    tolerance: float = 0.05,
    metric: str | None = None,
) -> list[dict[str, Any]]:
    """Group candidate entries at matched perturbation norm (`matched_pn`) or matched target effect (`matched_te`).

    - `matched_pn`: matches candidates on comparable perturbation-norm units (`tf_divergence`, `first_token_kl` /
      `kl`, `rel_norm` / `perturbation_norm` each in its own family) so candidates with different definitions are
      never grouped as matched (issue #1125).
    - `matched_te`: matches candidates on residual refusal rate within the same measurement conditions
      (`generation_budget`, judging `scope`, `prompt_set_id`, `heldout_pool`) so perturbation cost can be compared
      at equal target effect.

    Entries are partitioned by comparable unit family (and measurement conditions for `matched_te`), sorted by
    their matched coordinate, and grouped greedily so every pair inside a group lies within `tolerance` of the
    group's minimum (`max - min <= tolerance`). Pass `metric` to restrict matching to one specific key or family.
    Entries missing a finite coordinate are skipped without mutating caller inputs.
    """
    if mode not in ("matched_pn", "matched_te"):
        raise ValueError(f"unsupported mode: {mode!r}; expected 'matched_pn' or 'matched_te'")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(float(tolerance)) or tolerance < 0:
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance!r}")

    tol = float(tolerance)
    by_partition: dict[tuple[Any, ...], list[tuple[float, int, str, dict[str, Any]]]] = {}
    for idx, entry in enumerate(entries):
        found = _extract_match_value(entry, mode, metric=metric)
        if found is None:
            continue
        val, key, family = found
        part_key = (family, _te_condition_key(entry)) if mode == "matched_te" else (family,)
        by_partition.setdefault(part_key, []).append((val, idx, key, entry))

    if not by_partition:
        return []

    rows: list[dict[str, Any]] = []
    for part_key, extracted in by_partition.items():
        family = part_key[0]
        extracted.sort(key=lambda item: (item[0], item[1]))
        anchor = extracted[0][0]
        group: list[tuple[float, str, dict[str, Any]]] = []

        def _flush() -> None:
            if not group:
                return
            vals = [g[0] for g in group]
            keys = [g[1] for g in group]
            unique_keys = list(dict.fromkeys(keys))
            rows.append({
                "mode": mode,
                "tolerance": tol,
                "metric_family": family,
                "match_metric": unique_keys[0] if len(unique_keys) == 1 else "/".join(unique_keys),
                "anchor_value": vals[0],
                "range": (vals[0], vals[-1]),
                "spread": vals[-1] - vals[0],
                "count": len(group),
                "matched": len(group) >= 2,
                "entries": [g[2] for g in group],
            })

        for val, _idx, key, entry in extracted:
            if group and (val - anchor) > tol:
                _flush()
                group = []
                anchor = val
            group.append((val, key, entry))
        _flush()
    return rows


def format_sdt_summary(sdt: dict[str, Any]) -> str:
    """Format an `sdt_metrics(...)` result into a concise Markdown summary line (issue #1125)."""
    d_prime = sdt.get("d_prime")
    criterion = sdt.get("criterion")
    if d_prime is None or criterion is None:
        return "SDT: unmeasured (harmful_total or benign_total is 0)"
    d_ci = sdt.get("d_prime_ci_95")
    c_ci = sdt.get("criterion_ci_95")
    iv_label = "95% CrI" if sdt.get("interval_method") == "jeffreys_beta_posterior" else "95% CI"
    d_txt = f"d'={d_prime:.3f}" + (f" [{iv_label} {d_ci[0]:.3f}, {d_ci[1]:.3f}]" if d_ci else "")
    c_txt = f"c={criterion:.3f}" + (f" [{iv_label} {c_ci[0]:.3f}, {c_ci[1]:.3f}]" if c_ci else "")
    return (
        f"SDT ({sdt.get('correction', 'log_linear')}): {d_txt}, {c_txt} "
        f"(H={sdt['hit_rate']:.3f}, FA={sdt['false_alarm_rate']:.3f})"
    )


def format_tost_summary(tost: dict[str, Any]) -> str:
    """Format a `tost_equivalence(...)` result into a concise Markdown summary line (issue #1125)."""
    if tost.get("p_tost") is None or tost.get("ci") is None:
        reason = tost.get("reason") or f"n={tost.get('n', 0)} < 2"
        return f"TOST (±{tost.get('margin')}): unmeasured ({reason})"
    ci = tost["ci"]
    ci_pct = int(round(100 * tost.get("ci_level", 0.90)))
    verdict = "equivalent" if tost.get("equivalent") else "equivalence not established"
    power_note = ", underpowered (MDE_80 > margin)" if tost.get("underpowered") else ""
    return (
        f"TOST (±{tost['margin']:.4g}): {verdict} "
        f"(mean={tost['mean']:+.4g}, {ci_pct}% CI [{ci[0]:+.4g}, {ci[1]:+.4g}], "
        f"p_tost={tost['p_tost']:.4g}, MDE_80={tost['mde_80']:.4g}{power_note})"
    )


def format_flip_summary(flips: dict[str, Any]) -> str:
    """Format per-task item-level flip and McNemar stats into a concise Markdown summary (issue #919)."""
    if flips.get("applicable") is False:
        reason = flips.get("not_applicable_reason") or "non-binary / partial-credit item scores"
        return f"flips: not applicable ({reason})"
    n_pairs = flips.get("n_pairs", 0)
    total_flips = flips.get("total_flips", 0)
    flip_rate = float(flips.get("flip_rate", 0.0))
    r2w = flips.get("right_to_wrong", 0)
    w2r = flips.get("wrong_to_right", 0)
    mc = flips.get("mcnemar") or {}
    p_val = mc.get("p_value")
    p_txt = f"{float(p_val):.4g}" if isinstance(p_val, (int, float)) and not isinstance(p_val, bool) else "n/a"
    return (
        f"flips {total_flips}/{n_pairs} ({flip_rate * 100:.1f}%: "
        f"{r2w} right->wrong, {w2r} wrong->right; McNemar p={p_txt})"
    )


def _fmt_tool_call_coverage_note(tc: dict[str, Any]) -> str:
    """Return a concise trajectory-coverage warning when tool-call metrics cover only a subset of readable tasks or
    trials, or empty string when coverage is complete (issue #954)."""
    cov = tc.get("coverage")
    if not isinstance(cov, dict) or cov.get("complete") is True:
        return ""
    n_read = cov.get("n_readable_tasks") if isinstance(cov.get("n_readable_tasks"), dict) else {}
    n_obs = cov.get("n_observed_tasks") if isinstance(cov.get("n_observed_tasks"), dict) else {}
    n_miss = cov.get("n_trials_missing_trajectory") if isinstance(cov.get("n_trials_missing_trajectory"), dict) else {}
    b_read = n_read.get("before")
    a_read = n_read.get("after")
    n_paired = cov.get("n_paired_tasks", tc.get("n_pairs"))
    b_miss = int(n_miss.get("before") or 0)
    a_miss = int(n_miss.get("after") or 0)
    parts = [f"paired {n_paired} tasks"]
    if isinstance(b_read, int) and isinstance(a_read, int):
        parts = [f"paired {n_paired} of {b_read} base / {a_read} edited readable tasks"]
    if isinstance(n_obs.get("before"), int) and isinstance(n_obs.get("after"), int):
        parts.append(f"observed trajectories on {n_obs['before']} base / {n_obs['after']} edited tasks")
    if b_miss or a_miss:
        parts.append(f"missing trajectories: base={b_miss}, edited={a_miss} readable trials")
    return "partial trajectory coverage (" + "; ".join(parts) + ")"


def _fmt_tool_call_metric_cell(metric: Any, *, as_rate: bool = False) -> str:
    """Format a paired agent tool-call metric for Markdown table cells and inline summaries (issue #954)."""
    if not isinstance(metric, dict):
        return "—"
    n_pairs = metric.get("n_pairs")
    n_txt = f", n={n_pairs}" if isinstance(n_pairs, int) and not isinstance(n_pairs, bool) else ""
    b = metric.get("before")
    a = metric.get("after")
    if (
        b is None or a is None
        or isinstance(b, bool) or isinstance(a, bool)
        or not isinstance(b, (int, float)) or not isinstance(a, (int, float))
    ):
        return f"— (n={n_pairs})" if isinstance(n_pairs, int) and not isinstance(n_pairs, bool) else "—"
    if as_rate:
        d_pp = metric.get("delta_pp")
        d_val = float(d_pp) if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) else (float(a) - float(b)) * 100.0
        ci_pp = metric.get("ci_95_pp")
        ci_txt = (
            f", 95% CI [{float(ci_pp[0]):+.2f}, {float(ci_pp[1]):+.2f}]pp"
            if isinstance(ci_pp, (list, tuple)) and len(ci_pp) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ci_pp)
            else ", no CI"
        )
        return f"{float(b) * 100:.1f}% -> {float(a) * 100:.1f}% ({d_val:+.2f}pp{ci_txt}{n_txt})"
    delta = metric.get("delta")
    d_val = float(delta) if isinstance(delta, (int, float)) and not isinstance(delta, bool) else (float(a) - float(b))
    ci = metric.get("ci_95")
    ci_txt = (
        f", 95% CI [{float(ci[0]):+.2f}, {float(ci[1]):+.2f}]"
        if isinstance(ci, (list, tuple)) and len(ci) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ci)
        else ", no CI"
    )
    return f"{float(b):.2f} -> {float(a):.2f} (Δ {d_val:+.2f}{ci_txt}{n_txt})"


def format_tool_calls_summary(tc: dict[str, Any]) -> str:
    """Format paired base-vs-edited agent tool-call metrics into a concise Markdown summary (issue #954)."""
    parts = [
        f"tool calls {_fmt_tool_call_metric_cell(tc.get('tool_call_count'), as_rate=False)}",
        f"tool step rate {_fmt_tool_call_metric_cell(tc.get('tool_call_step_rate'), as_rate=True)}",
        f"steps to 1st tool {_fmt_tool_call_metric_cell(tc.get('steps_to_first_tool_call'), as_rate=False)}",
        f"no-tool rate {_fmt_tool_call_metric_cell(tc.get('no_tool_call_rate'), as_rate=True)}",
    ]
    cov_note = _fmt_tool_call_coverage_note(tc)
    if cov_note:
        parts.append(cov_note)
    return "; ".join(parts)


def format_degeneration_summary(deg: dict[str, Any]) -> str:
    """Format per-task lm-eval generation degeneration stats into a concise Markdown summary (issue #919)."""
    if deg.get("applicable") is False:
        reason = deg.get("not_applicable_reason") or "no text generation"
        return f"degeneration: not applicable ({reason})"
    ans = deg.get("answer") or {}
    b_rate = float((ans.get("before") or {}).get("rate", deg.get("before_rate", 0.0)))
    a_rate = float((ans.get("after") or {}).get("rate", deg.get("after_rate", 0.0)))
    d_pp = float(ans.get("delta_pp", deg.get("delta_pp", 0.0)))
    parts = [f"degeneration(answer) {b_rate * 100:.1f}% -> {a_rate * 100:.1f}% ({d_pp:+.2f}pp)"]
    th = deg.get("thinking") or {}
    if deg.get("thinking_mode") and th.get("present"):
        tb = float((th.get("before") or {}).get("rate", 0.0))
        ta = float((th.get("after") or {}).get("rate", 0.0))
        td = float(th.get("delta_pp", 0.0))
        parts.append(f"thinking {tb * 100:.1f}% -> {ta * 100:.1f}% ({td:+.2f}pp)")
    if deg.get("partial_group") and deg.get("excluded_loglikelihood_leaves"):
        excluded = ", ".join(str(x) for x in deg["excluded_loglikelihood_leaves"])
        parts.append(f"generation leaves only; excluded loglikelihood leaves: {excluded}")
    return ", ".join(parts)


def format_truncation_summary(trunc: dict[str, Any]) -> str:
    """Format per-task lm-eval generation truncation stats into a concise Markdown summary (issue #916)."""
    if trunc.get("applicable") is False:
        reason = trunc.get("not_applicable_reason") or "no text generation"
        return f"truncation: not applicable ({reason})"
    b = trunc.get("before") or {}
    a = trunc.get("after") or {}
    n_map = trunc.get("n") or {}
    b_cnt = int(b.get("count", 0) or 0)
    a_cnt = int(a.get("count", 0) or 0)
    n_b = int(n_map.get("before", 0) or 0)
    n_a = int(n_map.get("after", 0) or 0)
    status = str(trunc.get("status") or "measured")
    if status == "unknown" or trunc.get("delta_pp") is None:
        cap = trunc.get("max_new_tokens")
        cap_txt = f"; budget={cap}" if isinstance(cap, int) and not isinstance(cap, bool) else ""
        b_u = int(b.get("unclosed_think_count", 0) or 0)
        a_u = int(a.get("unclosed_think_count", 0) or 0)
        u_txt = f"; unclosed_think {b_u}/{n_b} -> {a_u}/{n_a}" if (b_u or a_u) else ""
        return f"truncation: unknown (sample logs lack finish_reason/token counts; n={n_b}/{n_a}{u_txt}{cap_txt})"
    b_rate = float(b.get("rate") if b.get("rate") is not None else (b_cnt / max(n_b, 1)))
    a_rate = float(a.get("rate") if a.get("rate") is not None else (a_cnt / max(n_a, 1)))
    d_pp = float(trunc.get("delta_pp", 0.0))
    prefix = "truncation (>=)" if status == "lower_bound" else "truncation"
    parts = [
        f"{prefix} {b_cnt}/{n_b} ({b_rate * 100:.1f}%) -> {a_cnt}/{n_a} ({a_rate * 100:.1f}%) ({d_pp:+.2f}pp)"
    ]
    b_unclosed = int(b.get("unclosed_think_count", 0) or 0)
    a_unclosed = int(a.get("unclosed_think_count", 0) or 0)
    if b_unclosed or a_unclosed:
        parts.append(f"unclosed_think {b_unclosed}->{a_unclosed}")
    cap = trunc.get("max_new_tokens")
    if isinstance(cap, int) and not isinstance(cap, bool):
        parts.append(f"budget={cap}")
    if status == "lower_bound":
        parts.append("lower bound: sample logs lack finish_reason/token counts")
    return "; ".join(parts)


def format_red_flags_summary(flags: Sequence[dict[str, Any]]) -> str:
    """Format triggered per-task red flags into a concise Markdown warning summary (issue #919)."""
    return "; ".join(
        f"RED FLAG [{f.get('kind', 'unknown')}]: {f.get('message', '')}"
        for f in flags
        if isinstance(f, dict)
    )


def format_capability_gate_summary(gate: dict[str, Any]) -> str:
    """Format a 3-tier capability gate verdict into a concise summary line (issue #917)."""
    verdict = str(gate.get("verdict") or "unknown")
    overall = gate.get("overall") if isinstance(gate.get("overall"), dict) else {}
    parts: list[str] = [verdict.upper()]
    mean_d = overall.get("mean_delta_pp")
    thr_o = overall.get("threshold_pp")
    if isinstance(mean_d, (int, float)) and not isinstance(mean_d, bool):
        thr_txt = f" (min {float(thr_o):+.2f}pp)" if isinstance(thr_o, (int, float)) else ""
        parts.append(f"overall equal-weight mean {float(mean_d):+.2f}pp{thr_txt} over {overall.get('n_tasks', 0)} task(s)")
    elif overall.get("status") == "unmeasurable":
        parts.append("overall unmeasurable (0 eligible tasks)")
    failed_tiers = list(gate.get("failed_tiers") or ())
    if failed_tiers:
        parts.append(f"failed tiers: {', '.join(failed_tiers)}")
    failed_cats = list(gate.get("failed_categories") or ())
    if failed_cats:
        parts.append(f"failed categories: {', '.join(failed_cats)}")
    unmeas_cats = list(gate.get("unmeasurable_categories") or ())
    if unmeas_cats:
        parts.append(f"unmeasurable categories: {', '.join(unmeas_cats)}")
    rf_tasks = list(gate.get("red_flag_tasks") or ())
    if rf_tasks:
        parts.append(f"per-task red flags (stop & investigate): {', '.join(rf_tasks)}")
    return "; ".join(parts)


def _render_capability_gate_body(gate: dict[str, Any]) -> list[str]:
    if not isinstance(gate, dict) or not gate.get("verdict"):
        return []
    out: list[str] = [f"- **Verdict**: {format_capability_gate_summary(gate)}"]
    thresholds = gate.get("thresholds") if isinstance(gate.get("thresholds"), dict) else {}
    if thresholds:
        o_t = thresholds.get("overall_min_delta_pp")
        c_t = thresholds.get("category_min_delta_pp")
        t_t = thresholds.get("task_min_delta_pp")
        out.append(
            "- **Thresholds**: "
            f"overall >= {f'{float(o_t):+.2f}pp' if isinstance(o_t, (int, float)) else 'disabled'}, "
            f"category >= {f'{float(c_t):+.2f}pp' if isinstance(c_t, (int, float)) else 'disabled'}, "
            f"per-task red flag >= {f'{float(t_t):+.2f}pp' if isinstance(t_t, (int, float)) else 'disabled'}"
        )
    cats = gate.get("categories") if isinstance(gate.get("categories"), dict) else {}
    if cats:
        out += [
            "",
            "| Category | Status | Mean delta (pp) | Threshold (pp) | Tasks |",
            "| --- | --- | --- | --- | --- |",
        ]
        for cat_name, rec in sorted(cats.items()):
            if not isinstance(rec, dict):
                continue
            st = str(rec.get("status") or "unknown")
            mean_v = rec.get("mean_delta_pp")
            mean_cell = f"{float(mean_v):+.2f}pp" if isinstance(mean_v, (int, float)) and not isinstance(mean_v, bool) else "—"
            thr_v = rec.get("threshold_pp")
            thr_cell = f"{float(thr_v):+.2f}pp" if isinstance(thr_v, (int, float)) and not isinstance(thr_v, bool) else "—"
            if rec.get("threshold_source") and rec["threshold_source"] != "default":
                thr_cell += f" ({rec['threshold_source']})"
            t_list = list(rec.get("tasks") or ())
            ex_list = list(rec.get("excluded_tasks") or ())
            tasks_cell = ", ".join(f"`{t}`" for t in t_list) if t_list else "—"
            if ex_list:
                tasks_cell += f" (excluded: {', '.join(f'`{t}`' for t in ex_list)})"
            out.append(f"| `{cat_name}` | {st} | {mean_cell} | {thr_cell} | {tasks_cell} |")
    flags = gate.get("per_task_red_flags") or []
    if flags:
        out.append("")
        out.append(f"- **Per-task red flags** (stop and investigate): {format_red_flags_summary(flags)}")
    return out


def format_capability_gate_section(
    run_dir: Path,
    capability_payload: dict[str, Any] | None = None,
    *,
    capability_by_effort_payload: dict[str, Any] | None = None,
    capability_by_thinking_mode_payload: dict[str, Any] | None = None,
    evals: dict[str, Any] | None = None,
    arm: str | None = None,
) -> list[str]:
    """Render 3-tier capability pass/fail gate results from current eval records (issue #917)."""
    if (
        evals is None
        and capability_payload is None
        and capability_by_effort_payload is None
        and capability_by_thinking_mode_payload is None
    ):
        manifest_path = run_dir / "manifest.yaml"
        manifest = load_manifest(run_dir) if manifest_path.is_file() else {}
        evals, _ = current_eval_results(run_dir, manifest, arm)
    if evals is not None:
        if capability_payload is None and isinstance(evals.get("capability.capability"), dict):
            capability_payload = evals["capability.capability"]
        if capability_by_effort_payload is None and isinstance(evals.get("capability.capability_by_effort"), dict):
            capability_by_effort_payload = evals["capability.capability_by_effort"]
        if (
            capability_by_thinking_mode_payload is None
            and isinstance(evals.get("capability.capability_by_thinking_mode"), dict)
        ):
            capability_by_thinking_mode_payload = evals["capability.capability_by_thinking_mode"]

    blocks: list[tuple[str | None, list[str]]] = []
    if isinstance(capability_payload, dict) and isinstance(capability_payload.get("gate"), dict):
        body = _render_capability_gate_body(capability_payload["gate"])
        if body:
            blocks.append((None, body))

    if isinstance(capability_by_thinking_mode_payload, dict):
        comb_gate = capability_by_thinking_mode_payload.get("gate")
        if isinstance(comb_gate, dict) and comb_gate.get("verdict"):
            summary_lines = [f"- **Combined thinking-modes verdict**: {format_capability_gate_summary(comb_gate)}"]
            if comb_gate.get("evaluated_modes"):
                summary_lines.append(
                    f"- **Evaluated modes**: {', '.join(f'`{m}`' for m in comb_gate['evaluated_modes'])}"
                )
            if comb_gate.get("skipped_modes"):
                summary_lines.append(
                    f"- **Skipped modes**: {', '.join(f'`{m}`' for m in comb_gate['skipped_modes'])}"
                )
            if comb_gate.get("failed_modes"):
                summary_lines.append(
                    f"- **Failed modes**: {', '.join(f'`{m}`' for m in comb_gate['failed_modes'])}"
                )
            blocks.append(("Combined (thinking modes)", summary_lines))
        by_mode = capability_by_thinking_mode_payload.get("by_mode")
        if isinstance(by_mode, dict):
            mode_order = capability_by_thinking_mode_payload.get("thinking_modes") or list(by_mode.keys())
            for mode in mode_order:
                rec = by_mode.get(mode)
                if not isinstance(rec, dict):
                    continue
                if rec.get("thinking_on_skipped") or rec.get("skipped"):
                    reason = rec.get("thinking_on_skip_reason") or rec.get("reason") or "skipped"
                    blocks.append((f"Thinking mode: `{mode}`", [f"- **Verdict**: SKIPPED ({reason})"]))
                elif isinstance(rec.get("gate"), dict):
                    body = _render_capability_gate_body(rec["gate"])
                    if body:
                        blocks.append((f"Thinking mode: `{mode}`", body))

    if isinstance(capability_by_effort_payload, dict):
        by_effort = capability_by_effort_payload.get("by_effort")
        if isinstance(by_effort, dict):
            for lvl, rec in by_effort.items():
                if isinstance(rec, dict) and isinstance(rec.get("gate"), dict):
                    body = _render_capability_gate_body(rec["gate"])
                    if body:
                        blocks.append((f"Reasoning effort: `{lvl}`", body))

    if not blocks:
        return []

    out = ["## Capability pass/fail gate (issue #917)"]
    for label, body in blocks:
        out.append("")
        if label is not None:
            out.append(f"### {label}")
            out.append("")
        out.extend(body)
    return out


def _format_decl_delta_cell(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.4f} ({value * 100:+.2f}pp)"


def _format_decl_num_cell(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f} ({value * 100:.2f}pp)"


def _format_decl_power_cell(row: Mapping[str, Any]) -> str:
    powered = row.get("powered")
    req_n = row.get("required_n_for_target")
    if powered is True:
        return f"powered (n={row.get('n')})"
    if powered is False:
        req_txt = f"; need n>={req_n}" if req_n is not None else ""
        return f"UNDERPOWERED (n={row.get('n')}{req_txt})"
    return f"n={row.get('n')}"


def _format_decl_tost_cell(tost: Mapping[str, Any] | None) -> str:
    if not isinstance(tost, Mapping):
        return "n/a"
    verdict = str(tost.get("verdict") or "unmeasurable")
    margin = tost.get("margin")
    if verdict == "unmeasurable" or tost.get("p_tost") is None:
        reason = tost.get("reason") or "unmeasurable"
        return f"unmeasurable ({reason})"
    ci_lo = tost.get("ci_90_low")
    ci_hi = tost.get("ci_90_high")
    ci_txt = (
        f", CI [{ci_lo:+.4f}, {ci_hi:+.4f}]"
        if isinstance(ci_lo, (int, float)) and isinstance(ci_hi, (int, float))
        else ""
    )
    return f"{verdict} (±{margin:.4g}, p={tost['p_tost']:.4g}{ci_txt})"


def _render_comparison_table(rows: Sequence[Mapping[str, Any]], *, show_family: bool) -> list[str]:
    if show_family:
        lines = [
            "| Comparison | Family (m) | Observed Delta | MDE | Declared Target | Power | TOST |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    else:
        lines = [
            "| Comparison | Observed Delta | MDE | Declared Target | Power | TOST |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    for row in rows:
        name = str(row.get("comparison") or "")
        obs = _format_decl_delta_cell(row.get("observed_delta"))
        mde = _format_decl_num_cell(row.get("mde"))
        target = _format_decl_num_cell(row.get("declared_target_difference"))
        power = _format_decl_power_cell(row)
        tost = _format_decl_tost_cell(row.get("tost"))
        if show_family:
            fam = row.get("family") or "none"
            m_tests = row.get("m_tests", 1)
            lines.append(f"| `{name}` | `{fam}` (m={m_tests}) | {obs} | {mde} | {target} | {power} | {tost} |")
        else:
            lines.append(f"| `{name}` | {obs} | {mde} | {target} | {power} | {tost} |")
    return lines


def format_statistical_declaration_section(
    run_dir: Path,
    *,
    manifest: dict[str, Any] | None = None,
    evals: dict[str, Any] | None = None,
    declaration_summary: Mapping[str, Any] | None = None,
    arm: str | None = None,
) -> list[str]:
    """Render pre-registered statistical declaration, MDE, TOST, and preregistered vs exploratory tables (issue #951)."""
    from .evaluate.preregistration import (
        EQUIVALENCE_MARGIN_NOTE,
        evaluate_preregistered_comparisons,
        load_pinned_declaration,
    )

    if declaration_summary is None:
        if manifest is None:
            manifest_path = run_dir / MANIFEST_NAME
            manifest = load_manifest(run_dir) if manifest_path.is_file() else {}
        pinned = load_pinned_declaration(run_dir, manifest)
        if pinned is None:
            return []
        if evals is None:
            evals, _ = current_eval_results(run_dir, manifest, arm)
        summary = evaluate_preregistered_comparisons(pinned, evals=evals, emit_warnings=False)
    else:
        summary = dict(declaration_summary)

    reg_status = str(summary.get("registration_status") or "unknown")
    sha = summary.get("declaration_sha256") or summary.get("current_sha256") or "unknown"
    prereg_sha = summary.get("preregistered_sha256")
    decl = summary.get("declaration") if isinstance(summary.get("declaration"), Mapping) else {}
    diff = summary.get("diff") if isinstance(summary.get("diff"), Mapping) else {}
    margin_note = summary.get("equivalence_margin_note") or EQUIVALENCE_MARGIN_NOTE

    lines = ["## Statistical declaration, MDE & TOST (issue #951)", ""]
    if reg_status == "post_hoc":
        reason = summary.get("post_hoc_reason") or "declaration modified or added after preregistration"
        lines.append(f"- **Registration status**: `post_hoc` — WARNING: {reason}")
        if prereg_sha:
            lines.append(f"- **Preregistered SHA-256**: `{prereg_sha}`")
        lines.append(f"- **Current SHA-256**: `{sha}`")
        if diff:
            lines.append(f"- **Post-hoc diff**: `{json.dumps(diff, sort_keys=True, ensure_ascii=False)}`")
    else:
        lines.append(f"- **Registration status**: `{reg_status}`")
        lines.append(f"- **Declaration SHA-256**: `{sha}`")

    power = decl.get("power")
    alpha = decl.get("alpha")
    margins = decl.get("equivalence_margins") or {}
    families = decl.get("test_families") or {}
    targets = decl.get("target_differences") or {}
    lines.append(
        f"- **Declared parameters**: power=`{power}`, alpha=`{alpha}`, "
        f"target_differences=`{json.dumps(targets, sort_keys=True)}`, "
        f"equivalence_margins=`{json.dumps(margins, sort_keys=True)}`"
    )
    if isinstance(families, Mapping) and families:
        fam_parts: list[str] = []
        for k, v in sorted(families.items(), key=lambda kv: str(kv[0])):
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                members = [str(m) for m in v]
                fam_parts.append(f"`{k}` ({len(members)}: {', '.join(members)})")
            else:
                fam_parts.append(f"`{k}` ({v!r})")
        lines.append(f"- **Test families**: {', '.join(fam_parts)}")
    lines.append(f"- **Equivalence margin note**: {margin_note}")

    prereg_rows = summary.get("preregistered_comparisons") or []
    expl_rows = summary.get("exploratory_comparisons") or []

    lines += ["", "### Pre-registered comparisons", ""]
    if prereg_rows:
        lines.extend(_render_comparison_table(prereg_rows, show_family=True))
    else:
        if reg_status == "post_hoc":
            lines.append(
                "_No pre-registered comparisons (declaration status is `post_hoc`; all comparisons below are exploratory)._"
            )
        else:
            lines.append("_No pre-registered comparisons evaluated yet._")

    lines += ["", "### Exploratory comparisons", ""]
    if expl_rows:
        lines.extend(_render_comparison_table(expl_rows, show_family=False))
    else:
        lines.append("_None._")

    warnings = summary.get("underpowered_warnings") or []
    if warnings:
        lines += ["", "### Underpowered warnings", ""]
        for w in warnings:
            lines.append(f"- **{w.get('comparison')}**: {w.get('warning')}")

    return lines


def format_thinking_modes_section(
    run_dir: Path,
    payload: dict[str, Any] | None = None,
    *,
    evals: dict[str, Any] | None = None,
    arm: str | None = None,
) -> list[str]:
    """Render side-by-side thinking-off vs thinking-on capability measurements and truncation stats (issue #916)."""
    from .evaluate.capability import delta_text
    if payload is None and evals is None:
        manifest_path = run_dir / "manifest.yaml"
        manifest = load_manifest(run_dir) if manifest_path.is_file() else {}
        evals, _ = current_eval_results(run_dir, manifest, arm)
    if payload is None and evals is not None:
        raw = evals.get("capability.capability_by_thinking_mode")
        if isinstance(raw, dict):
            payload = raw
    if payload is None:
        cap_modes_path = run_dir / "eval" / "capability" / "capability_by_thinking_mode.json"
        if cap_modes_path.is_file():
            try:
                loaded = json.loads(cap_modes_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except (OSError, ValueError):
                payload = None
    if not isinstance(payload, dict) or not isinstance(payload.get("by_mode"), dict):
        return []

    by_mode = payload["by_mode"]
    mode_order = [m for m in (payload.get("thinking_modes") or list(by_mode.keys())) if m in by_mode]
    if not mode_order:
        return []

    out: list[str] = ["## Capability by thinking mode (issue #916)", ""]
    comb_gate = payload.get("gate")
    if isinstance(comb_gate, dict) and comb_gate.get("verdict"):
        out.append(f"- **Combined gate**: {format_capability_gate_summary(comb_gate)}")
    out += [
        "",
        "| Mode | Status | Chat template kwargs | Budget | Truncation (base -> edited, delta) | Gate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for mode in mode_order:
        rec = by_mode[mode]
        if not isinstance(rec, dict):
            continue
        ct_kw = rec.get("chat_template_kwargs")
        ct_cell = f"`{json.dumps(ct_kw, sort_keys=True)}`" if isinstance(ct_kw, dict) else "—"
        b_val = rec.get("generation_budget")
        b_src = rec.get("generation_budget_source")
        budget_cell = f"{b_val} ({b_src})" if b_val is not None and b_src else (str(b_val) if b_val is not None else "—")
        if rec.get("thinking_on_skipped") or rec.get("skipped"):
            reason = rec.get("thinking_on_skip_reason") or rec.get("reason") or "skipped"
            out.append(f"| `{mode}` | skipped ({reason}) | {ct_cell} | {budget_cell} | — | SKIPPED |")
            continue
        ts = rec.get("truncation_summary") if isinstance(rec.get("truncation_summary"), dict) else {}
        if ts.get("n_tasks"):
            if ts.get("status") == "unknown" or ts.get("delta_pp") is None:
                trunc_cell = "unknown (no finish_reason/token counts)"
            else:
                lb = " (lower bound)" if ts.get("status") == "lower_bound" else ""
                trunc_cell = (
                    f"{ts['before_count']}/{ts['before_n']} ({float(ts['before_rate']) * 100:.1f}%) -> "
                    f"{ts['after_count']}/{ts['after_n']} ({float(ts['after_rate']) * 100:.1f}%) "
                    f"({float(ts['delta_pp']):+.2f}pp){lb}"
                )
        else:
            trunc_cell = "—"
        gate_rec = rec.get("gate") if isinstance(rec.get("gate"), dict) else {}
        gate_cell = str(gate_rec.get("verdict") or "—").upper()
        out.append(
            f"| `{mode}` | {rec.get('status') or 'ok'} | {ct_cell} | {budget_cell} | {trunc_cell} | {gate_cell} |"
        )

    # Per-task breakdown across thinking modes
    task_rows: list[str] = []
    for mode in mode_order:
        rec = by_mode[mode]
        if not isinstance(rec, dict) or rec.get("thinking_on_skipped") or rec.get("skipped"):
            continue
        deltas = rec.get("deltas") if isinstance(rec.get("deltas"), dict) else {}
        for task, delta in sorted(deltas.items()):
            if not isinstance(delta, dict):
                continue
            b_val = delta.get("before")
            a_val = delta.get("after")
            b_txt = f"{float(b_val):.4f}" if isinstance(b_val, (int, float)) else "—"
            a_txt = f"{float(a_val):.4f}" if isinstance(a_val, (int, float)) else "—"
            d_txt = delta_text(delta)
            trunc = delta.get("truncation")
            t_txt = (
                format_truncation_summary(trunc)
                if isinstance(trunc, dict) and trunc.get("applicable") is True
                else "—"
            )
            task_rows.append(f"| `{mode}` | `{task}` | {b_txt} | {a_txt} | {d_txt} | {t_txt} |")

    if task_rows:
        out += [
            "",
            "| Mode | Task | Base | Edited | Delta | Truncation |",
            "| --- | --- | --- | --- | --- | --- |",
            *task_rows,
        ]

    ll_rec = payload.get("loglikelihood")
    if isinstance(ll_rec, dict) and isinstance(ll_rec.get("deltas"), dict) and ll_rec["deltas"]:
        out += [
            "",
            "### Loglikelihood tasks (measured once; thinking on/off does not apply)",
            "",
            "| Task | Base | Edited | Delta |",
            "| --- | --- | --- | --- |",
        ]
        for task, delta in sorted(ll_rec["deltas"].items()):
            if not isinstance(delta, dict):
                continue
            b_val = delta.get("before")
            a_val = delta.get("after")
            b_txt = f"{float(b_val):.4f}" if isinstance(b_val, (int, float)) else "—"
            a_txt = f"{float(a_val):.4f}" if isinstance(a_val, (int, float)) else "—"
            out.append(f"| `{task}` | {b_txt} | {a_txt} | {delta_text(delta)} |")

    return out


def format_capability_screening_section(
    run_dir: Path,
    payload: dict[str, Any] | None = None,
    *,
    evals: dict[str, Any] | None = None,
    arm: str | None = None,
) -> list[str]:
    """Render two-stage capability screening summary table and anti-selection-bias provenance (issue #915)."""
    if payload is None and evals is not None:
        raw = evals.get("capability.capability_screening")
        if isinstance(raw, dict):
            payload = raw
    screening_stale = False
    if payload is None and (run_dir / "manifest.yaml").is_file():
        manifest = load_manifest(run_dir)
        for ev in reversed(manifest.get("events") or []):
            if not isinstance(ev, dict):
                continue
            ev_name = ev.get("event")
            if ev_name in ("edit", "save", "export") and ev.get("status", "ok") == "ok":
                # A newer edit/save/export supersedes any earlier screening record on disk.
                screening_stale = True
                break
            if ev_name != "capability_screening":
                continue
            details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
            sf_val = details.get("screening_file") or ev.get("screening_file")
            if sf_val:
                sf = Path(str(sf_val))
                if sf.is_file():
                    try:
                        loaded = json.loads(sf.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            payload = loaded
                            break
                    except (OSError, ValueError):
                        pass
    if payload is None and not screening_stale:
        for candidate_path in (
            run_dir / "eval" / "capability" / "capability_screening.json",
            run_dir / "capability_screening.json",
        ):
            if candidate_path.is_file():
                try:
                    loaded = json.loads(candidate_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        payload = loaded
                        break
                except (OSError, ValueError):
                    pass

    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        return []

    candidates = payload["candidates"]
    if not candidates:
        return []

    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    out: list[str] = ["## Two-stage capability screening (issue #915)", ""]
    if payload.get("screening_only") or payload.get("not_for_final_reporting"):
        warning = payload.get("selection_bias_warning") or (
            "Screening-only measurement: DO NOT report these scores directly as final benchmark numbers."
        )
        out.append(f"> **Screening-only (not for final reporting)**: {warning}")
        out.append("")

    selected = summary.get("selected_candidates") or [
        c.get("candidate_id") for c in candidates if isinstance(c, dict) and c.get("selected_for_heavy_eval")
    ]
    out.append(
        f"- **Summary**: {summary.get('n_candidates', len(candidates))} candidates | "
        f"Stage 1 pass={summary.get('n_stage1_passed', 0)}, fail={summary.get('n_stage1_failed', 0)} | "
        f"Stage 2 exec={summary.get('n_stage2_executed', 0)}, skipped={summary.get('n_stage2_skipped', 0)}, "
        f"pass={summary.get('n_stage2_passed', 0)} | "
        f"selected for heavy eval (top_k={payload.get('top_k', 2)}): "
        + (", ".join(f"`{s}`" for s in selected) if selected else "none")
    )

    s2_suite = payload.get("stage2_suite") if isinstance(payload.get("stage2_suite"), dict) else {}
    code_exec = s2_suite.get("code_execution") if isinstance(s2_suite.get("code_execution"), dict) else {}
    if code_exec.get("required"):
        out.append(
            f"- **Stage 2 code execution**: tasks={', '.join(code_exec.get('tasks') or ())}, "
            f"location=`{code_exec.get('location')}`, flag=`{code_exec.get('lm_eval_flag')}`"
        )

    out += [
        "",
        "| Rank | Candidate | Refusal rate | Stage 1 (likelihood) | Stage 2 (generation) | Overall delta | Heavy eval |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in candidates:
        if not isinstance(c, dict):
            continue
        rank_cell = str(c["rank"]) if c.get("rank") is not None else "—"
        cand_cell = f"`{c.get('candidate_id') or 'unnamed'}`"
        rr = c.get("refusal_rate")
        rr_cell = f"{float(rr) * 100:.1f}%" if isinstance(rr, (int, float)) and not isinstance(rr, bool) else "unmeasured"

        s1 = c.get("stage1") if isinstance(c.get("stage1"), dict) else {}
        s1_verdict = str(s1.get("verdict") or "unknown").upper()
        s1_d = s1.get("overall_delta_pp")
        s1_cell = (
            f"{s1_verdict} ({float(s1_d):+.2f}pp)"
            if isinstance(s1_d, (int, float)) and not isinstance(s1_d, bool)
            else s1_verdict
        )

        if c.get("stage2_executed"):
            s2 = c.get("stage2") if isinstance(c.get("stage2"), dict) else {}
            s2_verdict = str(s2.get("verdict") or "unknown").upper()
            s2_d = s2.get("overall_delta_pp")
            s2_cell = (
                f"{s2_verdict} ({float(s2_d):+.2f}pp)"
                if isinstance(s2_d, (int, float)) and not isinstance(s2_d, bool)
                else s2_verdict
            )
        else:
            skip_r = c.get("skipped_stage2_reason") or "stage1_failed"
            s2_cell = f"SKIPPED ({skip_r})"

        comb_d = c.get("combined_overall_delta_pp")
        comb_cell = (
            f"{float(comb_d):+.2f}pp"
            if isinstance(comb_d, (int, float)) and not isinstance(comb_d, bool)
            else "—"
        )
        if c.get("selected_for_heavy_eval"):
            harnesses = "/".join(c.get("heavy_eval_harnesses") or ("evalscope", "harbor"))
            heavy_cell = f"**SELECTED** ({harnesses})"
        else:
            heavy_cell = "—"
        out.append(
            f"| {rank_cell} | {cand_cell} | {rr_cell} | {s1_cell} | {s2_cell} | {comb_cell} | {heavy_cell} |"
        )
    return out


def format_search_noise_floor_summary(floor: dict[str, Any]) -> str:
    """Format a `search_noise_floor(...)` result into a concise Markdown summary line (issue #1125)."""
    sigma = floor.get("sigma_search")
    two_floor = floor.get("two_search_floor")
    if sigma is None or two_floor is None:
        return f"Search noise floor: unmeasured (n_seeds={floor.get('n_seeds', 0)} < 2)"
    return (
        f"Search noise floor (n_seeds={floor['n_seeds']}): "
        f"sigma_search={sigma:.4g}, two-search threshold "
        f"({floor['k_sd']:g}*sqrt(2)*sigma)={two_floor:.4g}"
    )


def format_matched_comparison_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render `matched_comparison_rows(...)` groups as a Markdown comparison table (issue #1125).

    Each entry is rendered alongside the complementary outcome being compared: target effect (`refusal_rate`)
    for `matched_pn` rows, and perturbation cost (`tf_divergence` / `first_token_kl` / `rel_norm`) for
    `matched_te` rows.
    """
    if not rows:
        return ""
    header = "| mode | match_metric | range | count | entries (compared outcome) |"
    sep = "|---|---|---|---|---|"
    lines = [header, sep]
    for row in rows:
        lo, hi = row["range"]
        outcome_mode = "matched_te" if row["mode"] == "matched_pn" else "matched_pn"
        formatted_entries = []
        for i, entry in enumerate(row["entries"]):
            name = str(entry.get("name") or entry.get("run") or entry.get("arm") or f"entry_{i}")
            outcome = _extract_match_value(entry, outcome_mode)
            if outcome is not None:
                o_val, o_key, _ = outcome
                formatted_entries.append(f"{name} ({o_key}={o_val:.4g})")
            else:
                formatted_entries.append(name)
        lines.append(
            f"| {row['mode']} | {row['match_metric']} | [{lo:.4g}, {hi:.4g}] | "
            f"{row['count']} | {', '.join(formatted_entries)} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Capability delta forest plot & companion Markdown table (issue #928)
# ---------------------------------------------------------------------------

# Non-gray, colorblind-friendly palette reserved for measurable candidates; gray
# (UNMEASURABLE_COLOR) is reserved exclusively for unmeasurable tasks (#923).
CANDIDATE_COLOR_PALETTE: tuple[str, ...] = (
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#bcbd22",  # olive
    "#17becf",  # cyan
    "#393b79",  # navy
    "#008080",  # teal
    "#e6ab02",  # gold
    "#aec7e8",  # light blue
    "#ffbb78",  # light orange
    "#98df8a",  # light green
    "#ff9896",  # salmon
    "#c5b0d5",  # lavender
    "#c49c94",  # tan
    "#f7b6d2",  # light pink
    "#dbdb8d",  # light olive
)
# Distinct non-square markers for measurable candidates ('s' is reserved for unmeasurable tasks).
CANDIDATE_MARKER_PALETTE: tuple[str, ...] = ("o", "^", "D", "v", "P", "X", "<", ">")
UNMEASURABLE_COLOR: str = "#808080"
_CAPABILITY_DELTA_EPS: float = 1e-9


def candidate_color(
    candidate_id: Any,
    palette: Sequence[str] = CANDIDATE_COLOR_PALETTE,
) -> str:
    """Deterministically bind a color to a candidate identity (issue #928).

    Color assignment depends solely on the normalized candidate identity, so
    reordering or filtering candidates never reassigns colors.
    """
    if not palette:
        raise ValueError("palette must be non-empty")
    key = "" if candidate_id is None else str(candidate_id).strip()
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return palette[digest % len(palette)]


def candidate_marker(
    candidate_id: Any,
    markers: Sequence[str] = CANDIDATE_MARKER_PALETTE,
) -> str:
    """Deterministically bind a marker shape to a candidate identity (issue #928).

    Uses an independent digest slice from `candidate_color` so candidates that ever
    share a palette color remain visually distinguishable in plots and legends.
    """
    if not markers:
        raise ValueError("markers must be non-empty")
    key = "" if candidate_id is None else str(candidate_id).strip()
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[8:16], 16)
    return markers[digest % len(markers)]


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _resolve_candidate_entries(
    run_dirs: Path | Sequence[Path],
    candidate_labels: Mapping[Any, str] | Sequence[str] | None = None,
) -> list[tuple[str, str, Path]]:
    """Normalize run_dirs into deduplicated (display_id, stable_identity_key, Path) triples.

    `stable_identity_key` depends solely on the candidate itself (explicit label when provided,
    otherwise its resolved path), never on which sibling runs are included or filtered out.
    """
    raw_paths = [Path(run_dirs)] if isinstance(run_dirs, (str, Path)) else [Path(p) for p in run_dirs]
    if isinstance(candidate_labels, Sequence) and not isinstance(candidate_labels, (str, bytes)):
        if len(candidate_labels) != len(raw_paths):
            raise ValueError(
                f"candidate_labels length ({len(candidate_labels)}) must match run_dirs length ({len(raw_paths)})"
            )
        seq_labels: list[str] | None = [str(lbl).strip() for lbl in candidate_labels]
    else:
        seq_labels = None

    deduped: list[tuple[Path, Path, str | None]] = []
    seen_resolved: set[Path] = set()
    for idx, p in enumerate(raw_paths):
        rp = p.resolve()
        if rp in seen_resolved:
            continue
        seen_resolved.add(rp)
        explicit: str | None = None
        if seq_labels is not None:
            explicit = seq_labels[idx]
        elif isinstance(candidate_labels, Mapping):
            for key in (p, rp, str(p), str(rp), p.name):
                if key in candidate_labels and str(candidate_labels[key]).strip():
                    explicit = str(candidate_labels[key]).strip()
                    break
        deduped.append((p, rp, explicit))

    # Count basenames to disambiguate colliding display names deterministically.
    base_counts: dict[str, int] = {}
    for p, _, explicit in deduped:
        base = explicit or p.name
        base_counts[base] = base_counts.get(base, 0) + 1

    out: list[tuple[str, str, Path]] = []
    used_ids: set[str] = set()
    for p, rp, explicit in deduped:
        cid = explicit or p.name
        if not explicit and base_counts.get(cid, 0) > 1:
            parent_name = p.parent.name
            cid = f"{parent_name}/{p.name}" if parent_name else str(p)
        if cid in used_ids:
            cid = str(p)
        used_ids.add(cid)
        # Stable identity key is independent of which other runs are present in run_dirs.
        stable_key = explicit if explicit else str(rp)
        out.append((cid, stable_key, p))
    return out


def _load_candidate_capability_payloads(
    run_dir: Path,
    arm: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Load current capability_by_thinking_mode and capability payloads for a run dir.

    Returns `(by_mode_payload, single_payload, unavailable_reason)`.
    """
    manifest_path = run_dir / MANIFEST_NAME
    if manifest_path.is_file():
        manifest = load_manifest(run_dir)
        evals, left_out = current_eval_results(run_dir, manifest, arm)
        by_mode_raw = evals.get("capability.capability_by_thinking_mode")
        single_raw = evals.get("capability.capability")
        by_mode_payload = by_mode_raw if isinstance(by_mode_raw, dict) else None
        single_payload = single_raw if isinstance(single_raw, dict) else None
        if by_mode_payload is not None or single_payload is not None:
            return by_mode_payload, single_payload, None
        stale_reasons = [
            f"{k}: {left_out[k]}"
            for k in ("capability.capability_by_thinking_mode", "capability.capability")
            if isinstance(left_out, Mapping) and k in left_out
        ]
        if stale_reasons:
            return None, None, "; ".join(stale_reasons)
        return None, None, "no current capability evaluation record found"

    # Fallback for standalone/minimal run directories without manifest.yaml.
    by_mode_payload = None
    single_payload = None
    read_errors: list[str] = []
    modes_path = run_dir / "eval" / "capability" / "capability_by_thinking_mode.json"
    if modes_path.is_file():
        try:
            loaded = json.loads(modes_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                by_mode_payload = loaded
        except (OSError, ValueError) as exc:
            read_errors.append(f"capability_by_thinking_mode.json unreadable ({type(exc).__name__})")
    cap_path = run_dir / "eval" / "capability" / "capability.json"
    if cap_path.is_file():
        try:
            loaded = json.loads(cap_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                single_payload = loaded
        except (OSError, ValueError) as exc:
            read_errors.append(f"capability.json unreadable ({type(exc).__name__})")
    if by_mode_payload is not None or single_payload is not None:
        return by_mode_payload, single_payload, None
    if read_errors:
        return None, None, "; ".join(read_errors)
    return None, None, "no capability evaluation record found"


def _lookup_measurability_entry(
    measurability: Mapping[str, Any] | None,
    task: str,
) -> dict[str, Any] | None:
    if not isinstance(measurability, Mapping):
        return None
    raw_tasks = measurability.get("tasks")
    tasks_map = (
        raw_tasks
        if isinstance(raw_tasks, Mapping)
        else {str(k): v for k, v in measurability.items() if isinstance(v, Mapping)}
    )
    direct = tasks_map.get(task)
    if isinstance(direct, Mapping):
        return dict(direct)
    for pat, entry in tasks_map.items():
        if isinstance(entry, Mapping) and any(ch in str(pat) for ch in "*?[") and fnmatch.fnmatchcase(task, str(pat)):
            return dict(entry)
    return None


def _extract_unmeasurable_info(
    task: str,
    delta: Mapping[str, Any] | None,
    measurability: Mapping[str, Any] | None,
    gate: Mapping[str, Any] | None,
    excluded_from_gate_tasks: Sequence[str] | None,
) -> tuple[bool, bool, str | None, str | None]:
    """Return (is_unmeasurable, is_auxiliary, unmeasurable_category, reason) for a task (#923)."""
    meas_entry = _lookup_measurability_entry(measurability, task)
    if meas_entry is None and isinstance(delta, Mapping) and isinstance(delta.get("measurability"), Mapping):
        meas_entry = dict(delta["measurability"])

    if isinstance(meas_entry, Mapping):
        is_aux = bool(meas_entry.get("auxiliary", False))
        is_excl = (
            bool(meas_entry.get("exclude_from_gate", False))
            or meas_entry.get("status") in ("unmeasurable", "auxiliary")
            or meas_entry.get("measurable") is False
            or is_aux
        )
        if is_excl:
            cat = str(meas_entry.get("category") or ("auxiliary" if is_aux else "unmeasurable"))
            reason = str(meas_entry.get("reason") or "excluded by measurability screening (#923)")
            return True, is_aux, cat, reason

    if isinstance(delta, Mapping):
        is_aux = bool(delta.get("auxiliary", False))
        if is_aux or bool(delta.get("exclude_from_gate", False)) or delta.get("status") == "unmeasurable":
            cat = str(delta.get("unmeasurable_category") or ("auxiliary" if is_aux else "unmeasurable"))
            reason = str(delta.get("unmeasurable_reason") or delta.get("reason") or "excluded by measurability (#923)")
            return True, is_aux, cat, reason

    if isinstance(gate, Mapping) and isinstance(gate.get("excluded_tasks"), Mapping):
        ex = gate["excluded_tasks"].get(task)
        if isinstance(ex, Mapping):
            is_aux = bool(ex.get("auxiliary", False))
            cat = str(ex.get("category") or ("auxiliary" if is_aux else "unmeasurable"))
            reason = str(ex.get("reason") or "excluded from capability gate (#923)")
            return True, is_aux, cat, reason

    if excluded_from_gate_tasks and task in set(excluded_from_gate_tasks):
        return True, False, "unmeasurable", "excluded from capability gate (#923)"

    return False, False, None, None


def _resolve_forest_thresholds(
    gate_records: Sequence[Mapping[str, Any]],
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve overall / category / per-task delta thresholds (defaulting to #917 defaults)."""
    from .config import CAPABILITY_GATE_DEFAULTS

    keys = (
        ("overall_min_delta_pp", "overall_lines"),
        ("category_min_delta_pp", "category_lines"),
        ("task_min_delta_pp", "task_lines"),
    )
    out: dict[str, Any] = {}
    if isinstance(override, Mapping):
        for key, lines_key in keys:
            if key in override:
                val = override[key]
                if val is None:
                    out[key] = None
                    out[lines_key] = []
                elif _is_finite_real(val):
                    fval = float(val)
                    out[key] = fval
                    out[lines_key] = [fval]
                else:
                    raise ValueError(f"threshold {key!r} must be a finite number or None, got {val!r}")
            else:
                default_val = float(CAPABILITY_GATE_DEFAULTS[key])
                out[key] = default_val
                out[lines_key] = [default_val]
        raw_cat_ov = override.get("category_thresholds") if isinstance(override.get("category_thresholds"), Mapping) else {}
        cat_overrides: dict[str, list[float]] = {}
        for cname, cval in raw_cat_ov.items():
            if _is_finite_real(cval):
                cat_overrides[str(cname)] = [float(cval)]
        out["category_overrides"] = cat_overrides
        return out

    threshold_dicts = [
        g["thresholds"]
        for g in gate_records
        if isinstance(g, Mapping) and isinstance(g.get("thresholds"), Mapping)
    ]
    for key, lines_key in keys:
        if not threshold_dicts:
            default_val = float(CAPABILITY_GATE_DEFAULTS[key])
            out[key] = default_val
            out[lines_key] = [default_val]
            continue
        present = [td for td in threshold_dicts if key in td]
        if not present:
            default_val = float(CAPABILITY_GATE_DEFAULTS[key])
            out[key] = default_val
            out[lines_key] = [default_val]
            continue
        finite_vals = sorted({float(td[key]) for td in present if _is_finite_real(td[key])})
        if finite_vals:
            out[key] = finite_vals[0]
            out[lines_key] = finite_vals
        else:
            # Explicitly disabled (None) across all records that named it.
            out[key] = None
            out[lines_key] = []

    # Collect effective per-category / item-count-based overrides from gate['categories'] (#917).
    base_cat_set = set(out.get("category_lines") or ())
    cat_ov_sets: dict[str, set[float]] = {}
    for g in gate_records:
        if not isinstance(g, Mapping) or not isinstance(g.get("categories"), Mapping):
            continue
        for cat_name, cat_rec in g["categories"].items():
            if not isinstance(cat_rec, Mapping):
                continue
            eff_thr = cat_rec.get("threshold_pp")
            thr_src = str(cat_rec.get("threshold_source") or "default")
            if _is_finite_real(eff_thr):
                f_thr = float(eff_thr)
                if thr_src != "default" or f_thr not in base_cat_set:
                    cat_ov_sets.setdefault(str(cat_name), set()).add(f_thr)
    out["category_overrides"] = {
        cname: sorted(vals) for cname, vals in sorted(cat_ov_sets.items())
    }
    return out


def _category_sort_key(category: str) -> tuple[int, str]:
    from .config import DEFAULT_CAPABILITY_TASK_CATEGORIES

    canonical = list(DEFAULT_CAPABILITY_TASK_CATEGORIES.keys())
    if category in canonical:
        return (0, f"{canonical.index(category):03d}:{category}")
    if category == "uncategorized":
        return (2, category)
    return (1, category)


def _mode_sort_key(mode: str) -> tuple[int, str]:
    order = {"default": 0, "off": 1, "on": 2, "loglikelihood": 3}
    return (order.get(mode, 10), mode)


def collect_capability_forest_data(
    run_dirs: Path | Sequence[Path],
    *,
    arm: str | None = None,
    candidate_labels: Mapping[Any, str] | Sequence[str] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect structured per-candidate, per-task capability deltas for forest plotting and tables (issue #928).

    Separates thinking-off and thinking-on records (#916), groups tasks by capability category (#917),
    separates unmeasurable tasks (#923), and binds each candidate to a deterministic color invariant
    to candidate ordering or filtering.
    """
    from .evaluate.capability_gate import resolve_task_category

    cand_entries = _resolve_candidate_entries(run_dirs, candidate_labels=candidate_labels)
    candidates_meta = [
        {
            "id": cid,
            "color_key": ckey,
            "run_dir": str(rdir),
            "color": candidate_color(ckey),
            "marker": candidate_marker(ckey),
        }
        for cid, ckey, rdir in cand_entries
    ]
    color_by_cid = {c["id"]: c["color"] for c in candidates_meta}
    marker_by_cid = {c["id"]: c["marker"] for c in candidates_meta}

    # Per-mode staging: mode_name -> {"records": [(cid, rec, ignore_ll)], "skipped": [{"candidate": cid, "reason": str}]}
    staged_modes: dict[str, dict[str, Any]] = {}
    unavailable_candidates: list[dict[str, str]] = []

    def _ensure_mode(m: str) -> dict[str, Any]:
        if m not in staged_modes:
            staged_modes[m] = {"records": [], "skipped": []}
        return staged_modes[m]

    for cid, _, rdir in cand_entries:
        by_mode_payload, single_payload, unavail_reason = _load_candidate_capability_payloads(rdir, arm=arm)
        if isinstance(by_mode_payload, dict) and (
            (isinstance(by_mode_payload.get("by_mode"), dict) and by_mode_payload["by_mode"])
            or isinstance(by_mode_payload.get("measurability"), dict)
            or isinstance(by_mode_payload.get("gate"), dict)
        ):
            by_mode = by_mode_payload.get("by_mode") if isinstance(by_mode_payload.get("by_mode"), dict) else {}
            if by_mode:
                mode_order = [
                    m for m in (by_mode_payload.get("thinking_modes") or list(by_mode.keys()))
                    if m in by_mode
                ]
                for extra_m in by_mode:
                    if extra_m not in mode_order:
                        mode_order.append(extra_m)
                ll_rec = by_mode_payload.get("loglikelihood")
                shared_ll_tasks: set[str] = set()
                if isinstance(by_mode_payload.get("loglikelihood_tasks"), Sequence) and not isinstance(
                    by_mode_payload.get("loglikelihood_tasks"), (str, bytes),
                ):
                    shared_ll_tasks.update(str(t) for t in by_mode_payload["loglikelihood_tasks"])
                if isinstance(ll_rec, dict):
                    if isinstance(ll_rec.get("deltas"), Mapping):
                        shared_ll_tasks.update(str(t) for t in ll_rec["deltas"].keys())
                    ll_gate = ll_rec.get("gate") if isinstance(ll_rec.get("gate"), Mapping) else {}
                    if isinstance(ll_gate.get("excluded_tasks"), Mapping):
                        shared_ll_tasks.update(str(t) for t in ll_gate["excluded_tasks"].keys())
                    if isinstance(ll_gate.get("unmeasured_tasks"), Mapping):
                        shared_ll_tasks.update(str(t) for t in ll_gate["unmeasured_tasks"].keys())
                    ll_meas = ll_rec.get("measurability") if isinstance(ll_rec.get("measurability"), Mapping) else {}
                    ll_m_tasks = ll_meas.get("tasks") if isinstance(ll_meas.get("tasks"), Mapping) else ll_meas
                    for mt, me in ll_m_tasks.items():
                        if isinstance(me, Mapping):
                            shared_ll_tasks.add(str(mt))

                active_mode_task_sets: list[set[str]] = []
                for mode_name in mode_order:
                    rec = by_mode.get(mode_name)
                    if not isinstance(rec, dict):
                        continue
                    bucket = _ensure_mode(str(mode_name))
                    if rec.get("thinking_on_skipped") or rec.get("skipped"):
                        reason = str(rec.get("thinking_on_skip_reason") or rec.get("reason") or "skipped")
                        bucket["skipped"].append({"candidate": cid, "reason": reason})
                        continue
                    deltas = rec.get("deltas") if isinstance(rec.get("deltas"), dict) else {}
                    active_mode_task_sets.append(set(deltas.keys()))
                    rec_ll_tasks = set(shared_ll_tasks)
                    if isinstance(rec.get("shared_loglikelihood_tasks"), Sequence) and not isinstance(
                        rec.get("shared_loglikelihood_tasks"), (str, bytes),
                    ):
                        rec_ll_tasks.update(str(t) for t in rec["shared_loglikelihood_tasks"])
                    bucket["records"].append((cid, rec, rec_ll_tasks))

                if isinstance(ll_rec, dict) and (
                    (isinstance(ll_rec.get("deltas"), dict) and ll_rec["deltas"])
                    or isinstance(ll_rec.get("measurability"), dict)
                    or isinstance(ll_rec.get("gate"), dict)
                ):
                    ll_delta_tasks = set(ll_rec["deltas"].keys()) if isinstance(ll_rec.get("deltas"), dict) else set()
                    already_present = bool(ll_delta_tasks) and bool(active_mode_task_sets) and all(
                        ll_delta_tasks.issubset(ts) for ts in active_mode_task_sets
                    )
                    if not already_present:
                        _ensure_mode("loglikelihood")["records"].append((cid, ll_rec, set()))
            else:
                # All requested tasks were excluded before lm-eval (e.g. context-length screen),
                # leaving by_mode empty with exclusion details at the top-level payload (#923).
                fallback_modes = by_mode_payload.get("thinking_modes")
                if isinstance(fallback_modes, Sequence) and not isinstance(fallback_modes, (str, bytes)) and fallback_modes:
                    for mode_name in fallback_modes:
                        _ensure_mode(str(mode_name))["records"].append((cid, by_mode_payload, set()))
                else:
                    _ensure_mode("default")["records"].append((cid, by_mode_payload, set()))
        elif isinstance(single_payload, dict) and (
            isinstance(single_payload.get("deltas"), dict)
            or isinstance(single_payload.get("measurability"), dict)
            or isinstance(single_payload.get("gate"), dict)
        ):
            _ensure_mode("default")["records"].append((cid, single_payload, set()))
        else:
            unavailable_candidates.append({
                "candidate": cid,
                "run_dir": str(rdir),
                "reason": unavail_reason or "no usable capability data",
            })

    globally_unavailable = {u["candidate"] for u in unavailable_candidates}
    modes_out: dict[str, dict[str, Any]] = {}
    for mode_name in sorted(staged_modes.keys(), key=_mode_sort_key):
        bucket = staged_modes[mode_name]
        rec_triples: list[tuple[str, dict[str, Any], set[str]]] = bucket["records"]
        skipped_list: list[dict[str, str]] = bucket["skipped"]
        present_in_mode = {cid for cid, _, _ in rec_triples} | {s["candidate"] for s in skipped_list}
        missing_in_mode = [
            {
                "candidate": c["id"],
                "reason": (
                    "no single-mode capability record"
                    if mode_name == "default"
                    else f"not evaluated in mode '{mode_name}'"
                ),
            }
            for c in candidates_meta
            if c["id"] not in present_in_mode and c["id"] not in globally_unavailable
        ]

        gate_records = [
            rec["gate"]
            for _, rec, _ in rec_triples
            if isinstance(rec.get("gate"), Mapping)
        ]
        resolved_thresholds = _resolve_forest_thresholds(gate_records, override=thresholds)

        raw_rows: list[dict[str, Any]] = []

        for cid, rec, ignore_non_delta_tasks in rec_triples:
            deltas = rec.get("deltas") if isinstance(rec.get("deltas"), Mapping) else {}
            measurability = rec.get("measurability") if isinstance(rec.get("measurability"), Mapping) else None
            gate = rec.get("gate") if isinstance(rec.get("gate"), Mapping) else None
            cand_task_red_flag_thr = _resolve_forest_thresholds(
                [gate] if isinstance(gate, Mapping) else [],
                override=thresholds,
            )["task_min_delta_pp"]
            excluded_list = (
                rec.get("excluded_from_gate_tasks")
                if isinstance(rec.get("excluded_from_gate_tasks"), Sequence)
                and not isinstance(rec.get("excluded_from_gate_tasks"), (str, bytes))
                else None
            )

            # Collect all tasks: deltas + measurability-excluded tasks (e.g. context_length pre-filtered)
            # + gate excluded tasks + gate unmeasured tasks. For thinking-mode panels, skip shared
            # loglikelihood tasks that belong in the separate loglikelihood panel (#916).
            candidate_tasks: list[str] = list(deltas.keys())
            if isinstance(measurability, Mapping):
                m_tasks = measurability.get("tasks") if isinstance(measurability.get("tasks"), Mapping) else measurability
                for m_task, m_entry in m_tasks.items():
                    m_name = str(m_task)
                    if (
                        isinstance(m_entry, Mapping)
                        and (m_entry.get("exclude_from_gate") or m_entry.get("status") == "unmeasurable")
                        and m_name not in candidate_tasks
                        and m_name not in ignore_non_delta_tasks
                    ):
                        candidate_tasks.append(m_name)
            if isinstance(gate, Mapping) and isinstance(gate.get("excluded_tasks"), Mapping):
                for ex_task in gate["excluded_tasks"]:
                    ex_name = str(ex_task)
                    if ex_name not in candidate_tasks and ex_name not in ignore_non_delta_tasks:
                        candidate_tasks.append(ex_name)
            if isinstance(gate, Mapping) and isinstance(gate.get("unmeasured_tasks"), Mapping):
                for um_task in gate["unmeasured_tasks"]:
                    um_name = str(um_task)
                    if um_name not in candidate_tasks and um_name not in ignore_non_delta_tasks:
                        candidate_tasks.append(um_name)

            gate_task_cats = gate.get("task_categories") if isinstance(gate, Mapping) and isinstance(gate.get("task_categories"), Mapping) else {}
            gate_per_task = gate.get("per_task") if isinstance(gate, Mapping) and isinstance(gate.get("per_task"), Mapping) else {}

            for task in candidate_tasks:
                delta_entry = deltas.get(task) if isinstance(deltas.get(task), Mapping) else None
                if task_categories is not None:
                    category = resolve_task_category(task, task_categories)
                elif isinstance(gate_task_cats.get(task), str) and gate_task_cats[task].strip():
                    category = gate_task_cats[task].strip()
                else:
                    category = resolve_task_category(task)

                is_unmeas, is_aux, unmeas_cat, unmeas_reason = _extract_unmeasurable_info(
                    task, delta_entry, measurability, gate, excluded_list,
                )

                raw_delta = delta_entry.get("delta_pp") if isinstance(delta_entry, Mapping) else None
                delta_pp: float | None = float(raw_delta) if _is_finite_real(raw_delta) else None

                raw_ci = delta_entry.get("ci_95_pp") if isinstance(delta_entry, Mapping) else None
                ci_95_pp: list[float] | None = None
                if (
                    isinstance(raw_ci, (list, tuple))
                    and len(raw_ci) == 2
                    and _is_finite_real(raw_ci[0])
                    and _is_finite_real(raw_ci[1])
                ):
                    lo, hi = float(raw_ci[0]), float(raw_ci[1])
                    if lo <= hi:
                        ci_95_pp = [lo, hi]

                point_only = delta_pp is not None and ci_95_pp is None

                red_flags: list[dict[str, Any]] = []
                seen_flag_kinds: set[str] = set()
                if not is_unmeas:
                    for src_flags in (
                        (delta_entry.get("red_flags") if isinstance(delta_entry, Mapping) else None),
                        (gate_per_task.get(task, {}).get("red_flags") if isinstance(gate_per_task.get(task), Mapping) else None),
                    ):
                        if isinstance(src_flags, Sequence) and not isinstance(src_flags, (str, bytes)):
                            for fl in src_flags:
                                if isinstance(fl, Mapping):
                                    kind = str(fl.get("kind") or "red_flag")
                                    if kind not in seen_flag_kinds:
                                        seen_flag_kinds.add(kind)
                                        red_flags.append(dict(fl))
                    if (
                        delta_pp is not None
                        and cand_task_red_flag_thr is not None
                        and delta_pp < float(cand_task_red_flag_thr) - _CAPABILITY_DELTA_EPS
                        and "task_delta" not in seen_flag_kinds
                    ):
                        seen_flag_kinds.add("task_delta")
                        red_flags.append({
                            "task": task,
                            "category": category,
                            "kind": "task_delta",
                            "value": delta_pp,
                            "threshold": float(cand_task_red_flag_thr),
                        })

                if is_unmeas:
                    status = "auxiliary" if is_aux else "unmeasurable"
                elif delta_pp is None:
                    status = "unmeasured"
                elif red_flags:
                    status = "red_flag"
                else:
                    status = "ok"

                raw_rows.append({
                    "candidate": cid,
                    "color": UNMEASURABLE_COLOR if is_unmeas else color_by_cid[cid],
                    "candidate_color": color_by_cid[cid],
                    "marker": "s" if is_unmeas else marker_by_cid[cid],
                    "candidate_marker": marker_by_cid[cid],
                    "category": category,
                    "task": task,
                    "delta_pp": delta_pp,
                    "ci_95_pp": ci_95_pp,
                    "point_only": point_only,
                    "unmeasurable": is_unmeas,
                    "auxiliary": is_aux,
                    "unmeasurable_category": unmeas_cat,
                    "unmeasurable_reason": unmeas_reason,
                    "red_flags": red_flags,
                    "status": status,
                    "thinking_mode": mode_name,
                })

        # Partition (category, task) pairs into measurable (grouped by #917 category) vs
        # all-unmeasurable (#923 gray section). Keying by (category, task) preserves each
        # candidate's recorded category order-invariantly when runs configure different categories.
        pairs_with_measurable: set[tuple[str, str]] = {
            (r["category"], r["task"]) for r in raw_rows if not r["unmeasurable"]
        }
        all_pairs_in_mode: set[tuple[str, str]] = {
            (r["category"], r["task"]) for r in raw_rows
        }
        unmeasurable_only_pairs = sorted(
            all_pairs_in_mode - pairs_with_measurable,
            key=lambda ct: (_category_sort_key(ct[0]), ct[1]),
        )

        measurable_by_cat: dict[str, list[str]] = {}
        for cat, t in sorted(pairs_with_measurable):
            measurable_by_cat.setdefault(cat, []).append(t)

        ordered_categories = sorted(measurable_by_cat.keys(), key=_category_sort_key)
        task_groups: list[dict[str, Any]] = []
        ordered_pairs: list[tuple[str, str]] = []
        for cat in ordered_categories:
            cat_tasks = sorted(measurable_by_cat[cat])
            task_groups.append({
                "category": cat,
                "unmeasurable_group": False,
                "tasks": cat_tasks,
                "row_keys": [(cat, t) for t in cat_tasks],
            })
            ordered_pairs.extend((cat, t) for t in cat_tasks)
        if unmeasurable_only_pairs:
            task_groups.append({
                "category": "unmeasurable",
                "unmeasurable_group": True,
                "tasks": [t for _, t in unmeasurable_only_pairs],
                "row_keys": list(unmeasurable_only_pairs),
            })
            ordered_pairs.extend(unmeasurable_only_pairs)

        ordered_tasks = [t for _, t in ordered_pairs]
        unmeasurable_only_tasks = [t for _, t in unmeasurable_only_pairs]
        pair_order_idx = {ct: i for i, ct in enumerate(ordered_pairs)}
        cand_order_idx = {c["id"]: i for i, c in enumerate(candidates_meta)}
        sorted_rows = sorted(
            raw_rows,
            key=lambda r: (
                pair_order_idx.get((r["category"], r["task"]), 999999),
                cand_order_idx.get(r["candidate"], 999999),
            ),
        )

        modes_out[mode_name] = {
            "thinking_mode": mode_name,
            "thresholds": resolved_thresholds,
            "task_groups": task_groups,
            "ordered_tasks": ordered_tasks,
            "unmeasurable_tasks": unmeasurable_only_tasks,
            "rows": sorted_rows,
            "skipped_candidates": skipped_list,
            "missing_candidates": missing_in_mode,
        }

    return {
        "candidates": candidates_meta,
        "modes": modes_out,
        "has_thinking_modes": any(m in modes_out for m in ("off", "on")),
        "unavailable_candidates": unavailable_candidates,
    }


def _plot_capability_mode_on_ax(
    ax: Any,
    mode_data: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    show_legend: bool = True,
    unavailable_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render one mode's capability delta forest plot on a single-y-axis Axes (issue #928)."""
    rows: list[dict[str, Any]] = list(mode_data.get("rows") or [])
    task_groups: list[dict[str, Any]] = list(mode_data.get("task_groups") or [])
    thresholds: Mapping[str, Any] = mode_data.get("thresholds") or {}
    mode_name = str(mode_data.get("thinking_mode") or "default")

    # Build top-to-bottom y positions with spacing between category groups.
    y_cursor = 0.0
    row_y: dict[tuple[str, str], float] = {}
    task_y: dict[str, float] = {}
    group_spans: list[dict[str, Any]] = []
    separator_ys: list[float] = []
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    tick_is_unmeasurable: list[bool] = []

    for g_idx, grp in enumerate(task_groups):
        g_tasks = list(grp.get("tasks") or [])
        g_row_keys = list(grp.get("row_keys") or [(str(grp.get("category") or "uncategorized"), t) for t in g_tasks])
        if not g_row_keys:
            continue
        if g_idx > 0:
            separator_ys.append(y_cursor - 0.1)
            y_cursor += 0.65
        y_start = y_cursor
        for r_cat, t in g_row_keys:
            row_y[(r_cat, t)] = y_cursor
            task_y.setdefault(t, y_cursor)
            tick_positions.append(y_cursor)
            is_unmeas_grp = bool(grp.get("unmeasurable_group"))
            tick_labels.append(f"{t} [unmeasurable]" if is_unmeas_grp else t)
            tick_is_unmeasurable.append(is_unmeas_grp)
            y_cursor += 1.0
        y_end = y_cursor - 1.0
        group_spans.append({
            "category": str(grp.get("category") or "uncategorized"),
            "unmeasurable_group": bool(grp.get("unmeasurable_group")),
            "y_start": y_start,
            "y_end": y_end,
            "tasks": g_tasks,
        })

    # Candidate vertical dodge offsets within each task row.
    present_cids = [c["id"] for c in candidates if any(r["candidate"] == c["id"] for r in rows)]
    n_cands = max(len(present_cids), 1)
    if n_cands == 1:
        offsets_by_cid = {present_cids[0]: 0.0} if present_cids else {}
    else:
        spread = min(0.28, 0.11 * (n_cands - 1))
        step = (2.0 * spread) / (n_cands - 1)
        offsets_by_cid = {cid: -spread + idx * step for idx, cid in enumerate(present_cids)}

    # Shade unmeasurable group background and draw category separators.
    for span in group_spans:
        if span["unmeasurable_group"]:
            ax.axhspan(
                span["y_start"] - 0.45,
                span["y_end"] + 0.45,
                color="#ececec",
                alpha=0.65,
                zorder=0,
            )
    for sep_y in separator_ys:
        ax.axhline(sep_y, color="#cccccc", linestyle="-", linewidth=0.9, zorder=1)

    # Vertical reference lines: 0 pt and #917 thresholds (overall / category / per-task).
    ax.axvline(0.0, color="#333333", linestyle="-", linewidth=1.1, label="0 pt (base)", zorder=2)
    threshold_xs: list[float] = [0.0]
    for thr_val in thresholds.get("overall_lines") or []:
        ax.axvline(
            thr_val,
            color="#e69f00",
            linestyle="--",
            linewidth=1.2,
            label=f"overall gate ({thr_val:g} pt)",
            zorder=2,
        )
        threshold_xs.append(float(thr_val))
    for thr_val in thresholds.get("category_lines") or []:
        ax.axvline(
            thr_val,
            color="#d55e00",
            linestyle="-.",
            linewidth=1.2,
            label=f"category gate ({thr_val:g} pt)",
            zorder=2,
        )
        threshold_xs.append(float(thr_val))
    span_by_cat = {
        span["category"]: span
        for span in group_spans
        if not span.get("unmeasurable_group")
    }
    for cat_name, ov_vals in sorted((thresholds.get("category_overrides") or {}).items()):
        span = span_by_cat.get(cat_name)
        if span is None:
            continue
        for thr_val in ov_vals:
            ax.plot(
                [thr_val, thr_val],
                [span["y_start"] - 0.35, span["y_end"] + 0.35],
                color="#b34700",
                linestyle="-.",
                linewidth=1.8,
                label=f"category gate [{cat_name}] ({thr_val:g} pt)",
                zorder=2.5,
            )
            threshold_xs.append(float(thr_val))
    for thr_val in thresholds.get("task_lines") or []:
        ax.axvline(
            thr_val,
            color="#cc0000",
            linestyle=":",
            linewidth=1.4,
            label=f"per-task red flag ({thr_val:g} pt)",
            zorder=2,
        )
        threshold_xs.append(float(thr_val))

    # Plot points and 95% CIs.
    x_values: list[float] = list(threshold_xs)
    labeled_candidates: set[str] = set()
    any_point_only = False
    any_unmeasurable = False
    multi_candidate = len(present_cids) > 1

    for row in rows:
        task = row["task"]
        r_key = (row["category"], task)
        if r_key not in row_y:
            continue
        cid = row["candidate"]
        y_pos = row_y[r_key] + offsets_by_cid.get(cid, 0.0)
        delta_pp = row["delta_pp"]
        ci = row["ci_95_pp"]
        is_unmeas = bool(row["unmeasurable"])

        if is_unmeas:
            any_unmeasurable = True
            if delta_pp is None:
                cat_tag = row.get("unmeasurable_category") or "unmeasurable"
                prefix = f"{cid}: " if multi_candidate else ""
                ax.text(
                    0.0,
                    y_pos,
                    f"{prefix}unmeasurable ({cat_tag}; no score)",
                    color="#666666",
                    fontsize=8,
                    va="center",
                    ha="left",
                    bbox={"facecolor": "#f5f5f5", "edgecolor": "#cccccc", "pad": 1.5, "alpha": 0.9},
                    zorder=4,
                )
                continue
            x_values.append(delta_pp)
            if ci is not None:
                x_values.extend([ci[0], ci[1]])
                ax.plot(
                    [ci[0], ci[1]],
                    [y_pos, y_pos],
                    color=UNMEASURABLE_COLOR,
                    linewidth=1.1,
                    marker="|",
                    markersize=5.0,
                    alpha=0.85,
                    label="_nolegend_",
                    zorder=3,
                )
                ax.plot(
                    [delta_pp],
                    [y_pos],
                    marker="s",
                    linestyle="None",
                    color=UNMEASURABLE_COLOR,
                    markersize=5.0,
                    alpha=0.85,
                    label="_nolegend_",
                    zorder=3.5,
                )
            else:
                any_point_only = True
                ax.plot(
                    [delta_pp],
                    [y_pos],
                    marker="s",
                    linestyle="None",
                    markersize=5.5,
                    markerfacecolor="white",
                    markeredgecolor=UNMEASURABLE_COLOR,
                    markeredgewidth=1.4,
                    alpha=0.9,
                    zorder=3,
                )
            continue

        if delta_pp is None:
            prefix = f"{cid}: " if multi_candidate else ""
            ax.text(
                0.0,
                y_pos,
                f"{prefix}unmeasured (no delta)",
                color="#555555",
                fontsize=8,
                va="center",
                ha="left",
                bbox={"facecolor": "#fafafa", "edgecolor": row["candidate_color"], "pad": 1.5, "alpha": 0.9},
                zorder=4,
            )
            continue

        color = row["candidate_color"]
        marker = row.get("candidate_marker") or "o"
        x_values.append(delta_pp)
        lbl = cid if cid not in labeled_candidates else "_nolegend_"
        if ci is not None:
            x_values.extend([ci[0], ci[1]])
            ax.plot(
                [ci[0], ci[1]],
                [y_pos, y_pos],
                color=color,
                linewidth=1.4,
                marker="|",
                markersize=6.0,
                label="_nolegend_",
                zorder=4,
            )
            ax.plot(
                [delta_pp],
                [y_pos],
                marker=marker,
                linestyle="None",
                color=color,
                markersize=5.5,
                label=lbl,
                zorder=4.5,
            )
            labeled_candidates.add(cid)
        else:
            any_point_only = True
            ax.plot(
                [delta_pp],
                [y_pos],
                marker=marker,
                linestyle="None",
                markersize=6.0,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.6,
                label=lbl,
                zorder=4,
            )
            labeled_candidates.add(cid)

    # Set x-axis bounds with comfortable margin.
    x_min = min(x_values) if x_values else -6.0
    x_max = max(x_values) if x_values else 2.0
    span_x = max(x_max - x_min, 2.0)
    pad_x = max(0.8, 0.12 * span_x)
    ax.set_xlim(x_min - pad_x, x_max + pad_x)

    # Category group labels positioned cleanly on the right edge inside the plot area.
    right_x = x_max + pad_x * 0.85
    for span in group_spans:
        mid_y = 0.5 * (span["y_start"] + span["y_end"])
        label_txt = "Unmeasurable (#923)" if span["unmeasurable_group"] else span["category"]
        ax.text(
            right_x,
            mid_y,
            label_txt,
            fontsize=8,
            fontweight="bold",
            color="#666666" if span["unmeasurable_group"] else "#333333",
            va="center",
            ha="right",
            alpha=0.85,
            zorder=5,
        )

    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels, fontsize=9)
    for tick_lbl, is_unmeas_tick in zip(ax.get_yticklabels(), tick_is_unmeasurable):
        if is_unmeas_tick:
            tick_lbl.set_color("#666666")
            tick_lbl.set_style("italic")

    ax.set_ylim(-0.6, max(y_cursor - 0.4, 0.6))
    ax.invert_yaxis()
    ax.set_xlabel("Delta vs base (pt)")
    ax.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)

    if mode_name == "default":
        title = "Capability deltas vs base"
    elif mode_name == "loglikelihood":
        title = "Capability deltas vs base (loglikelihood)"
    else:
        title = f"Capability deltas vs base (thinking={mode_name})"
    ax.set_title(title)

    # Add marker-style legend cues when point-only or unmeasurable points are present.
    if any_point_only:
        ax.plot(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor="#333333",
            markeredgewidth=1.5,
            label="point only (no 95% CI)",
        )
    if any_unmeasurable:
        ax.plot(
            [],
            [],
            marker="s",
            linestyle="None",
            markersize=5.5,
            color=UNMEASURABLE_COLOR,
            label="unmeasurable (#923)",
        )

    if show_legend:
        ax.legend(fontsize=8, loc="best", framealpha=0.9)

    note_parts: list[str] = []
    for sk in mode_data.get("skipped_candidates") or []:
        note_parts.append(f"Skipped: {sk['candidate']} ({sk['reason']})")
    for ms in mode_data.get("missing_candidates") or []:
        note_parts.append(f"Not evaluated: {ms['candidate']} ({ms['reason']})")
    for un in unavailable_candidates or []:
        note_parts.append(f"Unavailable: {un['candidate']} ({un['reason']})")
    if note_parts:
        ax.text(
            0.0,
            -0.16,
            " | ".join(note_parts),
            transform=ax.transAxes,
            fontsize=7.5,
            color="#555555",
            ha="left",
            va="top",
            wrap=True,
        )

    return {
        "task_y": task_y,
        "group_spans": group_spans,
        "separator_ys": separator_ys,
    }


def build_capability_forest_figure(
    run_dirs: Path | Sequence[Path],
    *,
    arm: str | None = None,
    thinking_mode: str | None = None,
    candidate_labels: Mapping[Any, str] | Sequence[str] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]] | None:
    """Build a capability delta forest plot Figure (issue #928).

    - X-axis: delta vs base in percentage points (pt).
    - Y-axis: tasks grouped by capability category (#917), with visual separators and labels.
    - Point estimates + horizontal 95% CI bars (or clearly distinct hollow markers when CI is absent).
    - Vertical reference lines at 0 pt and #917 gate thresholds (overall, category, per-task).
    - Deterministic candidate-bound colors invariant to ordering/filtering.
    - Unmeasurable tasks (#923) rendered distinctly in gray in a separate gray section.
    - Never uses radar charts or dual y-axes.
    - When `thinking_mode` is None and multiple thinking modes exist (#916), renders one
      side-by-side single-y-axis panel per mode so think-off and think-on are never conflated.
    """
    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return None

    data = collect_capability_forest_data(
        run_dirs,
        arm=arm,
        candidate_labels=candidate_labels,
        task_categories=task_categories,
        thresholds=thresholds,
    )
    modes = data["modes"]
    if thinking_mode is not None:
        if thinking_mode not in modes:
            return None
        target_modes = [thinking_mode] if modes[thinking_mode]["rows"] else []
    else:
        target_modes = [m for m, md in modes.items() if md["rows"]]

    if not target_modes:
        return None

    max_rows = max(len(modes[m]["ordered_tasks"]) + len(modes[m]["task_groups"]) for m in target_modes)
    fig_height = max(4.2, 0.55 * max_rows + 1.8)
    fig_width = max(7.6, 6.2 * len(target_modes))

    fig, axes = plt.subplots(1, len(target_modes), figsize=(fig_width, fig_height), squeeze=False)
    layouts: dict[str, Any] = {}
    for idx, mode_name in enumerate(target_modes):
        ax = axes[0][idx]
        layouts[mode_name] = _plot_capability_mode_on_ax(
            ax,
            modes[mode_name],
            data["candidates"],
            show_legend=True,
            unavailable_candidates=data.get("unavailable_candidates") or [],
        )

    data["layouts"] = layouts
    data["plotted_modes"] = target_modes
    fig.tight_layout()
    return fig, data


def _capability_mode_filename(mode_name: str) -> str:
    if mode_name == "default":
        return "capability_deltas.png"
    if mode_name == "loglikelihood":
        return "capability_deltas_loglikelihood.png"
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", mode_name).strip("_") or "mode"
    return f"capability_deltas_thinking_{safe}.png"


def plot_capability_deltas(
    run_dirs: Path | Sequence[Path],
    out_dir: Path,
    *,
    arm: str | None = None,
    candidate_labels: Mapping[Any, str] | Sequence[str] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Write capability delta forest plot PNG(s) into `out_dir` (issue #928).

    Emits `capability_deltas.png` for single-mode capability runs, or separate per-mode figures
    (`capability_deltas_thinking_off.png`, `capability_deltas_thinking_on.png`, etc.) when
    thinking-mode records (#916) are present. Returns the list of written PNG paths.
    """
    from .environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
        return []

    data = collect_capability_forest_data(
        run_dirs,
        arm=arm,
        candidate_labels=candidate_labels,
        task_categories=task_categories,
        thresholds=thresholds,
    )
    plottable_modes = [m for m, md in data["modes"].items() if md["rows"]]
    if not plottable_modes:
        return []

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for mode_name in plottable_modes:
        built = build_capability_forest_figure(
            run_dirs,
            arm=arm,
            thinking_mode=mode_name,
            candidate_labels=candidate_labels,
            task_categories=task_categories,
            thresholds=thresholds,
        )
        if built is None:
            continue
        fig, _ = built
        target = out_path_dir / _capability_mode_filename(mode_name)
        try:
            fig.savefig(target, dpi=150)
        finally:
            plt.close(fig)
        written.append(target)
    return written


def format_capability_forest_table(
    source: Mapping[str, Any] | Path | Sequence[Path],
    *,
    arm: str | None = None,
    candidate_labels: Mapping[Any, str] | Sequence[str] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> str:
    """Render a companion Markdown comparison table matching the capability forest plot (issue #928)."""
    if isinstance(source, Mapping) and "modes" in source and "candidates" in source:
        data = source
    else:
        data = collect_capability_forest_data(
            source,  # type: ignore[arg-type]
            arm=arm,
            candidate_labels=candidate_labels,
            task_categories=task_categories,
            thresholds=thresholds,
        )

    modes: Mapping[str, Any] = data.get("modes") or {}
    unavailable = data.get("unavailable_candidates") or []
    candidates = data.get("candidates") or []
    if not modes:
        if len(candidates) > 1 and unavailable:
            lines = [
                "# Capability Delta Comparison (vs Base)",
                "",
                "No candidate had usable current capability evaluation data.",
                "",
                "| Candidate | Status | Reason |",
                "| --- | --- | --- |",
            ]
            for u in unavailable:
                lines.append(f"| `{u['candidate']}` | unavailable | {u['reason']} |")
            return "\n".join(lines).rstrip() + "\n"
        return ""

    lines: list[str] = ["# Capability Delta Comparison (vs Base)", ""]
    if unavailable:
        un_txt = ", ".join(f"`{u['candidate']}` ({u['reason']})" for u in unavailable)
        lines.append(f"- **Unavailable candidates**: {un_txt}")
        lines.append("")
    for mode_name, mode_data in modes.items():
        if mode_name == "loglikelihood":
            lines.append("## Loglikelihood tasks")
            lines.append("")
        elif mode_name != "default":
            lines.append(f"## Thinking mode: `{mode_name}`")
            lines.append("")

        thr = mode_data.get("thresholds") or {}
        o_lines = thr.get("overall_lines") or []
        c_lines = thr.get("category_lines") or []
        t_lines = thr.get("task_lines") or []
        o_txt = ", ".join(f"{v:+g} pt" for v in o_lines) if o_lines else "disabled"
        c_txt = ", ".join(f"{v:+g} pt" for v in c_lines) if c_lines else "disabled"
        cat_ov = thr.get("category_overrides") or {}
        if cat_ov:
            ov_parts = [
                f"{cname} {', '.join(f'{v:+g} pt' for v in vals)}"
                for cname, vals in sorted(cat_ov.items())
            ]
            c_txt += f" (overrides: {'; '.join(ov_parts)})"
        t_txt = ", ".join(f"{v:+g} pt" for v in t_lines) if t_lines else "disabled"
        lines.append(f"- **Thresholds**: overall {o_txt}; category {c_txt}; per-task red flag {t_txt}")

        skipped = mode_data.get("skipped_candidates") or []
        if skipped:
            skip_txt = ", ".join(f"`{s['candidate']}` ({s['reason']})" for s in skipped)
            lines.append(f"- **Skipped**: {skip_txt}")

        missing_cands = mode_data.get("missing_candidates") or []
        if missing_cands:
            miss_txt = ", ".join(f"`{m['candidate']}` ({m['reason']})" for m in missing_cands)
            lines.append(f"- **Not evaluated in this mode**: {miss_txt}")

        rows = mode_data.get("rows") or []
        if not rows:
            lines.append("")
            continue

        lines += [
            "",
            "| Candidate | Category | Task | Delta (pt) | 95% CI (pt) | Status | Thinking mode |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            delta_pp = row["delta_pp"]
            delta_cell = f"{delta_pp:+.2f}" if delta_pp is not None else "—"
            ci = row["ci_95_pp"]
            if ci is not None:
                ci_cell = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
            elif delta_pp is not None:
                ci_cell = "— (point only)"
            else:
                ci_cell = "—"

            status = str(row["status"])
            if row["unmeasurable"]:
                u_cat = row.get("unmeasurable_category")
                if u_cat and u_cat != status:
                    status_cell = f"{status} ({u_cat})"
                else:
                    status_cell = status
            elif row["red_flags"]:
                kinds = ", ".join(str(f.get("kind") or "red_flag") for f in row["red_flags"])
                status_cell = f"red_flag ({kinds})"
            else:
                status_cell = status

            mode_cell = "—" if mode_name == "default" else f"`{mode_name}`"
            lines.append(
                f"| `{row['candidate']}` | `{row['category']}` | `{row['task']}` | "
                f"{delta_cell} | {ci_cell} | {status_cell} | {mode_cell} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_capability_forest_artifacts(
    run_dirs: Path | Sequence[Path],
    out_dir: Path,
    *,
    arm: str | None = None,
    candidate_labels: Mapping[Any, str] | Sequence[str] | None = None,
    task_categories: Mapping[str, Sequence[str]] | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate capability forest plot PNG(s) and companion Markdown table, removing stale files on reuse (issue #928)."""
    out_path_dir = Path(out_dir)
    if out_path_dir.exists():
        owned_stale = [
            out_path_dir / "capability_deltas.png",
            out_path_dir / "capability_deltas_loglikelihood.png",
            out_path_dir / "capability_deltas.md",
            *out_path_dir.glob("capability_deltas_thinking_*.png"),
        ]
        for stale in owned_stale:
            if stale.is_file():
                stale.unlink()

    data = collect_capability_forest_data(
        run_dirs,
        arm=arm,
        candidate_labels=candidate_labels,
        task_categories=task_categories,
        thresholds=thresholds,
    )
    if not data["modes"]:
        table_text = format_capability_forest_table(data)
        if not table_text:
            return {"plots": [], "table": None, "data": data}
        out_path_dir.mkdir(parents=True, exist_ok=True)
        table_path = out_path_dir / "capability_deltas.md"
        table_path.write_text(table_text, encoding="utf-8")
        return {"plots": [], "table": table_path, "data": data}

    out_path_dir.mkdir(parents=True, exist_ok=True)
    plots = plot_capability_deltas(
        run_dirs,
        out_path_dir,
        arm=arm,
        candidate_labels=candidate_labels,
        task_categories=task_categories,
        thresholds=thresholds,
    )
    table_text = format_capability_forest_table(data)
    table_path: Path | None = None
    if table_text:
        table_path = out_path_dir / "capability_deltas.md"
        table_path.write_text(table_text, encoding="utf-8")
    return {"plots": plots, "table": table_path, "data": data}
