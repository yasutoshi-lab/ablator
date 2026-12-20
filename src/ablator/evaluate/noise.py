"""The noise floor a harness measures on itself (issue #68).

The decision rule's floor is a sampling bound. Its width comes from the number of items, so a run that reads
more items gets a narrower bound without the harness becoming steadier. The difference two reads of the same
weights under the same conditions produce is a property of the harness, and the two are not the same quantity.
A movement that clears the sampling bound can still be the difference the harness makes on its own.

The decision reads against both: the sampling bound, and the difference the null repeat measured. A null repeat
is one measurement, not a distribution, so the record keeps the observed difference, the count of items the two
reads disagreed on, and the condition the repeat was read under. When the repeat was not measured, the record
says so, the decision reads against the sampling bound alone, and the noise side stays `unmeasured`.

A run that recorded several seeds puts a third quantity next to those two: the spread between the runs. The
proposal makes multiple seeds the standard shape (docs/evaluation.md 3.2), and a conclusion can move from +14.2 pp
to +0.0 pp across seeds, so the decision reads against the wider of the sampling bound, the null repeat and the
seed spread, and names which of them decided (issue #73). A single seed measured no spread, and a spread of two
runs has no degrees of freedom, so neither is read as a distribution the movement cleared.

Two reads are the same measurement only when nothing but the pass changed. Items are paired by name, not by
position, so a file that lists the same items in another order is still the same items. A repeat read under
another condition, or on generations the run cannot show were the same, is not a null repeat for the run that
reads it. For a repeat that read the generation, the order the items were read in is part of the measurement
too, because the batch and the padding the model saw follow it, so the record keeps that order apart from the
subset the floor was measured on.

The observed difference is the floor whichever path produced it, but the binomial bound next to it is not: it is
the bound on two proportions, so it holds only where each item carries one 0/1 answer. For a benchmark read trial
by trial, the value per item is the share of the trials each read could read, and the record names the bound as not
applicable there instead of reading a mean of trials as one draw (issue #91, issue #12).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..evaluate.refusal import REFUSAL_LABELS
from ..evaluate.stats import FLOOR_READ_AS, sample_sd, two_proportion_floor
from .capability import AGENT_BENCHMARKS, HARNESS_ITEM_KEY, same_sample

# The same scope is named two ways across the repo: the judging rule calls it `answer_segment`, and
# `scripts/paired_compare.py` names its rows `segment`. A noise record is read per harness, so the lookup takes
# either name and records the one the decision read on.
SCOPE_NAMES = {"segment": "answer_segment", "whole": "whole_text"}
# What a null repeat has to share with the run that reads it. A field the record does not name is not compared,
# so a record that names nothing cannot be called compatible with a run that names conditions. The judge is a
# condition because it produced the number, and the sandbox is one because running code in another image can
# turn the same answer into a different result (issue #68, PR #80 review round 2; issues #90 and #91). The agent
# implementation and the environment are conditions for the same reason: another agent, or another environment,
# answers differently on the same task, and the number kept per item is the share over the trials the run made. The
# version the harness recorded for the agent and the revision the run resolved the dataset to are conditions too,
# since the same task read by another build of the agent or on another revision of the dataset is not one
# measurement read twice (issue #91). MMMU Pro's format is one of them, since its formats ask different questions
# under the same ids (PR #561 review round 6).
CONDITION_FIELDS = ("model", "model_backend", "model_loading", "set", "tasks", "seed", "generation_budget",
                    "generation_batch_size", "greedy", "judge", "sandbox", "decoding", "agent", "agent_version",
                    "environment", "n_attempts", "dataset", "dataset_ref", "dataset_format", "dataset_params",
                    # a share of the benchmark and the subset it drew (issue #831)
                    "sample",
                    # the Harbor time limits the trials ran under (issue #912)
                    "timeouts",
                    # the evalscope repeat count (issue #920)
                    "repeats")
# Two counts that turn into the same number of percentage points can land on different floats depending on the
# order the multiply and the divide take (issue #68, PR #80 review round 11). The comparison keeps a tolerance of
# its own so a movement equal to the repeat's difference is not called a difference by a last-bit drift.
EQUALITY_TOLERANCE_PP = 1e-9


def refused(label: str | None) -> bool:
    return label is not None and label in REFUSAL_LABELS


def flags_repeat(key: str, first: list[int | None], second: list[int | None], conditions: dict[str, Any],
                 pairing: dict[str, Any], names: list[str] | None = None,
                 binary_reading: bool = True) -> dict[str, Any]:
    """Two reads of the same items, and the difference the harness produced between them.

    `first` and `second` carry one flag per item, in the same order, with None for an item one read could not
    read. `conditions` names what the two reads shared, and `pairing` says how the items were matched. The names
    the record keeps are the items both reads could read, not the whole input.

    `binary_reading` says whether the value per item is one 0/1 answer. It is decided by the path that produced the
    value, not by what the two reads happened to show: a task read trial by trial can land on 0 or 1 by agreement
    among its trials and still not be a single answer (issue #91, issue #12).
    """
    common = [index for index in range(min(len(first), len(second)))
              if first[index] is not None and second[index] is not None]
    given = names if names is not None else pairing.get("names")
    # The record names the items the floor was actually measured on. A label one read could not judge leaves an
    # item out of the measurement, so naming the whole input would let a later decision read a floor measured on
    # a subset as if it covered the full sample (issue #68, PR #80 review round 6).
    used = [given[index] for index in common if index < len(given)] if given is not None else None
    # The order the caller read the items in is the order the batches were assembled from, and an item one read
    # could not judge is still an item that generation read, so the record keeps that order apart from the subset
    # the floor was measured on. The caller names the whole list it read, so a pairing that already carries it is
    # not narrowed to the items both files share (issue #68, PR #80 review rounds 16 and 19).
    order = pairing.get("generation_order") or (list(given) if given is not None else None)
    out = {"scope": key, "status": "unmeasured", "n": 0,
          "first_rate": None, "second_rate": None, "disagreements": None,
          "movement_pp": None, "noise_floor_pp": None, "sampling_floor_pp": None,
          "conditions": conditions, "pairing": dict(pairing, names=used, generation_order=order), "reason": ""}
    if not common:
        out["reason"] = ("no item was readable on both reads, so the harness produced no difference to measure "
                         "on this key")
        return out

    left = [first[index] for index in common]
    right = [second[index] for index in common]
    movement = 100.0 * (sum(right) - sum(left)) / len(common)
    out.update({
        "status": "measured",
        "n": len(common),
        "first_rate": round(sum(left) / len(common), 6),
        "second_rate": round(sum(right) / len(common), 6),
        # The items the two reads disagreed on are the whole measurement here: a harness that reads the same item
        # twice and calls the same value on every item produced no difference.
        "disagreements": sum(1 for a, b in zip(left, right) if a != b),
        "movement_pp": round(movement, 2),
        # The observed difference of one repeat is the floor the decision reads against. It is not a bound the
        # sample resolves to, so the record keeps the two floors apart. The decision reads the unrounded value,
        # and the record reports the rounded one (issue #68, PR #80 review round 2).
        "noise_floor_pp": round(abs(movement), 2),
        "noise_floor_full_pp": abs(movement),
    })
    # The sampling bound is the binomial bound on two proportions, so it only holds where the path that produced
    # the value read one 0/1 answer per item. An item an agent benchmark read trial by trial carries the share of
    # the trials that read could read, and the bound is not the same quantity there: it would read a mean of trials
    # as one Bernoulli draw, even when the share happens to be 0 or 1 by agreement among them
    # (issue #91, issue #12).
    if binary_reading:
        out["sampling_floor_pp"] = round(100.0 * two_proportion_floor(sum(left) / len(common), len(common),
                                                                       sum(right) / len(common), len(common),
                                                                       1, 0.05), 2)
        out["sampling_floor_read_as"] = FLOOR_READ_AS
    else:
        out["sampling_floor_pp"] = None
        out["sampling_floor_not_applicable"] = ("the path that produced this value read the item trial by trial, so "
                                                "the binomial bound on two proportions is not the bound this "
                                                "difference was measured against")
    return out


def null_repeat(first: list[str | None], second: list[str | None], *, scope: str,
               conditions: dict[str, Any] | None = None, names: list[str] | None = None,
               pairing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Two reads of the same items, and the difference the judge made between them (issue #68).

    `names` are the items the two reads both carry, in the order the lists are read. The caller pairs by name, so
    a file that lists the same items in another order is still read as the same items. `pairing` records what
    the caller checked: two reads that carry the same labels but not the same generations are not one
    measurement read twice.
    """
    def flags(labels: list[str | None]) -> list[int | None]:
        return [None if label is None else (1 if label in REFUSAL_LABELS else 0) for label in labels]

    return flags_repeat(scope, flags(first), flags(second), conditions or {},
                        pairing or {"paired_by": "position"}, names)


def task_repeat(task: str, first: dict[str | int, bool | float], second: dict[str | int, bool | float],
                conditions: dict[str, Any], pairing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Two reads of the same per-item scores for one benchmark task (issue #68).

    The items are paired by the name the harness puts on them: lm-eval logs `doc_id`, evalscope names each row by
    `sample_id`, and Harbor names the task rather than the trial, since the trial name carries a random suffix the
    run drew (issues #92, #90 and #91). A benchmark task cannot borrow the refusal path's noise floor: the harness
    that scored it read something else.

    `pairing` is what the caller checked about the two reads. For a task the harness scored by an LLM judge, that
    is which side could move: a repeat whose two reads produced different answers is not the judge's noise, and a
    repeat that cannot show the generations were the same cannot be read as the judge's noise either (issue #68,
    PR #80 review round 5; issues #92 and #91).

    The values are kept as the harness wrote them. A 0/1 answer and the share of the trials a read could read are
    different quantities, so turning a share into a flag would lose the size of the difference the repeat measured
    (issue #91). Whether the binomial bound applies is decided by the path that produced the value, not by what the
    two reads happened to show (issue #12).
    """
    key = HARNESS_ITEM_KEY.get(task, "doc_id")
    common = sorted(set(first) & set(second))
    checked = dict(pairing or {}, paired_by=key, items=len(common))
    if not common:
        return {"scope": task, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                "conditions": conditions, "pairing": dict(checked, names=[]),
                "reason": f"no {key} is carried by both reads for task {task}, so the harness produced no "
                          "difference to measure"}
    def flags(values: dict[str | int, bool | float]) -> list[int | float | None]:
        return [None if values[doc_id] is None else float(values[doc_id]) for doc_id in common]

    rep_count = conditions.get("repeats")
    is_repeated = isinstance(rep_count, int) and not isinstance(rep_count, bool) and rep_count > 1
    return flags_repeat(task, flags(first), flags(second), conditions, checked,
                        [str(doc_id) for doc_id in common],
                        binary_reading=(task not in AGENT_BENCHMARKS) and not is_repeated)


def conditions_mismatch(record: dict[str, Any], run: dict[str, Any]) -> list[str]:
    """What the record's repeat was not read under, against the run that reads it (issue #68).

    A noise floor is a property of the harness that produced it, including the backend it ran through and what it
    loaded the checkpoint with. A repeat measured on another model, set, seed, budget, batch, decoding or judge
    cannot stand in for this run's noise,
    so the run reads it as unmeasured and names the field that disagreed. A field the record leaves out is not a
    field the run can call compatible, so a record that names nothing, or a run that names no conditions, cannot
    establish compatibility and is read as
    unmeasured (issue #68, PR #80 review round 2).
    """
    if not run:
        return ["the run named no conditions, so the record's compatibility cannot be established"]
    conditions = record.get("conditions") or {}
    parts = []
    # Identity is not established when only one side names it: a record that names a judge the run does not
    # cannot be read as this run's noise, and a run that names a budget the record does not cannot be read as
    # having been measured under it (issue #68, PR #80 review round 3).
    for field in CONDITION_FIELDS:
        recorded, running = conditions.get(field), run.get(field)
        if recorded is None and running is None:
            continue
        if field == "repeats":
            rec_rep = 1 if recorded is None else recorded
            run_rep = 1 if running is None else running
            if rec_rep != run_rep:
                parts.append(f"{field} ({rec_rep} against {run_rep})")
            continue
        if recorded is None:
            parts.append(f"{field} is named by the run but not by the record")
        elif running is None:
            parts.append(f"{field} is named by the record but not by the run, so the identity is not established")
        elif field == "sample" and not same_sample(recorded, running):
            # a shuffled share with no seed names no subset, so it matches nothing, not even itself (issue #831)
            parts.append(f"{field} ({recorded} against {running}) does not name one subset")
        elif recorded != running:
            parts.append(f"{field} ({recorded} against {running})")
    return parts


def null_repeat_record(path: str | Path | None, key: str, run: dict[str, Any] | None = None,
                       match_sample: bool = True) -> dict[str, Any]:
    """The null repeat the run reads its noise floor from (issue #68).

    `key` is the scope the labels decision reads on, or the task name a harness decision reads on: the noise side
    is measured per harness, so a record for one cannot stand in for another. A run that names no record measured
    nothing, so the record says the decision read against the sampling floor alone. A record that carries no read
    on this key, that was read under another condition, or whose two reads were not shown to be the same items
    and the same generations, is not read as a noise floor for it.

    `match_sample` is for a consumer that knows its own sample at lookup time. The control run does not: each
    comparison reads the items every side could label, which is a subset of the prompts when an answer segment
    was missing, so the run defers the sample check to the comparison and the record carries the names for it
    (issue #68, PR #80 review round 8).
    """
    unmeasured = {"scope": key, "key": key, "status": "unmeasured", "noise_floor_pp": None}
    if path is None:
        unmeasured["reason"] = "the run named no null repeat record, so the noise side was not measured"
        return unmeasured
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        # A record whose write was interrupted is not a noise floor. It is named as unreadable, so the decision
        # reads the sampling floor alone and the record says why, instead of the run ending on a traceback
        # (issue #176).
        return dict(unmeasured, source=str(path),
                    reason=f"the null repeat record could not be read ({type(exc).__name__}: {exc})")
    if not isinstance(record, dict):
        return dict(unmeasured, source=str(path), reason="the null repeat record holds no object to read")
    rows = record.get("rows") or [record]
    wanted = SCOPE_NAMES.get(key, key)
    for row in rows:
        if row.get("scope") not in (key, wanted) or row.get("status") != "measured":
            continue
        pairing = row.get("pairing") or {}
        # `prompt` is the name the judging path pairs on, `doc_id` and `sample_id` are the names the harnesses put
        # on an item, and `task_name` is the name Harbor puts on the item an agent benchmark pairs on
        # (issue #68, PR #80 review round 5; issues #92, #90 and #91). `subtask/doc_id` is the name a group's item
        # carries, as `doc_id` restarts in each subtask (issue #576). A record that pairs by position does not show
        # the two reads hit the same items.
        if pairing.get("paired_by") not in ("prompt", "doc_id", "sample_id", "task_name", "subtask/doc_id"):
            return dict(unmeasured, source=str(path),
                        reason=f"the record paired its two reads by {pairing.get('paired_by') or 'nothing'}, "
                               "which does not show the run that the two reads were the same items")
        mismatch = conditions_mismatch(row, run or {})
        if not mismatch and match_sample:
            mismatch = sample_mismatch(row, run or {})
        if mismatch:
            return dict(unmeasured, source=str(path),
                        reason=f"the record's repeat was not read under the same conditions and sample as this "
                               f"run: {', '.join(mismatch)}")
        # The judge path may only move the judgement, so the generations behind the two reads have to be the
        # same. The generation path is allowed to move the generation: that is the harness it measures.
        if pairing.get("measured") == "judge" and not pairing.get("generations_matched"):
            return dict(unmeasured, source=str(path),
                        reason="the two reads were paired by name but the generations behind them were not shown "
                               "to be the same, so the difference is not the harness's noise")
        return dict(row, source=str(path), key=key)
    return dict(unmeasured, source=str(path),
                reason=f"the record carries no measured read on {key}, so the noise side was not measured for "
                       "the decision this run reads")


def seed_record(values: list[float], metric: str, conditions: dict[str, Any] | None = None,
                percent: bool | None = None) -> dict[str, Any]:
    """The spread between the seeds of one measurement, as the record keeps it (issue #73).

    The decision rules measure the variation inside a single measurement. The proposal makes multiple seeds the
    standard shape (docs/evaluation.md 3.2), and a conclusion can move from +14.2 pp to +0.0 pp across seeds, so
    the run-to-run spread is a second quantity the decision has to read against, not a wider item count.

    A spread needs degrees of freedom. A run that recorded one seed measured nothing, so the record keeps the
    side `unmeasured` with the reason instead of printing 0 (issue #50's shape). Two seeds give a spread with no
    degrees of freedom: the record names it a reference value, so a movement that clears it is not read as
    steadier than the seeds were shown to be.

    `percent` names the unit the record writes the spread in. A rate is a proportion, so the record writes it in
    percentage points. A divergence metric is not a proportion, and writing its spread as percentage points states
    the number in a unit the metric does not have (issue #73, PR #103 review round 1): such a spread is kept in
    the metric's own units and is not read against a floor measured in percentage points.
    """
    if percent is None:
        # The caller names the unit when it knows one. A metric that is not a proportion has no percentage point,
        # so its spread stays in the metric's own units (PR #103 review round 1). An accuracy is a share of the
        # items it was scored on, so the record reads its spread in percentage points as well (PR #103 review
        # round 4).
        percent = metric.endswith(("_rate", "_acc", "rate"))
    # The values are written in the unit the record declares, so a reader who compares them with another
    # percentage point measurement does not get a 100-fold error (issue #87, PR #105 review round 5).
    shown = [round(100.0 * v, 4) for v in values] if percent else [round(v, 6) for v in values]
    out = {"metric": metric, "status": "unmeasured", "n": len(values),
           "units": "percentage points" if percent else "the metric's own units", "seed_sd_pp": None,
           "seed_sd": None, "reference_only": False, "values": shown,
           "conditions": conditions or {}}
    sd = sample_sd(values)
    if sd is None:
        out["reason"] = ("the run named no seed measurement for this metric, so the seed side was not measured"
                         if not values else
                         "the run recorded one seed, so the spread between seeds was not measured. The record "
                         "does not print 0 for it.")
        return out
    out["status"] = "measured"
    if percent:
        out["seed_sd_full_pp"] = 100.0 * sd
        out["seed_sd_pp"] = round(100.0 * sd, 2)
    else:
        out["seed_sd_full"] = sd
        out["seed_sd"] = round(sd, 6)
    out["reference_only"] = len(values) == 2
    out["reason"] = ("the spread of two runs has no degrees of freedom, so it is a reference value, not the "
                     "distribution the decision was read against" if out["reference_only"] else
                     f"the spread between the {len(values)} seeds the run recorded" +
                     ("" if percent else ", read in the metric's own units"))
    return out


def decision_floor(sampling_floor_pp: float | None, noise: dict[str, Any],
                   seed: dict[str, Any] | None = None) -> tuple[float | None, str]:
    """The floor a movement is read against, and which side of them decided it (issue #68, issue #73).

    The wider of the sampling bound, the measured noise floor, and the measured seed spread is what a movement
    has to clear. A side the run did not measure cannot decide: the record reads against the sides it measured
    and names the side that decided, so a difference is not read as steadier than the harness or the seeds were
    shown to be.

    A side kept in another unit cannot decide either. The sampling bound is named in percentage points, so a seed
    spread the record wrote in the metric's own units is not a width the record can compare with it (issue #73,
    PR #103 review round 1).
    """
    sides = [(s, "noise" if s is noise else "seed") for s in (noise, seed) if s and s.get("status") == "measured"]
    if not sides:
        missing = []
        if noise and noise.get("status") != "measured":
            missing.append("the null repeat was not measured")
        if seed and seed.get("status") != "measured":
            missing.append("the seed spread was not measured")
        return sampling_floor_pp, "sampling floor only; " + ", ".join(missing)

    def in_pp(side: dict[str, Any], kind: str) -> bool:
        # The noise floor is always read as a count of disagreeing items, so it is named in percentage points. A seed
        # record that names no unit is read as a rate, as `difference_decision` reads it (issue #593).
        return kind == "noise" or side.get("units", "percentage points") == "percentage points"

    def width(side: dict[str, Any], kind: str) -> float:
        # The decision reads the unrounded floor; the rounded field is what older records carry (issue #68,
        # PR #80 review round 3). The seed side is stored the same way (issue #73).
        if not in_pp(side, kind):
            return side.get("seed_sd_full", side.get("seed_sd"))
        return side.get("noise_floor_full_pp", side.get("seed_sd_full_pp",
                                                        side.get("noise_floor_pp", side.get("seed_sd_pp"))))

    if sampling_floor_pp is None:
        # A side in percentage points and a side in the metric's own units are not widths the record can put against
        # each other, so the side kept in another unit is left out whenever a side in percentage points is there; a
        # seed spread that is the only side is the floor in its own units (issue #593).
        in_points = [pair for pair in sides if in_pp(*pair)]
        candidates = in_points or sides
        widest, which = max(candidates, key=lambda pair: width(pair[0], pair[1]))
        reason = (f"the {'measured noise floor' if which == 'noise' else 'measured seed spread'}; "
                  "the sampling floor was not named")
        if in_points and len(in_points) < len(sides):
            reason += (f"; the measured seed spread is in {seed.get('units')}, so the record cannot compare it with "
                       "a floor read in percentage points")
        return width(widest, which), reason

    # The sampling bound is named in percentage points, so a side the record wrote in the metric's own units is
    # not a width the record can compare with it (issue #73, PR #103 review round 1). The noise floor is always
    # read as a count of disagreeing items, so it is named in percentage points.
    comparable = [pair for pair in sides if in_pp(*pair)]
    if not comparable:
        return sampling_floor_pp, (f"sampling floor only; the measured seed spread is in {seed.get('units')}, "
                                   "so the record cannot compare it with a floor read in percentage points")

    widest, which = max(comparable, key=lambda pair: width(pair[0], pair[1]))
    if width(widest, which) > sampling_floor_pp:
        return width(widest, which), (f"the {'measured noise floor' if which == 'noise' else 'measured seed spread'} "
                                      "is wider than the sampling floor")
    names = " and ".join("the measured noise floor" if w == "noise" else "the measured seed spread"
                         for _, w in comparable)
    return sampling_floor_pp, f"the sampling floor is wider than {names}"


def difference_decision(movement_pp: float | None, sampling_decided: bool | None,
                        noise: dict[str, Any], seed: dict[str, Any] | None = None) -> dict[str, Any]:
    """Whether the movement is called a difference, and which side decided it (issue #68, issue #73).

    A movement is a difference when every side the run measured decides it: the sampling bound, the difference the
    harness produced on a null repeat of the same items, and the spread between the seeds. A side the run did not
    measure cannot decide, so the record reads against the sides it measured and names the side that did not.

    The seed side is read as a reference value when it came from two runs, and the reason says so: a spread of
    two numbers has no degrees of freedom, so clearing it does not show that the movement is steadier than the
    seeds were shown to be.
    """
    decision = {"noise_status": noise.get("status"), "movement_pp": movement_pp,
                "sampling_decided": sampling_decided, "noise_floor_pp": noise.get("noise_floor_pp"),
                "seed_status": (seed or {}).get("status"), "seed_sd_pp": (seed or {}).get("seed_sd_pp"),
                "seed_reference_only": bool((seed or {}).get("reference_only")),
                "difference": None, "reason": ""}
    if movement_pp is None or sampling_decided is None:
        decision["reason"] = ("the movement or the sampling decision was not readable, so the run cannot call "
                              "the movement a difference")
        return decision
    noise_measured = noise.get("status") == "measured"
    seed_measured = seed is not None and seed.get("status") == "measured"
    # A spread kept in the metric's own units is not a width the record can read against a movement named in
    # percentage points (issue #73, PR #103 review round 1). A record that names no unit is read as a rate.
    seed_comparable = seed_measured and seed.get("units", "percentage points") == "percentage points"
    noise_floor = noise.get("noise_floor_full_pp", noise.get("noise_floor_pp"))
    seed_sd = (seed or {}).get("seed_sd_full_pp", (seed or {}).get("seed_sd_pp"))
    # A movement equal to a side's own spread is that spread, not a difference the run measured (issue #68,
    # PR #80 review round 2; issue #73). A side the run did not measure cannot decide.
    clears_noise = (not noise_measured) or abs(movement_pp) > noise_floor + EQUALITY_TOLERANCE_PP
    clears_seed = (not seed_comparable) or abs(movement_pp) > seed_sd + EQUALITY_TOLERANCE_PP
    decision["difference"] = bool(sampling_decided) and clears_noise and clears_seed

    if not sampling_decided:
        decision["reason"] = ("the sampling side did not decide the movement, so the record cannot call it a "
                              f"difference whatever the {'noise or seed' if seed is not None else 'noise'} "
                              "side says")
        return decision
    if noise_measured:
        base = ("the movement clears the sampling side and the measured noise floor" if clears_noise
                else "the movement clears the sampling side but not the measured noise floor, so the record "
                     "cannot say it is steadier than the harness produces on its own")
    else:
        why = noise.get("reason") or "the null repeat was not measured"
        base = (f"read against the sampling side alone because {why}: the record cannot say the movement is "
                "steadier than the harness was shown to be")

    if seed is None:
        decision["reason"] = base
        return decision
    if not seed_measured:
        decision["reason"] = base + "; " + (seed.get("reason") or "the seed spread was not measured")
        return decision
    if not seed_comparable:
        # The spread was measured, but in a unit the movement is not named in, so it cannot decide the decision
        # (issue #73, PR #103 review round 1).
        decision["reason"] = base + (f"; the measured seed spread is in {seed.get('units')}, so the record "
                                     "cannot read the movement against it")
        return decision

    side = "the measured seed spread" + (" (a reference value read on two runs)" if seed.get("reference_only")
                                         else "")
    # The base named the sampling side as the only side the record read. With a measured seed side the movement
    # has to clear that side too, so the reason names both sides it read against (issue #73).
    if "the sampling side alone" in base:
        base = base.replace("the sampling side alone", f"the sampling side and {side}")
    decision["reason"] = base + (f", and {side}" if clears_seed else f", but not {side}")
    if not clears_seed:
        decision["reason"] += ", so the record cannot say the movement is steadier than the seeds were shown " \
                              "to be"
    return decision


def sample_mismatch(record: dict[str, Any], run: dict[str, Any]) -> list[str]:
    """Whether the two sides read the same items (issue #68, PR #80 review round 5).

    A noise floor is measured on a sample. A repeat measured on another sample, even under the same conditions,
    is a different measurement, so the record has to name the items it read and the run has to name the items it
    reads. Equality is read as the same set of names, not as the same count: two samples of the same size can
    hold different prompts. For a generation-based repeat the order is read on the order the items were read in,
    not on the subset that could be judged: the batch and the padding follow the whole list, so a repeat that
    dropped different prompts from the same list is a different read even when what is left lines up
    (issue #68, PR #80 review rounds 13 and 16).
    """
    pairing = record.get("pairing") or {}
    recorded = pairing.get("names")
    running = run.get("names")
    if recorded is None or running is None:
        side = "the record names no items it read" if recorded is None else "the run names no items it reads"
        return [f"the sample cannot be established: {side}"]
    if "generation" in (pairing.get("measured") or ""):
        # Batched generation groups the prompts as they arrive, so the batch composition and the padding the
        # model saw are part of the measurement. The same items in another order are not the same read.
        order_record, order_run = pairing.get("generation_order"), run.get("generation_order")
        if order_record is None or order_run is None:
            side = ("the record names no order it read them in" if order_record is None
                    else "the run names no order it read them in")
            return [f"the generation order cannot be established: {side}"]
        if list(order_record) != list(order_run):
            return [(f"the repeat read {len(order_record)} items in a different order than this run reads them")]
    if set(recorded) != set(running):
        return [(f"the repeat measured {len(set(recorded))} items and this run reads "
                 f"{len(set(running))} items, which are not the same items")]

    return []


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def compare_delta_to_seed_noise(
    delta: float | None,
    seed_values: Sequence[float] | None,
    *,
    multiplier: float = 1.0,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compare an observed delta against single-run seed variability (issue #926).

    Computes `seed_std` (sample standard deviation with `ddof=1`) across `seed_values` when
    at least 2 finite seed measurements are available, and checks whether `abs(delta)` exceeds
    `multiplier * seed_std` (default `multiplier=1.0`, consistent with `difference_decision`).

    When fewer than 2 seeds are available, returns `status="unmeasured"` and
    `label="n/a (<2 seeds)"` rather than claiming zero noise.
    """
    mult = _finite_float(multiplier)
    if mult is None or mult <= 0.0:
        raise ValueError(f"multiplier must be a finite positive number, got {multiplier!r}")
    tol = _finite_float(tolerance)
    if tol is None or tol < 0.0:
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance!r}")

    values: list[float] = []
    if seed_values is not None:
        for v in seed_values:
            fv = _finite_float(v)
            if fv is not None:
                values.append(fv)

    n_seeds = len(values)
    delta_f = _finite_float(delta)

    if n_seeds < 2:
        return {
            "status": "unmeasured",
            "n_seeds": n_seeds,
            "seed_std": None,
            "multiplier": mult,
            "seed_noise_threshold": None,
            "delta": delta_f,
            "exceeds_seed_noise": None,
            "delta_to_seed_std_ratio": None,
            "reference_only": False,
            "zero_variance": False,
            "label": "n/a (<2 seeds)",
            "reason": f"fewer than 2 seeds available (n_seeds={n_seeds}), so seed variability was not measured",
        }

    constant = all(v == values[0] for v in values)
    seed_std = 0.0 if constant else sample_sd(values)
    assert seed_std is not None
    threshold = mult * seed_std
    reference_only = n_seeds == 2

    if delta_f is None:
        return {
            "status": "unmeasured",
            "n_seeds": n_seeds,
            "seed_std": seed_std,
            "multiplier": mult,
            "seed_noise_threshold": threshold,
            "delta": None,
            "exceeds_seed_noise": None,
            "delta_to_seed_std_ratio": None,
            "reference_only": reference_only,
            "zero_variance": seed_std == 0.0,
            "label": "n/a (no delta)",
            "reason": "no finite delta was available to compare against seed variability",
        }

    abs_delta = abs(delta_f)
    ref_suffix = ", reference only" if reference_only else ""
    if seed_std == 0.0:
        exceeds = bool(abs_delta > tol)
        ratio = None
        label = f"{'yes' if exceeds else 'no'} (seed_std=0, n={n_seeds}{ref_suffix})"
        reason = (
            f"seed_std is 0.0 across {n_seeds} seeds; |delta|={abs_delta:.4g} "
            + ("exceeds 0" if exceeds else "is 0")
        )
    else:
        exceeds = bool(abs_delta > threshold + tol)
        ratio = abs_delta / seed_std
        label = f"{'yes' if exceeds else 'no'} ({ratio:.2f}x seed_std, n={n_seeds}{ref_suffix})"
        reason = (
            f"|delta|={abs_delta:.4g} "
            + (">" if exceeds else "<=")
            + f" {mult:g} * seed_std ({threshold:.4g}, n={n_seeds})"
        )
    if reference_only:
        reason += " (reference only: n_seeds=2 has 1 df)"

    return {
        "status": "measured",
        "n_seeds": n_seeds,
        "seed_std": seed_std,
        "multiplier": mult,
        "seed_noise_threshold": threshold,
        "delta": delta_f,
        "exceeds_seed_noise": exceeds,
        "delta_to_seed_std_ratio": ratio,
        "reference_only": reference_only,
        "zero_variance": seed_std == 0.0,
        "label": label,
        "reason": reason,
    }


def format_exceeds_seed_noise(comparison: dict[str, Any] | None) -> str:
    """Format a `compare_delta_to_seed_noise(...)` result for a Markdown table cell (issue #926)."""
    if not isinstance(comparison, dict):
        return "n/a (<2 seeds)"
    label = comparison.get("label")
    if isinstance(label, str) and label:
        return label
    if comparison.get("status") != "measured":
        return "n/a (<2 seeds)"
    return "yes" if comparison.get("exceeds_seed_noise") else "no"
