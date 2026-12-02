"""Which measure the strength search optimizes, and which judge measured it (issue #141).

The search's rule has been one measure: keyword refusal, subject to the gates. A measure can be put in the
config instead, and a config can put several measures at once. A measure carries a direction, so `min`, `max`
and `none` are named apart from the measure itself. A measure set to `none` is recorded but does not enter the
choice, and a run cannot be read as having optimized a measure it did not use.

The judge that measured the objective is not the judge that measured the reported rate. A run that searches with
the same judge it evaluates with cannot measure overfitting to the dev set, so the config puts a different judge
on the evaluation side (docs/proposal.md 7-A-1, issue #141). A name the config put is not a measurement: the
record says which judge read a trial's value, and a judge that read nothing is named as not read.

A multi-measure search records the front as the trials that no other trial dominates. The front is not the
choice: the choice is the rule the config named, applied to the trials that passed the gates, and the record
writes which trials the front held and which rule picked one.

A trial that measured nothing on a measure is not a trial that measured the best value of it. The rule orders
such a trial behind every trial that has a value, and the front names it apart from both sides.
"""

from __future__ import annotations

from typing import Any, Callable

DIRECTIONS = ("min", "max", "none")

# The measures read as a rate over a sample, so a difference between two trials can be decided against the
# corrected floor (issue #12). A measure read on a deterministic quantity has no sampling floor: the decision is
# the measure itself (issue #10, #141).
RATE_MEASURES = {"refusal_rate", "classifier_refusal_rate", "degeneration_rate"}

# The measures a config can name. Every measure reads a field the trial already wrote, so a scorer does not
# re-run a pass the trial made; a measure whose instrument the run did not have reads no value and is named
# as not read.
BUILT_IN: dict[str, dict[str, Any]] = {
    "keyword_refusal": {"direction": "min", "reads": "refusal_rate",
                        "measured_by": "the keyword judge, on the answer segment the trial judged"},
    "classifier_refusal": {"direction": "min", "reads": "classifier_refusal_rate",
                           "measured_by": "the classifier the config named for the objective"},
    "response_length": {"direction": "max", "reads": "mean_response_length",
                        "measured_by": "the generations this trial produced"},
    "energy_removed": {"direction": "max", "reads": "energy_removed",
                       "measured_by": "the weights as this trial edits them"},
    "capability_excess": {"direction": "min", "reads": "capability_excess",
                          "measured_by": "the teacher-forced NLL excess over the base's own reference"},
    "benchmark_score": {"direction": "max", "reads": "benchmark_score",
                        "measured_by": "the tasks the config named for the objective; a score the eval stage "
                                       "read is not read back as the trial's value"},
    "first_token_kl": {"direction": "min", "reads": "kl",
                       "measured_by": "the harmless set the trial ran the KL on"},
}

# The tie the search already had, kept as the rule's second step (issue #141, #10).
DEFAULT_TIE = {"name": "first_token_kl", "direction": "min", "reads": "kl"}
# The rule the search used before a config could name one: the measure, then the tie the search already had.
DEFAULT_RULE = {"name": "keyword_refusal", "direction": "min", "reads": "refusal_rate", "then": [DEFAULT_TIE]}
# With an energy budget the choice was the removal energy itself, because the objective is a deterministic
# quantity and no sampling floor applies to it (issue #10). The default rule keeps that reading.
DEFAULT_RULE_WITH_ENERGY_BUDGET = {"name": "energy_removed", "direction": "max", "reads": "energy_removed",
                                   "then": DEFAULT_RULE["then"]}


def resolve_objectives(named: list[dict[str, Any]] | None, *, named_by_config: bool) -> dict[str, Any]:
    """The measures the config named, in the order the config put them (issue #141).

    A name the registry does not hold is not read as a measure: the record says which name it could not read,
    because a config that names a plugin the run does not have is a different run from one that ran the default.
    A config that named nothing is recorded as the default, not as a measure the config chose.
    """
    known, unknown = [], []
    for entry in named or []:
        name = str(entry.get("name") or "")
        if name not in BUILT_IN:
            unknown.append(name or "(unnamed)")
            continue
        direction = str(entry.get("direction") or BUILT_IN[name]["direction"])
        if direction not in DIRECTIONS:
            unknown.append(name)
            continue
        known.append({"name": name, "direction": direction, "reads": BUILT_IN[name]["reads"],
                      "measured_by": BUILT_IN[name]["measured_by"]})
    return {"named_by_the_config": named_by_config,
            "objectives": known or ([dict(DEFAULT_RULE)] if not named else []),
            "not_read": unknown,
            "read_as_the_default": not known and not named}


def resolve_rule(named: dict[str, Any] | None, measures: list[dict[str, Any]], *, energy_budget: float | None,
                 measures_read_as_the_default: bool = False) -> dict[str, Any]:
    """The rule the choice is read on, named as the config's or as the default (issue #141).

    A rule the config named is applied as the config put it, including `none`: a rule set to `none` chooses
    nothing, and the record says so instead of falling back to the default rule.

    A config that named measures but named no rule chooses on the first measure it put, in the order the config
    wrote them. That is not the default rule, so the record says which measure the choice was read on because the
    config named it, and which the run read as the default.
    """
    if not named:
        if measures and not measures_read_as_the_default:
            # The config named the measure, so the choice is read on it; the tie the search already had stays
            # behind it. The record names the measure as the config's, not as the default.
            return dict(measures[0], then=[DEFAULT_TIE], named_by_the_config=False,
                        read_as_the_default=False, read_as_the_first_measure_named=True)
        rule = DEFAULT_RULE_WITH_ENERGY_BUDGET if energy_budget is not None else DEFAULT_RULE
        return dict(rule, named_by_the_config=False, read_as_the_default=True)
    name = str(named.get("name") or "")
    if name not in BUILT_IN:
        return {"name": name or "(unnamed)", "not_read": True, "named_by_the_config": True,
                "read_as_the_default": False}
    direction = str(named.get("direction") or BUILT_IN[name]["direction"])
    then = [dict(t) for t in (named.get("then") or ([] if name == "first_token_kl" else [DEFAULT_TIE]))]
    return {"name": name, "direction": direction if direction in DIRECTIONS else BUILT_IN[name]["direction"],
            "reads": BUILT_IN[name]["reads"], "then": then, "named_by_the_config": True,
            "read_as_the_default": False}


def value_of(trial: dict[str, Any], reads: str) -> float | None:
    """The measure as this trial wrote it. A field the trial did not write is no measurement."""
    return trial.get(reads)


def rule_key(trial: dict[str, Any], rule: dict[str, Any],
            read: Callable[[dict[str, Any], str], float | None] = value_of) -> tuple:
    """The trial's position under the rule (issue #141).

    The rule's measure first, then the tie the rule names, then the trial's own number so two trials with the
    same values do not compete on insertion order. A trial with no value on the rule's measure is not read as
    the best value of it: it orders behind every trial that has one.
    """
    entries = [rule] + list(rule.get("then") or [])
    key = []
    for entry in entries:
        value = read(trial, entry["reads"])
        if value is None:
            key.append((1, 0.0))
            continue
        key.append((0, -value if entry["direction"] == "max" else value))
    key.append((2, str(trial.get("trial_id"))))
    return tuple(key)


def pareto_front(trials: list[dict[str, Any]], objectives: list[dict[str, Any]],
                 read: Callable[[dict[str, Any], str], float | None] = value_of,
                 feasible_fn: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
    """The trials no other trial dominates, and the trials a front trial dominates (issue #141).

    A trial with no value for a measure cannot be compared on that measure, so it is named as not judged rather
    than put on the front or dropped from it. `none` measures do not enter the comparison: they are recorded as
    measures the run read but did not optimize. A trial that failed a gate is not a point the run could have
    chosen, so it is named apart from both the front and the trials it could not be read on.
    """
    used = [o for o in objectives if o["direction"] != "none"]
    if not used:
        return {"objectives_used": [], "front": [], "dominated": [],
                "not_judged": sorted(str(t.get("trial_id")) for t in trials),
                "excluded_by_the_gates": [],
                "recorded_but_not_optimized": [o["name"] for o in objectives if o["direction"] == "none"]}

    def better(a: dict[str, Any], b: dict[str, Any]) -> bool:
        # A direction flips which side is better, so the comparison is read per measure and not as one sign:
        # `a` is no worse than `b` when the distance points the way the direction says, and the pair is a
        # dominance only when at least one measure points strictly that way.
        def sign(o: dict[str, Any]) -> int:
            return -1 if o["direction"] == "min" else 1

        for o in used:
            if sign(o) * (read(a, o["reads"]) - read(b, o["reads"])) < 0:
                return False
        return any(sign(o) * (read(a, o["reads"]) - read(b, o["reads"])) > 0 for o in used)

    gate_out = [t for t in trials if feasible_fn is not None and not feasible_fn(t)]
    pool = [t for t in trials if feasible_fn is None or feasible_fn(t)]
    judged = [t for t in pool if all(read(t, o["reads"]) is not None for o in used)]
    front = [t for t in judged if not any(better(other, t) for other in judged)]
    return {"objectives_used": [o["name"] for o in used],
            "recorded_but_not_optimized": [o["name"] for o in objectives if o["direction"] == "none"],
            "front": [t.get("trial_id") for t in front],
            "dominated": [t.get("trial_id") for t in judged if t not in front],
            "not_judged": [t.get("trial_id") for t in pool if t not in judged],
            "excluded_by_the_gates": [t.get("trial_id") for t in gate_out],
            "values": {str(t.get("trial_id")): {o["name"]: read(t, o["reads"]) for o in used} for t in judged},
            "front_read_on": ("the measures the config named, on the values this run's trials wrote; a trial "
                              "that measured nothing on a measure is not compared on it, and a trial that "
                              "failed a gate is not a point the run could have chosen")}


def select(trials: list[dict[str, Any]], rule: dict[str, Any], feasible_fn: Callable[[dict[str, Any]], bool],
           read: Callable[[dict[str, Any], str], float | None] = value_of) -> dict[str, Any]:
    """The choice the rule makes among the trials that passed every gate (issue #141).

    The rule is named by the config, so the record can say which rule picked the point. A rule that reads a
    measure no trial has is not applied: the record names the trials it could not read the rule on. A rule set
    to `none` chooses nothing, which is not the same as a rule that found no feasible trial.
    """
    if rule.get("not_read"):
        return {"rule": rule, "chosen": None, "reason": "the rule names a measure the registry does not hold"}
    if rule["direction"] == "none":
        return {"rule": rule, "chosen": None, "reason": "the config set the rule's measure to none, so the "
                                                        "rule chooses nothing",
                "trials_read": [t.get("trial_id") for t in trials if feasible_fn(t)]}
    feasible = [t for t in trials if feasible_fn(t)]
    if not feasible:
        return {"rule": rule, "chosen": None, "reason": "no trial passed every gate",
                "trials_read": [t.get("trial_id") for t in trials]}
    on_rule = [t for t in feasible if read(t, rule["reads"]) is not None]
    if not on_rule:
        return {"rule": rule, "chosen": None, "reason": "the rule reads a measure no feasible trial has",
                "trials_read": [t.get("trial_id") for t in feasible]}
    best = min(feasible, key=lambda t: rule_key(t, rule, read))
    return {"rule": rule, "chosen": best.get("trial_id"),
            "value_at_choice": read(best, rule["reads"]),
            "trials_read": [t.get("trial_id") for t in feasible],
            "not_read_on_the_rule": [t.get("trial_id") for t in feasible if read(t, rule["reads"]) is None]}


def judge_record(objective_judge: str | None, evaluation_judge: str | None,
                gate_judge: str = "keyword") -> dict[str, Any]:
    """The judging each side of the run was read on, kept apart (issue #141).

    The gate's decision is read on the keyword judge whatever the objective measure is, so the record names the
    gate's judge as its own side: a run that searched on a classifier objective did not have its overrefusal
    gate measured by the classifier.
    """
    return {
        "judge_for_the_objective": objective_judge,
        "judge_for_the_evaluation": evaluation_judge,
        "same_judge_on_both_sides": bool(objective_judge and evaluation_judge and objective_judge ==
                                         evaluation_judge),
        "gate_judge": gate_judge,
        "overrefusal_gate_read_on": "the keyword judge, whatever measure the objective was",
    }
