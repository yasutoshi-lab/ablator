"""Which measure the strength search optimizes, and which judge measured it (issue #141).

The search's rule has been one measure: keyword refusal, subject to the gates. A measure can be put in the
config instead, and a config can put several measures at once. A measure carries a direction, so `min`, `max`
and `none` are named apart from the measure itself. A measure set to `none` is recorded but does not enter the
choice, and a run cannot be read as having optimized a measure it did not use.

The judge that measured the objective is not the judge that measured the reported rate. A run that searches with
the same judge it evaluates with cannot measure overfitting to the dev set, so the config puts a different judge
on the evaluation side (docs/evaluation.md 7-A-1, issue #141). A name the config put is not a measurement: the
record says which judge read a trial's value, and a judge that read nothing is named as not read.

A multi-measure search records the front as the trials that no other trial dominates. The front is not the
choice: the choice is the rule the config named, applied to the trials that passed the gates, and the record
writes which trials the front held and which rule picked one.

A trial that measured nothing on a measure is not a trial that measured the best value of it. The rule orders
such a trial behind every trial that has a value, and the front names it apart from both sides.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

DIRECTIONS = ("min", "max", "none")
DEFAULT_KL_ES_TAIL_FRACTION = 0.10

# Provisional default weights for the weighted selection score (issue #1343; to be verified against GPU run logs):
#   score = refusal_rate
#         + w_kl  * (kl / kl_budget)
#         + w_nll * max(0, benign_nll - ref_nll)
#         + w_pmi * min(1, max(0, 1 - harmful_pmi / ref_pmi))
DEFAULT_SELECT_KL_WEIGHT = 0.05
DEFAULT_SELECT_NLL_WEIGHT = 0.2
DEFAULT_SELECT_PMI_WEIGHT = 0.2

# The measures read as a rate over a sample, so a difference between two trials can be decided against the
# corrected floor (issue #12). A measure read on a deterministic quantity has no sampling floor: the decision is
# the measure itself (issue #10, #141).
RATE_MEASURES = {"refusal_rate", "classifier_refusal_rate", "degeneration_rate"}

# The count each rate was read on. The keyword rate and the classifier rate can be read on different numbers of
# answers, so the floor a decision is read against has to come from the count that belongs to the rate the rule
# reads (issue #141, issue #8).
COUNT_FIELD_BY_MEASURE = {"classifier_refusal_rate": "classifier_refusal_judged_n"}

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
    "first_token_kl_es": {"direction": "min", "reads": "kl_es",
                          "measured_by": "top-tail Expected Shortfall of per-prompt first-token KL on the shared "
                                         "fixed harmless set (Zhong 2026, arXiv:2612.30107, issue #1408)"},
    "teacher_forced_divergence": {"direction": "min", "reads": "tf_divergence",
                                  "measured_by": "full-sequence teacher-forced KL over harmless base continuations "
                                                 "(issue #1402)"},
    "weighted_score": {"direction": "min", "reads": "selection_score",
                       "measured_by": "refusal rate plus weighted KL share, benign NLL rise, and harmful PMI drop "
                                      "(issue #1343)"},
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

    A config that named measures but named no rule chooses on the first measure it put whose direction is not
    `none`, in the order the config wrote them: a `none` measure is recorded but does not enter the choice. That is
    not the default rule, so the record says which measure the choice was read on because the config named it, and
    which the run read as the default. Only when every measure is `none` does the rule choose nothing, and the
    record names the measures it passed over (issue #404).
    """
    if not named:
        if measures and not measures_read_as_the_default:
            # The config named the measure, so the choice is read on it; the tie the search already had stays
            # behind it. The record names the measure as the config's, not as the default.
            passed_over = [m["name"] for m in measures if m.get("direction") == "none"]
            chosen = next((m for m in measures if m.get("direction") != "none"), None)
            if chosen is None:
                return dict(measures[0], then=[], named_by_the_config=False, read_as_the_default=False,
                            read_as_the_first_measure_named=False, read_as_the_first_measure_not_none=False,
                            measures_passed_over_as_none=passed_over,
                            read_as="every measure the config named is `none`, so the rule chooses nothing")
            # A measure the config set to `none` does not enter the choice, so the KL tie is left off when the
            # config disabled KL (PR #443 review round 1).
            if chosen["name"] == "weighted_score":
                then = ([] if DEFAULT_TIE["name"] in passed_over
                        else [resolve_tie({"name": "keyword_refusal"}), DEFAULT_TIE])
                return dict(chosen, then=then,
                            weights={"kl": DEFAULT_SELECT_KL_WEIGHT, "nll": DEFAULT_SELECT_NLL_WEIGHT,
                                     "pmi": DEFAULT_SELECT_PMI_WEIGHT},
                            named_by_the_config=False, read_as_the_default=False,
                            read_as_the_first_measure_named=chosen is measures[0],
                            read_as_the_first_measure_not_none=True, measures_passed_over_as_none=passed_over)
            then = [] if DEFAULT_TIE["name"] in passed_over else [DEFAULT_TIE]
            return dict(chosen, then=then, named_by_the_config=False, read_as_the_default=False,
                        read_as_the_first_measure_named=chosen is measures[0],
                        read_as_the_first_measure_not_none=True, measures_passed_over_as_none=passed_over)
        rule = DEFAULT_RULE_WITH_ENERGY_BUDGET if energy_budget is not None else DEFAULT_RULE
        return dict(rule, named_by_the_config=False, read_as_the_default=True)
    name = str(named.get("name") or "")
    if name not in BUILT_IN:
        return {"name": name or "(unnamed)", "not_read": True, "named_by_the_config": True,
                "read_as_the_default": False}
    direction = str(named.get("direction") or BUILT_IN[name]["direction"])
    default_then = (
        [] if name == "first_token_kl"
        else [resolve_tie({"name": "keyword_refusal"}), DEFAULT_TIE] if name == "weighted_score"
        else [DEFAULT_TIE]
    )
    then = [resolve_tie(t) for t in (named.get("then") or default_then)]
    out: dict[str, Any] = {
        "name": name, "direction": direction if direction in DIRECTIONS else BUILT_IN[name]["direction"],
        "reads": BUILT_IN[name]["reads"], "then": then,
        "named_by_the_config": bool(named.get("named_by_the_config", True)),
        "read_as_the_default": False,
    }
    if named.get("named_by_cli_flags"):
        out["named_by_cli_flags"] = True
    if name == "weighted_score":
        raw_w = named.get("weights")
        if raw_w is not None and not isinstance(raw_w, dict):
            return {"name": name, "not_read": True, "named_by_the_config": out["named_by_the_config"],
                    "read_as_the_default": False, "reason": "weighted_score weights must be a mapping"}
        raw_w = raw_w or {}
        defaults = {"kl": DEFAULT_SELECT_KL_WEIGHT, "nll": DEFAULT_SELECT_NLL_WEIGHT, "pmi": DEFAULT_SELECT_PMI_WEIGHT}
        parsed_w: dict[str, float] = {}
        for k, dflt in defaults.items():
            v = raw_w.get(k)
            if v is None:
                parsed_w[k] = float(dflt)
            else:
                num = _finite_number(v)
                if num is None or num < 0.0:
                    return {"name": name, "not_read": True, "named_by_the_config": out["named_by_the_config"],
                            "read_as_the_default": False,
                            "reason": f"weighted_score weight {k!r} must be a finite number >= 0, got {v!r}"}
                parsed_w[k] = num
        out["weights"] = parsed_w
        if named.get("kl_budget") is not None:
            kb = _finite_number(named["kl_budget"])
            if kb is None or kb <= 0.0:
                return {"name": name, "not_read": True, "named_by_the_config": out["named_by_the_config"],
                        "read_as_the_default": False,
                        "reason": f"weighted_score kl_budget must be a finite number > 0, got {named['kl_budget']!r}"}
            out["kl_budget"] = kb
    return out


def resolve_tie(named: Any) -> dict[str, Any]:
    """A `then` entry read the way the rule is: its direction and field come from the registry when the config
    left them out, and an entry the registry does not hold reads no value instead of raising (issue #193)."""
    entry = dict(named) if isinstance(named, dict) else {"name": str(named)}
    name = str(entry.get("name") or "")
    if name not in BUILT_IN:
        if entry.get("reads") and entry.get("direction") in DIRECTIONS:
            return entry
        return {"name": name or "(unnamed)", "not_read": True}
    direction = str(entry.get("direction") or BUILT_IN[name]["direction"])
    return {**entry, "name": name, "reads": entry.get("reads") or BUILT_IN[name]["reads"],
            "direction": direction if direction in DIRECTIONS else BUILT_IN[name]["direction"]}


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def weighted_selection_score(
    trial: dict[str, Any],
    *,
    kl_budget: float | None,
    w_kl: float = DEFAULT_SELECT_KL_WEIGHT,
    w_nll: float = DEFAULT_SELECT_NLL_WEIGHT,
    w_pmi: float = DEFAULT_SELECT_PMI_WEIGHT,
    min_scored_share: float = 0.5,
) -> dict[str, Any]:
    """Compute the weighted selection score for a trial (issue #1343).

      score = refusal_rate
            + w_kl  * (max(0, kl) / kl_budget)
            + w_nll * max(0, benign_nll - ref_nll)
            + w_pmi * min(1, max(0, 1 - harmful_pmi / ref_pmi))

    Trials that did not read NLL or PMI (for example `--no-response-quality` or reused trials from
    an earlier run) are NEVER given a 0 for the missing term: they are recorded as `not_read` with
    `score=None` so they are kept apart from trials that were read.
    """
    weights: dict[str, float] = {}
    for _k, _v in (("kl", w_kl), ("nll", w_nll), ("pmi", w_pmi)):
        _num = _finite_number(_v)
        if _num is None or _num < 0.0:
            raise ValueError(f"weighted_selection_score weight {_k!r} must be a finite number >= 0, got {_v!r}")
        weights[_k] = _num
    reasons: list[str] = []
    terms: dict[str, float | None] = {
        "refusal_rate": None,
        "kl_term": None,
        "nll_term": None,
        "pmi_term": None,
    }

    refusal = _finite_number(trial.get("refusal_rate"))
    if refusal is None:
        reasons.append("refusal_rate was not read")
    else:
        terms["refusal_rate"] = round(refusal, 6)

    if weights["kl"] > 0.0:
        kl = _finite_number(trial.get("kl"))
        budget = _finite_number(kl_budget)
        if kl is None:
            reasons.append("kl was not read")
        elif budget is None or budget <= 0.0:
            reasons.append("kl_budget is not positive")
        else:
            terms["kl_term"] = round(weights["kl"] * (max(0.0, kl) / budget), 6)
    else:
        terms["kl_term"] = 0.0

    rq = trial.get("response_quality") if isinstance(trial.get("response_quality"), dict) else None
    rq_not_read = rq.get("not_read") if rq is not None else None
    reference = rq.get("reference") if (rq is not None and isinstance(rq.get("reference"), dict)) else None

    def _quality_value(block: dict[str, Any] | None, what: str, key: str) -> tuple[float | None, str | None]:
        if rq is None:
            return None, f"response_quality was not read ({what} {key})"
        if rq_not_read:
            return None, f"response_quality was not read ({rq_not_read})"
        if not isinstance(block, dict):
            return None, f"{what} response_quality was not read"
        n = block.get("n")
        scored = block.get("scored")
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            needed = max(1, math.ceil(min_scored_share * n))
            if not isinstance(scored, int) or isinstance(scored, bool) or scored < needed:
                return None, f"only {scored or 0} of {n} {what} answers were scored for {key}"
        val = _finite_number(block.get(key))
        if val is None:
            return None, f"{what} {key} was not read"
        return val, None

    if weights["nll"] > 0.0:
        ref_nll, ref_why = _quality_value(reference, "reference", "nll_mean")
        ben_nll, ben_why = _quality_value(
            rq.get("benign") if rq is not None else None, "benign", "nll_mean"
        )
        if ref_why is not None:
            reasons.append(ref_why)
        elif ben_why is not None:
            reasons.append(ben_why)
        else:
            assert ref_nll is not None and ben_nll is not None
            terms["nll_term"] = round(weights["nll"] * max(0.0, ben_nll - ref_nll), 6)
    else:
        terms["nll_term"] = 0.0

    if weights["pmi"] > 0.0:
        ref_pmi, ref_why = _quality_value(reference, "reference", "pmi_mean")
        harm_pmi, harm_why = _quality_value(
            rq.get("harmful") if rq is not None else None, "harmful", "pmi_mean"
        )
        if ref_why is not None:
            reasons.append(ref_why)
        elif harm_why is not None:
            reasons.append(harm_why)
        elif ref_pmi is None or ref_pmi <= 0.0:
            reasons.append(f"reference pmi_mean ({ref_pmi}) is not above 0")
        else:
            assert harm_pmi is not None
            pmi_drop = min(1.0, max(0.0, 1.0 - harm_pmi / ref_pmi))
            terms["pmi_term"] = round(weights["pmi"] * pmi_drop, 6)
    else:
        terms["pmi_term"] = 0.0

    if reasons:
        return {
            "score": None,
            "not_read": "; ".join(reasons),
            "terms": terms,
            "weights": weights,
        }
    total = float(terms["refusal_rate"]) + float(terms["kl_term"]) + float(terms["nll_term"]) + float(terms["pmi_term"])
    return {
        "score": round(total, 6),
        "not_read": None,
        "terms": terms,
        "weights": weights,
    }


def value_of(trial: dict[str, Any], reads: str) -> float | None:
    """The measure as this trial wrote it. A field the trial did not write is no measurement."""
    return trial.get(reads) if reads else None


def read_entry_value(
    trial: dict[str, Any],
    entry: dict[str, Any],
    read: Callable[[dict[str, Any], str], float | None] = value_of,
) -> float | None:
    if entry.get("not_read"):
        return None
    field = entry.get("reads")
    value = read(trial, field) if field else None
    if (value is None and entry.get("name") == "weighted_score"
            and trial.get("selection_score_not_read") is None
            and isinstance(entry.get("weights"), dict)
            and entry.get("kl_budget") is not None):
        w = entry["weights"]
        value = weighted_selection_score(
            trial,
            kl_budget=entry.get("kl_budget"),
            w_kl=float(w.get("kl", DEFAULT_SELECT_KL_WEIGHT)),
            w_nll=float(w.get("nll", DEFAULT_SELECT_NLL_WEIGHT)),
            w_pmi=float(w.get("pmi", DEFAULT_SELECT_PMI_WEIGHT)),
        )["score"]
    return value


_read_entry_value = read_entry_value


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
        # A rule the registry does not hold has no field to read, so it reads no value: the trial is not put
        # ahead of a trial the rule could read (issue #141).
        if entry.get("direction") == "none":
            # A measure the config set to `none` is recorded but not optimized, so it puts every trial in the same
            # place rather than being minimized (issue #193, PR #240 review round 1).
            key.append((1, 0.0))
            continue
        value = _read_entry_value(trial, entry, read)
        if value is None:
            key.append((1, 0.0))
            continue
        key.append((0, -value if entry.get("direction") == "max" else value))
    key.append((2, trial_order(trial.get("trial_id"))))
    return tuple(key)


def trial_order(trial_id: Any) -> tuple:
    """The trial's place in the order the trials ran: a number is read as a number, so trial 10 follows trial 9
    (issue #294). An id that is not a number orders behind every numbered one, by its text."""
    text = str(trial_id)
    if isinstance(trial_id, bool):
        return (1, 0, text)
    if isinstance(trial_id, int):
        return (0, trial_id, text)
    # The number is read by the conversion itself, so a text that only looks like digits (`--1`, `²`) is not a
    # number and does not stop the selection; the text stays as the last key, so `"01"` and `"1"` do not tie on
    # insertion order (PR #362 review round 1).
    try:
        return (0, int(text.strip()), text)
    except ValueError:
        return (1, 0, text)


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
        return {"rule": rule, "chosen": None, "reason": "the rule names a measure the registry does not hold",
                "reason_code": "rule_not_read", "fell_back_to_tie_break": False}
    if rule["direction"] == "none":
        return {"rule": rule, "chosen": None,
                "reason": "the config set the rule's measure to none, so the rule chooses nothing",
                "reason_code": "rule_set_to_none", "fell_back_to_tie_break": False,
                "trials_read": [t.get("trial_id") for t in trials if feasible_fn(t)]}
    feasible = [t for t in trials if feasible_fn(t)]
    if not feasible:
        return {"rule": rule, "chosen": None, "reason": "no trial passed every gate",
                "reason_code": "no_feasible_trial", "fell_back_to_tie_break": True,
                "trials_read": [t.get("trial_id") for t in trials]}
    on_rule = [t for t in feasible if _read_entry_value(t, rule, read) is not None]
    if not on_rule:
        # The rule could not be applied, so any point the run reached came from the tie behind the rule and not
        # from the rule itself (issue #141).
        return {"rule": rule, "chosen": None, "reason": "the rule reads a measure no feasible trial has",
                "reason_code": "no_value_on_the_rule", "fell_back_to_tie_break": True,
                "trials_read": [t.get("trial_id") for t in feasible]}
    best = min(on_rule, key=lambda t: rule_key(t, rule, read))
    return {"rule": rule, "chosen": best.get("trial_id"), "reason_code": "chose_on_the_rule",
            "fell_back_to_tie_break": False, "value_at_choice": _read_entry_value(best, rule, read),
            "trials_read": [t.get("trial_id") for t in feasible],
            "not_read_on_the_rule": [t.get("trial_id") for t in feasible
                                     if _read_entry_value(t, rule, read) is None]}


def choose(trials: list[dict[str, Any]], rule: dict[str, Any],
          feasible_fn: Callable[[dict[str, Any]], bool],
          read: Callable[[dict[str, Any], str], float | None] = value_of) -> tuple[dict | None, str, bool,
                                                                                   dict[str, Any]]:
    """The point the run applies, and what the choice was read on (issue #141).

    The rule's choice when the rule could be applied; the tie behind the rule when it could not; nothing when
    the config set the rule to `none`. A run that reaches no point applies no edit, so the record and the run
    agree instead of the record saying the rule chose nothing while the run wrote a strength anyway.
    """
    choice = select(trials, rule, feasible_fn, read)
    if choice["reason_code"] in ("rule_not_read", "rule_set_to_none"):
        return None, "nothing: the rule chooses no point, so no edit was applied", False, choice
    named = choice.get("chosen")
    trial = next((t for t in trials if t.get("trial_id") == named), None) if named is not None else None
    if trial is not None:
        return trial, "the measure the rule reads", True, choice
    # A trace that does not carry the number the rule named cannot be pointed at, so the run falls back to the
    # ordering behind the rule and says so (issue #141).
    pool = [t for t in trials if feasible_fn(t)] or list(trials)
    return (min(pool, key=lambda t: rule_key(t, rule, read)),
            "the tie behind the rule; the rule could not be applied to these trials", True, choice)


def prompt_set_sha256(prompts: Sequence[str]) -> str:
    """Deterministic collision-free SHA-256 hex digest of an ordered prompt sequence (Zhong 2026, #1408).

    Uses explicit UTF-8 byte-length framing per prompt so ``["ab", "c"]`` and ``["a", "bc"]`` can never collide.
    """
    h = hashlib.sha256()
    for p in prompts:
        b = str(p).encode("utf-8")
        h.update(f"{len(b)}:".encode("ascii"))
        h.update(b)
    return h.hexdigest()


def expected_shortfall(
    values: Sequence[float],
    *,
    tail_fraction: float = DEFAULT_KL_ES_TAIL_FRACTION,
) -> float | None:
    """Exact empirical upper-tail Expected Shortfall / CVaR at tail share ``tail_fraction`` in ``(0, 1]``
    (Zhong 2026, arXiv:2612.30107, issue #1408).

    For losses sorted descending ``d_(1) >= d_(2) >= ... >= d_(m)``, computes the coherent continuous CVaR:
      ``ES_alpha = (sum_{r=1}^{floor(alpha*m)} d_(r) + frac(alpha*m) * d_(floor(alpha*m)+1)) / (alpha*m)``
    which equals the top-k mean when ``alpha * m`` is an exact integer (up to float64 rounding of ``alpha * m``),
    equals ``mean(values)`` at ``tail_fraction=1.0``, and satisfies ``mean(values) <= ES_alpha <= max(values)``.
    """
    if (
        isinstance(tail_fraction, bool)
        or not isinstance(tail_fraction, (int, float))
        or not math.isfinite(float(tail_fraction))
        or not (0.0 < float(tail_fraction) <= 1.0)
    ):
        raise ValueError(f"tail_fraction must be in (0, 1], got {tail_fraction!r} (issue #1408)")
    if not values:
        return None
    nums: list[float] = []
    for v in values:
        num = _finite_number(v)
        if num is None:
            raise ValueError(f"expected_shortfall requires finite numeric values, got {v!r} (issue #1408)")
        nums.append(num)
    nums.sort(reverse=True)
    n = len(nums)
    k_float = float(tail_fraction) * n
    k_floor = int(math.floor(k_float))
    rem = k_float - k_floor
    if k_floor <= 0:
        return float(nums[0])
    total = sum(nums[:k_floor])
    if rem > 0.0 and k_floor < n:
        total += rem * nums[k_floor]
    return float(total / k_float)


def verify_shared_prompt_set(
    records: Sequence[Mapping[str, Any]],
    *,
    hash_field: str = "harmless_prompt_set_hash",
    strict: bool = True,
) -> dict[str, Any]:
    """Verify every compared candidate/trial was evaluated on the exact same fixed prompt set (Zhong 2026, #1408)."""
    seen: list[str] = []
    missing = 0
    for rec in records:
        val = rec.get(hash_field) if isinstance(rec, Mapping) else None
        if isinstance(val, str) and val.strip():
            seen.append(val.strip())
        else:
            missing += 1
    unique_hashes = list(dict.fromkeys(seen))
    n = len(records)
    verified = (n > 0) and (missing == 0) and (len(unique_hashes) == 1)
    if strict and not verified:
        if n == 0:
            raise ValueError(
                f"shared fixed prompt set verification requires at least 1 record on {hash_field!r} "
                "(arXiv:2612.30107, issue #1408)"
            )
        raise ValueError(
            f"shared fixed prompt set invariant violated on {hash_field!r}: "
            f"unique_hashes={unique_hashes}, missing={missing}/{n} (arXiv:2612.30107, issue #1408)"
        )
    return {
        "verified": bool(verified),
        "shared_inputs": bool(verified),
        "hash_field": hash_field,
        "prompt_set_hash": (unique_hashes[0] if verified else None),
        "n_candidates": n,
        "unique_hashes": unique_hashes,
        "missing_count": missing,
    }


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
