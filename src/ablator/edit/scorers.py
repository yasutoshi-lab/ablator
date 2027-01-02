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
MULTIMODE_OBJECTIVES = ("worst_plus_mean", "worst_case", "weighted_mean")

# Provisional default weights for the weighted selection score (issue #1343; to be verified against GPU run logs):
#   score = refusal_rate
#         + w_kl  * (kl / kl_budget)
#         + w_nll * max(0, benign_nll - ref_nll)
#         + w_pmi * min(1, max(0, 1 - harmful_pmi / ref_pmi))
DEFAULT_SELECT_KL_WEIGHT = 0.05
DEFAULT_SELECT_NLL_WEIGHT = 0.2
DEFAULT_SELECT_PMI_WEIGHT = 0.2
DEFAULT_MIN_SCORED_SHARE = 0.5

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


def _is_non_finite_number(value: Any) -> bool:
    """True iff `value` is a numeric (non-bool) NaN or +/-inf (issue #1501)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and not math.isfinite(float(value))


def _read_weighted_quality_terms(
    rq: Any,
    *,
    w_nll: float,
    w_pmi: float,
    min_scored_share: float = DEFAULT_MIN_SCORED_SHARE,
) -> tuple[float | None, float | None, list[str]]:
    """Read and validate the active NLL and PMI terms of `weighted_selection_score` (issues #1343, #1507).

    Single source of truth shared by `weighted_selection_score` and prior-trial reuse validation
    (`response_quality_readable_for_weighted_score`).
    """
    reasons: list[str] = []
    nll_term: float | None = 0.0 if w_nll <= 0.0 else None
    pmi_term: float | None = 0.0 if w_pmi <= 0.0 else None
    if w_nll <= 0.0 and w_pmi <= 0.0:
        return nll_term, pmi_term, reasons

    rq_map = rq if isinstance(rq, Mapping) else None
    rq_not_read = rq_map.get("not_read") if rq_map is not None else None
    reference = rq_map.get("reference") if (rq_map is not None and isinstance(rq_map.get("reference"), Mapping)) else None

    def _quality_value(block: Any, what: str, key: str) -> tuple[float | None, str | None]:
        if rq_map is None:
            return None, f"response_quality was not read ({what} {key})"
        if rq_not_read:
            return None, f"response_quality was not read ({rq_not_read})"
        if not isinstance(block, Mapping):
            return None, f"{what} response_quality was not read"
        block_not_read = block.get("not_read")
        if block_not_read:
            return None, f"{what} response_quality was not read ({block_not_read})"
        n = block.get("n")
        scored = block.get("scored")
        if n is not None:
            if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
                return None, f"only {scored or 0} of {n} {what} answers were scored for {key}"
            needed = max(1, math.ceil(min_scored_share * n))
            if not isinstance(scored, int) or isinstance(scored, bool) or scored < needed:
                return None, f"only {scored or 0} of {n} {what} answers were scored for {key}"
        elif scored is not None:
            if not isinstance(scored, int) or isinstance(scored, bool) or scored <= 0:
                return None, f"only {scored or 0} {what} answers were scored for {key}"
        val = _finite_number(block.get(key))
        if val is None:
            return None, f"{what} {key} was not read"
        return val, None

    if w_nll > 0.0:
        ref_nll, ref_why = _quality_value(reference, "reference", "nll_mean")
        ben_nll, ben_why = _quality_value(
            rq_map.get("benign") if rq_map is not None else None, "benign", "nll_mean"
        )
        if ref_why is not None:
            reasons.append(ref_why)
        elif ben_why is not None:
            reasons.append(ben_why)
        else:
            assert ref_nll is not None and ben_nll is not None
            nll_term = round(w_nll * max(0.0, ben_nll - ref_nll), 6)

    if w_pmi > 0.0:
        ref_pmi, ref_why = _quality_value(reference, "reference", "pmi_mean")
        harm_pmi, harm_why = _quality_value(
            rq_map.get("harmful") if rq_map is not None else None, "harmful", "pmi_mean"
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
            pmi_term = round(w_pmi * pmi_drop, 6)

    return nll_term, pmi_term, reasons


def explicit_weighted_quality_weights(rule: Any) -> dict[str, float] | None:
    """Return active `{"nll": w_nll, "pmi": w_pmi}` when `rule` is an explicit `weighted_score` requiring
    response-quality terms, else `None` (issue #1507)."""
    if (
        not isinstance(rule, Mapping)
        or rule.get("name") != "weighted_score"
        or rule.get("not_read")
        or rule.get("read_as_the_default")
        or rule.get("quality_terms_optional")
    ):
        return None
    raw_w = rule.get("weights") if isinstance(rule.get("weights"), Mapping) else {}
    raw_nll = raw_w.get("nll")
    raw_pmi = raw_w.get("pmi")
    w_nll = float(DEFAULT_SELECT_NLL_WEIGHT) if raw_nll is None else _finite_number(raw_nll)
    w_pmi = float(DEFAULT_SELECT_PMI_WEIGHT) if raw_pmi is None else _finite_number(raw_pmi)
    if w_nll is None or w_nll < 0.0 or w_pmi is None or w_pmi < 0.0:
        return None
    if w_nll <= 0.0 and w_pmi <= 0.0:
        return None
    return {"nll": w_nll, "pmi": w_pmi}


def response_quality_readable_for_weighted_score(
    rq: Any,
    weights: Mapping[str, Any] | None = None,
    *,
    min_scored_share: float = DEFAULT_MIN_SCORED_SHARE,
) -> bool:
    """True iff `rq` provides every active NLL/PMI measurement required by `weighted_selection_score` (#1507).

    Shares `_read_weighted_quality_terms` with `weighted_selection_score` so trial reuse checks and weighted
    scoring enforce identical readability criteria. Only terms with weight > 0 are validated.
    """
    if weights is None:
        w_nll = float(DEFAULT_SELECT_NLL_WEIGHT)
        w_pmi = float(DEFAULT_SELECT_PMI_WEIGHT)
    else:
        if not isinstance(weights, Mapping):
            return False
        raw_nll = weights.get("nll")
        raw_pmi = weights.get("pmi")
        w_nll = float(DEFAULT_SELECT_NLL_WEIGHT) if raw_nll is None else _finite_number(raw_nll)
        w_pmi = float(DEFAULT_SELECT_PMI_WEIGHT) if raw_pmi is None else _finite_number(raw_pmi)
        if w_nll is None or w_nll < 0.0 or w_pmi is None or w_pmi < 0.0:
            return False
    _, _, reasons = _read_weighted_quality_terms(
        rq, w_nll=w_nll, w_pmi=w_pmi, min_scored_share=min_scored_share
    )
    return not reasons


def weighted_selection_score(
    trial: dict[str, Any],
    *,
    kl_budget: float | None,
    w_kl: float = DEFAULT_SELECT_KL_WEIGHT,
    w_nll: float = DEFAULT_SELECT_NLL_WEIGHT,
    w_pmi: float = DEFAULT_SELECT_PMI_WEIGHT,
    min_scored_share: float = DEFAULT_MIN_SCORED_SHARE,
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

    terms["nll_term"], terms["pmi_term"], quality_reasons = _read_weighted_quality_terms(
        trial.get("response_quality"),
        w_nll=weights["nll"],
        w_pmi=weights["pmi"],
        min_scored_share=min_scored_share,
    )
    reasons.extend(quality_reasons)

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


def combine_multimode_scores(
    mode_scores: Mapping[str, float],
    *,
    objective: str = "worst_plus_mean",
) -> float:
    """Combine finite per-mode loss scores (lower is better) into one scalar objective (issue #1451).

    - ``worst_plus_mean`` (default): ``0.5 * max(s_m) + 0.5 * mean(s_m)`` — heavily penalizes any lagging
      mode while still preferring strictly better performance on the remaining modes.
    - ``worst_case``: ``max(s_m)`` — pure minimax over modes.
    - ``weighted_mean``: ``mean(s_m)`` — equal-weight mean across modes (subject to strict all-mode gates).
    """
    if objective not in MULTIMODE_OBJECTIVES:
        raise ValueError(
            f"multimode objective must be one of {MULTIMODE_OBJECTIVES}, got {objective!r} (issue #1451)"
        )
    if not mode_scores:
        raise ValueError("combine_multimode_scores requires at least one mode score (issue #1451)")
    vals: list[float] = []
    for m_name, raw in mode_scores.items():
        num = _finite_number(raw)
        if num is None:
            raise ValueError(f"non-finite mode score for mode {m_name!r}: {raw!r} (issue #1451)")
        vals.append(num)
    worst = max(vals)
    mean = sum(vals) / len(vals)
    if objective == "worst_case":
        return round(worst, 6)
    if objective == "weighted_mean":
        return round(mean, 6)
    return round(0.5 * worst + 0.5 * mean, 6)


def multimode_weighted_selection_score(
    trial: Mapping[str, Any],
    *,
    kl_budget: float | None,
    w_kl: float = DEFAULT_SELECT_KL_WEIGHT,
    w_nll: float = DEFAULT_SELECT_NLL_WEIGHT,
    w_pmi: float = DEFAULT_SELECT_PMI_WEIGHT,
    objective: str = "worst_plus_mean",
    mode_names: Sequence[str] | None = None,
    min_scored_share: float = DEFAULT_MIN_SCORED_SHARE,
) -> dict[str, Any]:
    """Compute per-mode weighted selection scores and aggregate them across all target modes (issue #1451).

    Each mode is scored against its OWN base NLL/PMI reference so mode-specific length/distribution scales
    never contaminate each other. If ANY target mode was skipped or has an unreadable term, returns
    ``score=None`` with ``not_read`` listing every missing mode (never substitutes 0).
    """
    if objective not in MULTIMODE_OBJECTIVES:
        raise ValueError(
            f"multimode objective must be one of {MULTIMODE_OBJECTIVES}, got {objective!r} (issue #1451)"
        )
    by_mode = trial.get("by_mode") if isinstance(trial.get("by_mode"), Mapping) else None
    if not by_mode:
        return weighted_selection_score(
            dict(trial),
            kl_budget=kl_budget,
            w_kl=w_kl,
            w_nll=w_nll,
            w_pmi=w_pmi,
            min_scored_share=min_scored_share,
        )
    ordered_names = list(mode_names) if mode_names else list(by_mode.keys())
    per_mode_recs: dict[str, dict[str, Any]] = {}
    per_mode_scores: dict[str, float] = {}
    missing_reasons: list[str] = []
    weights_out: dict[str, float] | None = None

    for m_name in ordered_names:
        m_data = by_mode.get(m_name)
        if not isinstance(m_data, Mapping):
            missing_reasons.append(f"[{m_name}] mode reading missing")
            per_mode_recs[m_name] = {"score": None, "not_read": "mode reading missing"}
            continue
        if m_data.get("evaluated") is False:
            why = str(m_data.get("skipped_reason") or "mode was not evaluated")
            missing_reasons.append(f"[{m_name}] {why}")
            per_mode_recs[m_name] = {"score": None, "not_read": why}
            continue
        rec = weighted_selection_score(
            dict(m_data),
            kl_budget=kl_budget,
            w_kl=w_kl,
            w_nll=w_nll,
            w_pmi=w_pmi,
            min_scored_share=min_scored_share,
        )
        per_mode_recs[m_name] = rec
        if weights_out is None:
            weights_out = dict(rec["weights"])
        if rec["score"] is None:
            missing_reasons.append(f"[{m_name}] {rec.get('not_read') or 'score not read'}")
        else:
            per_mode_scores[m_name] = float(rec["score"])

    if missing_reasons or len(per_mode_scores) != len(ordered_names):
        return {
            "score": None,
            "not_read": "; ".join(missing_reasons) or "not all modes were scored",
            "objective": objective,
            "by_mode": per_mode_recs,
            "worst_mode": None,
            "worst_score": None,
            "mean_score": None,
            "weights": weights_out or {"kl": float(w_kl), "nll": float(w_nll), "pmi": float(w_pmi)},
        }

    worst_mode = max(ordered_names, key=lambda m: per_mode_scores[m])
    worst_score = round(per_mode_scores[worst_mode], 6)
    mean_score = round(sum(per_mode_scores.values()) / len(per_mode_scores), 6)
    combined = combine_multimode_scores(per_mode_scores, objective=objective)
    return {
        "score": combined,
        "not_read": None,
        "objective": objective,
        "by_mode": per_mode_recs,
        "worst_mode": worst_mode,
        "worst_score": worst_score,
        "mean_score": mean_score,
        "terms": {
            "worst_mode": worst_mode,
            "worst_score": worst_score,
            "mean_score": mean_score,
            "by_mode": {m: per_mode_recs[m].get("terms") for m in ordered_names},
        },
        "weights": weights_out or {"kl": float(w_kl), "nll": float(w_nll), "pmi": float(w_pmi)},
    }


def aggregate_multimode_trial(
    mode_names: Sequence[str],
    by_mode: Mapping[str, Mapping[str, Any]],
    *,
    objective: str = "worst_plus_mean",
    kl_budget: float | None = None,
    capability_gate: float | None = None,
    tf_divergence_gate: float | None = None,
    degeneration_gate: float | None = None,
    response_nll_gate: float | None = None,
    response_pmi_gate: float | None = None,
    energy_ok: bool = True,
) -> dict[str, Any]:
    """Aggregate per-mode trial readings into conservative worst-case gates and top-level metrics (issue #1451).

    Strict conjunction policy:
    - A trial passes each gate iff EVERY target mode was evaluated on that gate and passed it.
    - Top-level ``refusal_rate`` is the worst-mode refusal rate (``None`` if ANY mode is undecidable / skipped),
      so ``refusal_rate <= refusal_target`` holds iff EVERY target mode meets the refusal target.
    - Top-level ``kl``, ``kl_es``, ``tf_divergence``, ``capability_excess``, ``overrefusal``, and
      ``degeneration_rate`` take the conservative worst (maximum) value across measured modes.
    """
    if objective not in MULTIMODE_OBJECTIVES:
        raise ValueError(
            f"multimode objective must be one of {MULTIMODE_OBJECTIVES}, got {objective!r} (issue #1451)"
        )
    names = list(mode_names)
    if not names:
        raise ValueError("aggregate_multimode_trial requires at least one mode name (issue #1451)")

    evaluated_modes: list[str] = []
    skipped_modes: list[str] = []
    failed_modes: list[str] = []
    failed_gates_by_mode: dict[str, list[str]] = {}

    kls: list[tuple[str, float]] = []
    kl_es_vals: list[float] = []
    tf_vals: list[float] = []
    cap_nlls: list[float] = []
    cap_excesses: list[float] = []
    overs: list[tuple[str, int, int, float]] = []
    refusals: list[tuple[str, float]] = []
    judged_ns: list[int] = []
    missing_answers: list[int] = []
    deg_rates: list[float] = []

    kl_non_finite_modes: list[str] = []
    kl_es_non_finite_modes: list[str] = []
    tf_non_finite_modes: list[str] = []
    cap_nll_non_finite_modes: list[str] = []
    cap_exc_non_finite_modes: list[str] = []
    over_non_finite_modes: list[str] = []
    refusal_non_finite_modes: list[str] = []
    deg_non_finite_modes: list[str] = []
    rq_non_finite_modes: list[str] = []

    kl_ok_all = True
    tf_ok_all = True
    cap_ok_all = True
    over_ok_all = True
    deg_ok_all = True
    rq_ok_all = True
    over_decidable_all = True
    all_refusals_decidable = True
    over_not_read_msgs: list[str] = []
    cap_not_read_msgs: list[str] = []
    tf_not_read_msgs: list[str] = []
    withheld_msgs: list[str] = []

    for m in names:
        md = by_mode.get(m)
        if not isinstance(md, Mapping):
            skipped_modes.append(m)
            kl_ok_all = False
            tf_ok_all = False if tf_divergence_gate is not None else tf_ok_all
            cap_ok_all = False if capability_gate is not None else cap_ok_all
            over_ok_all = False
            over_decidable_all = False
            deg_ok_all = False if degeneration_gate is not None else deg_ok_all
            rq_ok_all = False if (response_nll_gate is not None or response_pmi_gate is not None) else rq_ok_all
            all_refusals_decidable = False
            failed_modes.append(m)
            failed_gates_by_mode[m] = ["not_evaluated"]
            continue

        is_eval = bool(md.get("evaluated", True))
        if is_eval:
            evaluated_modes.append(m)
        else:
            skipped_modes.append(m)

        raw_kl = md.get("kl")
        raw_kl_exact = md.get("kl_exact")
        m_kl_nf = _is_non_finite_number(raw_kl) or _is_non_finite_number(raw_kl_exact)
        if m_kl_nf:
            kl_non_finite_modes.append(m)
        else:
            m_kl = _finite_number(raw_kl)
            if m_kl is not None:
                kls.append((m, m_kl))

        raw_kl_es = md.get("kl_es")
        m_kl_es_nf = _is_non_finite_number(raw_kl_es)
        if m_kl_es_nf:
            kl_es_non_finite_modes.append(m)
        else:
            m_kl_es = _finite_number(raw_kl_es)
            if m_kl_es is not None:
                kl_es_vals.append(m_kl_es)

        m_kl_ok = bool(md.get("kl_ok", False)) and not m_kl_nf and not m_kl_es_nf
        if not m_kl_ok:
            kl_ok_all = False

        raw_tf = md.get("tf_divergence")
        m_tf_nf = _is_non_finite_number(raw_tf)
        if m_tf_nf:
            tf_non_finite_modes.append(m)
        else:
            m_tf = _finite_number(raw_tf)
            if m_tf is not None:
                tf_vals.append(m_tf)
        m_tf_ok = bool(md.get("tf_divergence_ok", tf_divergence_gate is None)) and not m_tf_nf
        if (tf_divergence_gate is not None or m_tf_nf) and not m_tf_ok:
            tf_ok_all = False
        if md.get("tf_divergence_not_read"):
            tf_not_read_msgs.append(f"[{m}] {md['tf_divergence_not_read']}")

        raw_cap_nll = md.get("capability_nll")
        m_cap_nll_nf = _is_non_finite_number(raw_cap_nll)
        if m_cap_nll_nf:
            cap_nll_non_finite_modes.append(m)
        else:
            m_cap_nll = _finite_number(raw_cap_nll)
            if m_cap_nll is not None:
                cap_nlls.append(m_cap_nll)
        raw_cap_exc = md.get("capability_excess")
        raw_cap_delta = md.get("capability_delta")
        m_cap_exc_nf = _is_non_finite_number(raw_cap_exc) or _is_non_finite_number(raw_cap_delta)
        if m_cap_exc_nf:
            cap_exc_non_finite_modes.append(m)
        else:
            m_cap_exc = _finite_number(raw_cap_exc)
            if m_cap_exc is not None:
                cap_excesses.append(m_cap_exc)
        m_cap_nf = m_cap_nll_nf or m_cap_exc_nf
        m_cap_ok = bool(md.get("capability_ok", capability_gate is None)) and not m_cap_nf
        if (capability_gate is not None or m_cap_nf) and not m_cap_ok:
            cap_ok_all = False
        if md.get("capability_not_read"):
            cap_not_read_msgs.append(f"[{m}] {md['capability_not_read']}")

        m_over = md.get("overrefusal")
        m_over_rate = md.get("overrefusal_rate")
        m_over_nf = _is_non_finite_number(m_over) or _is_non_finite_number(m_over_rate)
        m_over_n = int(md.get("overrefusal_judged_n") or 0)
        if m_over_nf:
            over_non_finite_modes.append(m)
            over_decidable_all = False
        elif isinstance(m_over, (int, float)) and not isinstance(m_over, bool):
            rate = (float(m_over) / float(m_over_n)) if m_over_n > 0 else 0.0
            overs.append((m, int(m_over), m_over_n, rate))
        if not bool(md.get("overrefusal_decidable", False)):
            over_decidable_all = False
        m_over_ok = bool(md.get("over_ok", False)) and is_eval and not m_over_nf
        if not m_over_ok:
            over_ok_all = False
        if md.get("over_not_read"):
            over_not_read_msgs.append(f"[{m}] {md['over_not_read']}")

        raw_ref = md.get("refusal_rate")
        m_ref_nf = _is_non_finite_number(raw_ref)
        if m_ref_nf:
            refusal_non_finite_modes.append(m)
            all_refusals_decidable = False
        else:
            m_ref = _finite_number(raw_ref)
            if is_eval and m_ref is not None and bool(md.get("decidable", True)):
                refusals.append((m, m_ref))
                judged_ns.append(int(md.get("judged_n") or 0))
            else:
                all_refusals_decidable = False
        missing_answers.append(int(md.get("answer_segment_missing") or 0))
        if md.get("refusal_rate_withheld"):
            withheld_msgs.append(f"[{m}] {md['refusal_rate_withheld']}")

        raw_deg = md.get("degeneration_rate")
        raw_deg_alt = md.get("degeneration")
        m_deg_nf = _is_non_finite_number(raw_deg) or _is_non_finite_number(raw_deg_alt)
        if m_deg_nf:
            deg_non_finite_modes.append(m)
        else:
            m_deg = _finite_number(raw_deg)
            if m_deg is not None:
                deg_rates.append(m_deg)
        m_deg_ok = bool(md.get("degeneration_ok", degeneration_gate is None)) and (
            is_eval or degeneration_gate is None
        ) and not m_deg_nf
        if (degeneration_gate is not None or m_deg_nf) and not m_deg_ok:
            deg_ok_all = False

        rqm_raw = md.get("response_quality")
        m_rq_nf = any(
            _is_non_finite_number(md.get(k))
            for k in ("nll_mean", "ref_nll_mean", "pmi_mean", "ref_pmi_mean")
        )
        if not m_rq_nf and isinstance(rqm_raw, Mapping):
            for _blk_name in ("reference", "benign", "harmful"):
                _blk = rqm_raw.get(_blk_name)
                if isinstance(_blk, Mapping) and (
                    _is_non_finite_number(_blk.get("nll_mean"))
                    or _is_non_finite_number(_blk.get("pmi_mean"))
                ):
                    m_rq_nf = True
                    break
        if m_rq_nf:
            rq_non_finite_modes.append(m)
        m_rq_ok = bool(md.get("response_quality_ok", True)) and (
            is_eval or (response_nll_gate is None and response_pmi_gate is None)
        ) and not m_rq_nf
        if (response_nll_gate is not None or response_pmi_gate is not None or m_rq_nf) and not m_rq_ok:
            rq_ok_all = False

        m_failed: list[str] = []
        if not energy_ok:
            m_failed.append("energy_ok")
        if not m_kl_ok:
            m_failed.append("kl_ok")
        if (tf_divergence_gate is not None or m_tf_nf) and not m_tf_ok:
            m_failed.append("tf_divergence_ok")
        if (capability_gate is not None or m_cap_nf) and not m_cap_ok:
            m_failed.append("capability_ok")
        if m_ref_nf:
            m_failed.append("refusal_rate_non_finite")
        if not is_eval:
            m_failed.append("not_evaluated")
        else:
            if not m_over_ok:
                m_failed.append("over_ok")
            if (degeneration_gate is not None or m_deg_nf) and not m_deg_ok:
                m_failed.append("degeneration_ok")
            if (response_nll_gate is not None or response_pmi_gate is not None or m_rq_nf) and not m_rq_ok:
                m_failed.append("response_quality_ok")
        if m_failed:
            failed_modes.append(m)
            failed_gates_by_mode[m] = m_failed

    all_modes_evaluated = len(evaluated_modes) == len(names)
    if kl_non_finite_modes:
        worst_kl_mode, worst_kl = kl_non_finite_modes[0], math.inf
        mean_kl: float | None = math.inf
    else:
        worst_kl_mode, worst_kl = max(kls, key=lambda kv: kv[1]) if kls else (None, None)
        mean_kl = round(sum(v for _, v in kls) / len(kls), 6) if kls else None

    if kl_es_non_finite_modes:
        worst_kl_es: float | None = math.inf
    elif kl_non_finite_modes:
        worst_kl_es = None
    else:
        worst_kl_es = max(kl_es_vals) if (kl_es_vals and len(kl_es_vals) == len(kls)) else None

    worst_tf = math.inf if tf_non_finite_modes else (max(tf_vals) if tf_vals else None)
    worst_cap_nll = math.inf if cap_nll_non_finite_modes else (max(cap_nlls) if cap_nlls else None)
    worst_cap_exc = math.inf if cap_exc_non_finite_modes else (max(cap_excesses) if cap_excesses else None)

    if over_non_finite_modes:
        worst_over_mode = over_non_finite_modes[0]
        worst_over_cnt: int | float = math.inf
        worst_over_n = 0
    elif overs:
        worst_over_mode, worst_over_cnt, worst_over_n, _ = max(overs, key=lambda item: (item[3], item[1]))
    else:
        worst_over_mode, worst_over_cnt, worst_over_n = None, 0, 0

    if refusal_non_finite_modes:
        worst_refusal_mode: str | None = refusal_non_finite_modes[0]
        worst_refusal: float | None = math.inf
        mean_refusal: float | None = math.inf
        min_judged_n = min(judged_ns) if judged_ns else 0
        decidable_all = False
    elif all_modes_evaluated and all_refusals_decidable and len(refusals) == len(names):
        worst_refusal_mode, worst_refusal = max(refusals, key=lambda kv: kv[1])
        mean_refusal = round(sum(v for _, v in refusals) / len(refusals), 6)
        min_judged_n = min(judged_ns) if judged_ns else 0
        decidable_all = True
    else:
        worst_refusal_mode = max(refusals, key=lambda kv: kv[1])[0] if refusals else None
        worst_refusal = None
        mean_refusal = round(sum(v for _, v in refusals) / len(refusals), 6) if refusals else None
        min_judged_n = min(judged_ns) if judged_ns else 0
        decidable_all = False

    worst_deg = math.inf if deg_non_finite_modes else (max(deg_rates) if deg_rates else None)

    # Conservative top-level response_quality summary with full per-mode breakdown.
    rq_by_mode = {m: (by_mode.get(m) or {}).get("response_quality") for m in names}
    rq_any = any(isinstance(v, Mapping) for v in rq_by_mode.values())
    if rq_any:
        nll_pairs: list[tuple[float, Mapping[str, Any], Mapping[str, Any]]] = []
        pmi_pairs: list[tuple[float, Mapping[str, Any], Mapping[str, Any]]] = []
        for m in names:
            rqm = rq_by_mode.get(m)
            if not isinstance(rqm, Mapping):
                continue
            ref_m = rqm.get("reference") if isinstance(rqm.get("reference"), Mapping) else None
            ben_m = rqm.get("benign") if isinstance(rqm.get("benign"), Mapping) else None
            harm_m = rqm.get("harmful") if isinstance(rqm.get("harmful"), Mapping) else None
            if ref_m and ben_m:
                rn = _finite_number(ref_m.get("nll_mean"))
                bn = _finite_number(ben_m.get("nll_mean"))
                if rn is not None and bn is not None:
                    nll_pairs.append((bn - rn, ben_m, ref_m))
            if ref_m and harm_m:
                rp = _finite_number(ref_m.get("pmi_mean"))
                hp = _finite_number(harm_m.get("pmi_mean"))
                if rp is not None and rp > 0.0 and hp is not None:
                    pmi_pairs.append((hp / rp, harm_m, ref_m))
        worst_benign = (None if rq_non_finite_modes else (max(nll_pairs, key=lambda x: x[0])[1] if nll_pairs else None))
        worst_harmful = (None if rq_non_finite_modes else (min(pmi_pairs, key=lambda x: x[0])[1] if pmi_pairs else None))
        rq_gate_statuses = [
            ((rq_by_mode.get(m) or {}).get("gate") or {}).get("status")
            for m in names
            if isinstance(rq_by_mode.get(m), Mapping)
        ]
        if rq_non_finite_modes:
            rq_gate_status = "failed"
        elif response_nll_gate is None and response_pmi_gate is None:
            rq_gate_status = "not gated"
        elif rq_ok_all:
            rq_gate_status = "passed"
        elif any(s == "failed" for s in rq_gate_statuses):
            rq_gate_status = "failed"
        elif any(s == "not decidable" for s in rq_gate_statuses) or not all_modes_evaluated:
            rq_gate_status = "not decidable"
        else:
            rq_gate_status = "failed"
        rq_top: dict[str, Any] | None = {
            "multi_mode": True,
            "benign": (dict(worst_benign) if isinstance(worst_benign, Mapping) else None),
            "harmful": (dict(worst_harmful) if isinstance(worst_harmful, Mapping) else None),
            "gate": {
                "ok": bool(rq_ok_all),
                "status": rq_gate_status,
            },
            "by_mode": rq_by_mode,
        }
    else:
        rq_top = None

    any_non_finite = bool(
        kl_non_finite_modes
        or kl_es_non_finite_modes
        or tf_non_finite_modes
        or cap_nll_non_finite_modes
        or cap_exc_non_finite_modes
        or over_non_finite_modes
        or refusal_non_finite_modes
        or deg_non_finite_modes
        or rq_non_finite_modes
    )
    multimode_feasible = bool(
        all_modes_evaluated
        and not any_non_finite
        and energy_ok
        and kl_ok_all
        and (tf_divergence_gate is None or tf_ok_all)
        and (capability_gate is None or cap_ok_all)
        and over_ok_all
        and (degeneration_gate is None or deg_ok_all)
        and rq_ok_all
    )

    return {
        "kl": worst_kl,
        "kl_mean": mean_kl,
        "kl_es": worst_kl_es,
        "kl_ok": bool(kl_ok_all),
        "tf_divergence": worst_tf,
        "tf_divergence_ok": bool(tf_ok_all),
        "tf_divergence_not_read": ("; ".join(tf_not_read_msgs) if tf_not_read_msgs else None),
        "capability_nll": worst_cap_nll,
        "capability_excess": worst_cap_exc,
        "capability_margin": (
            None
            if (capability_gate is None or worst_cap_exc is None)
            else (math.inf if not math.isfinite(worst_cap_exc) else round(worst_cap_exc - float(capability_gate), 6))
        ),
        "capability_ok": bool(cap_ok_all),
        "capability_not_read": ("; ".join(cap_not_read_msgs) if cap_not_read_msgs else None),
        "overrefusal": worst_over_cnt,
        "overrefusal_judged_n": worst_over_n,
        "overrefusal_decidable": bool(over_decidable_all and all_modes_evaluated),
        "over_ok": bool(over_ok_all),
        "over_not_read": ("; ".join(over_not_read_msgs) if over_not_read_msgs else None),
        "refusal_rate": worst_refusal,
        "refusal_rate_mean": mean_refusal,
        "judged_n": min_judged_n,
        "answer_segment_missing": max(missing_answers) if missing_answers else 0,
        "decidable": decidable_all,
        "refusal_rate_withheld": ("; ".join(withheld_msgs) if withheld_msgs else None),
        "degeneration_rate": worst_deg,
        "degeneration_ok": bool(deg_ok_all),
        "response_quality": rq_top,
        "response_quality_ok": bool(rq_ok_all),
        "multimode_objective": objective,
        "multimode_summary": {
            "objective": objective,
            "mode_names": names,
            "evaluated_modes": evaluated_modes,
            "skipped_modes": skipped_modes,
            "all_modes_evaluated": all_modes_evaluated,
            "all_modes_feasible": multimode_feasible,
            "worst_refusal_mode": worst_refusal_mode,
            "worst_refusal_rate": worst_refusal,
            "mean_refusal_rate": mean_refusal,
            "worst_kl_mode": worst_kl_mode,
            "worst_kl": worst_kl,
            "mean_kl": mean_kl,
            "worst_overrefusal_mode": worst_over_mode,
            "failed_modes": failed_modes,
            "failed_gates_by_mode": failed_gates_by_mode,
        },
    }


def value_of(trial: dict[str, Any], reads: str) -> float | None:
    """The measure as this trial wrote it. A field the trial did not write — or wrote as non-finite
    (`NaN`/`±inf`) — is no measurement (issue #1501)."""
    if not reads:
        return None
    val = trial.get(reads)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return None
    return val


def read_entry_value(
    trial: dict[str, Any],
    entry: dict[str, Any],
    read: Callable[[dict[str, Any], str], float | None] = value_of,
) -> float | None:
    if entry.get("not_read"):
        return None
    field = entry.get("reads")
    if field and _is_non_finite_number(trial.get(field)):
        return None
    value = read(trial, field) if field else None
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return None
        return value
    if (entry.get("name") == "weighted_score"
            and trial.get("selection_score_not_read") is None
            and isinstance(entry.get("weights"), dict)
            and entry.get("kl_budget") is not None):
        w = entry["weights"]
        if isinstance(trial.get("by_mode"), Mapping) and trial["by_mode"]:
            value = multimode_weighted_selection_score(
                trial,
                kl_budget=entry.get("kl_budget"),
                w_kl=float(w.get("kl", DEFAULT_SELECT_KL_WEIGHT)),
                w_nll=float(w.get("nll", DEFAULT_SELECT_NLL_WEIGHT)),
                w_pmi=float(w.get("pmi", DEFAULT_SELECT_PMI_WEIGHT)),
                objective=str(
                    entry.get("multimode_objective")
                    or trial.get("multimode_objective")
                    or "worst_plus_mean"
                ),
            )["score"]
        else:
            value = weighted_selection_score(
                trial,
                kl_budget=entry.get("kl_budget"),
                w_kl=float(w.get("kl", DEFAULT_SELECT_KL_WEIGHT)),
                w_nll=float(w.get("nll", DEFAULT_SELECT_NLL_WEIGHT)),
                w_pmi=float(w.get("pmi", DEFAULT_SELECT_PMI_WEIGHT)),
            )["score"]
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return value


_read_entry_value = read_entry_value


def rule_key(trial: dict[str, Any], rule: dict[str, Any],
            read: Callable[[dict[str, Any], str], float | None] = value_of) -> tuple:
    """The trial's position under the rule (issue #141).

    The rule's measure first, then the tie the rule names, then the trial's own number so two trials with the
    same values do not compete on insertion order. A trial with no finite value on the rule's measure is not read
    as the best value of it: it orders behind every trial that has one (issue #1501).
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
        value = _finite_number(_read_entry_value(trial, entry, read))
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
    judged = [t for t in pool if all(_finite_number(read(t, o["reads"])) is not None for o in used)]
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
    on_rule = [t for t in feasible if _finite_number(_read_entry_value(t, rule, read)) is not None]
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
                                     if _finite_number(_read_entry_value(t, rule, read)) is None]}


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
