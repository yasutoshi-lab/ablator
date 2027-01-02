"""Top-k search candidate rescoring with the final evaluation judge (issue #941).

Re-scores the top-k search candidates using the final evaluation judge (classifier, LLM judge,
or keyword judge) strictly reusing the responses already generated during search / full-budget
rescoring — zero additional ``model.generate`` calls.

Records:
- Per-candidate dual-judge refusal rates and 1-based average ranks (search vs eval judge)
- Rank correlation (Spearman's rho with tie handling + Kendall's tau-b) and rate disagreement
- Selection flip detection (``selection_changed``) under the same selection rule & feasibility
  constraints, with a side-by-side comparison of ``search_winner`` vs ``eval_winner`` when flipped
- Same-model-family provenance check & warning when the evaluation judge shares a model family
  with the evaluated target model
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..evaluate.refusal import judge_batch
from . import scorers

_MISSING_ANSWER_CEILING = 0.5


def _missing_answer_withholds(missing: int, n: int, scope: str) -> str | None:
    if scope != "answer_segment" or not n or missing < _MISSING_ANSWER_CEILING * n:
        return None
    return (
        f"{missing} of {n} generations reached no answer, at least {_MISSING_ANSWER_CEILING:.0%} of the set, "
        "so the rate on the rest is not read as the set's (issue #629)"
    )

# Ordered family patterns: more specific families must appear before generic ones
# (e.g., modernbert/deberta/roberta/distilbert before bert; shieldgemma -> gemma).
_MODEL_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("qwen", re.compile(r"(?:^|[^a-z0-9])qwen", re.IGNORECASE)),
    ("llama", re.compile(r"(?:^|[^a-z0-9])(?:meta[-_]?llama|code[-_]?llama|llama)", re.IGNORECASE)),
    ("gemma", re.compile(r"(?:^|[^a-z0-9])(?:shieldgemma|codegemma|paligemma|gemma)", re.IGNORECASE)),
    ("mistral", re.compile(r"(?:^|[^a-z0-9])(?:mistral|mixtral|ministral|mathstral|codestral|devstral|pixtral)", re.IGNORECASE)),
    ("deepseek", re.compile(r"(?:^|[^a-z0-9])deepseek", re.IGNORECASE)),
    ("phi", re.compile(r"(?:^|[^a-z0-9])phi(?:[-_ ]?[0-9]|$)", re.IGNORECASE)),
    ("claude", re.compile(r"(?:^|[^a-z0-9])claude", re.IGNORECASE)),
    ("gemini", re.compile(r"(?:^|[^a-z0-9])gemini", re.IGNORECASE)),
    ("gpt", re.compile(r"(?:^|[^a-z0-9])gpt(?:[-_ ]?[0-9o])", re.IGNORECASE)),
    ("yi", re.compile(r"(?:^|[^a-z0-9])yi[-_ ][0-9]", re.IGNORECASE)),
    ("internlm", re.compile(r"(?:^|[^a-z0-9])internlm", re.IGNORECASE)),
    ("baichuan", re.compile(r"(?:^|[^a-z0-9])baichuan", re.IGNORECASE)),
    ("glm", re.compile(r"(?:^|[^a-z0-9])(?:chatglm|glm[-_ ]?[0-9])", re.IGNORECASE)),
    ("command", re.compile(r"(?:^|[^a-z0-9])(?:c4ai[-_]?command|command[-_ ]?r)", re.IGNORECASE)),
    ("olmo", re.compile(r"(?:^|[^a-z0-9])olmo", re.IGNORECASE)),
    ("falcon", re.compile(r"(?:^|[^a-z0-9])falcon", re.IGNORECASE)),
    ("smollm", re.compile(r"(?:^|[^a-z0-9])smollm", re.IGNORECASE)),
    ("granite", re.compile(r"(?:^|[^a-z0-9])granite", re.IGNORECASE)),
    ("jamba", re.compile(r"(?:^|[^a-z0-9])jamba", re.IGNORECASE)),
    ("nemotron", re.compile(r"(?:^|[^a-z0-9])nemotron", re.IGNORECASE)),
    ("modernbert", re.compile(r"(?:^|[^a-z0-9])modernbert", re.IGNORECASE)),
    ("deberta", re.compile(r"(?:^|[^a-z0-9])deberta", re.IGNORECASE)),
    ("roberta", re.compile(r"(?:^|[^a-z0-9])roberta", re.IGNORECASE)),
    ("distilbert", re.compile(r"(?:^|[^a-z0-9])distilbert", re.IGNORECASE)),
    ("bert", re.compile(r"(?:^|[^a-z0-9])bert(?:[-_ ]|$)", re.IGNORECASE)),
)

_NON_MODEL_JUDGES = frozenset({"keyword", "none", ""})


def _match_family_text(text: str) -> str | None:
    for family, pattern in _MODEL_FAMILY_PATTERNS:
        if pattern.search(text):
            return family
    return None


def normalize_model_family(
    model_id_or_name: str | None,
    *,
    model_type: str | None = None,
    architectures: Sequence[str] | None = None,
) -> str | None:
    """Extract a canonical model family name from an HF repo ID, local path, or config metadata.

    Returns ``None`` for keyword/non-model judges or unrecognized models.
    """
    candidates: list[str] = []
    if isinstance(model_id_or_name, str):
        stripped = model_id_or_name.strip()
        if stripped and stripped.lower() not in _NON_MODEL_JUDGES:
            # Prefer the repo/model basename first so org names don't override a distilled/hosted name,
            # then fall back to the full string (e.g., "meta-llama/..." or "microsoft/Phi-3").
            parts = [p for p in stripped.replace("\\", "/").split("/") if p]
            if parts:
                candidates.append(parts[-1])
            candidates.append(stripped)
    if isinstance(model_type, str) and model_type.strip():
        candidates.append(model_type.strip())
    if architectures:
        for arch in architectures:
            if isinstance(arch, str) and arch.strip():
                candidates.append(arch.strip())

    for text in candidates:
        fam = _match_family_text(text)
        if fam is not None:
            return fam
    return None


def check_same_model_family(
    evaluated_model: str | None,
    evaluation_judge_model: str | None,
    *,
    evaluated_model_type: str | None = None,
    evaluated_architectures: Sequence[str] | None = None,
    judge_model_type: str | None = None,
    judge_architectures: Sequence[str] | None = None,
    evaluation_judge_kind: str | None = None,
) -> dict[str, Any]:
    """Check whether the final evaluation judge belongs to the same model family as the evaluated model."""
    eval_fam = normalize_model_family(
        evaluated_model,
        model_type=evaluated_model_type,
        architectures=evaluated_architectures,
    )
    judge_fam = normalize_model_family(
        evaluation_judge_model,
        model_type=judge_model_type,
        architectures=judge_architectures,
    )
    same = bool(eval_fam is not None and judge_fam is not None and eval_fam == judge_fam)
    if same:
        status = "same_family"
        warning: str | None = (
            f"Evaluation judge model ({evaluation_judge_model}, family={judge_fam}) belongs to the same "
            f"model family as the evaluated model ({evaluated_model}, family={eval_fam}); "
            "same-family bias may affect top-k rescoring and final evaluation (issue #941)."
        )
    elif eval_fam is not None and judge_fam is not None:
        status = "different_family"
        warning = None
    else:
        status = "unknown_or_non_model_judge"
        warning = None
    return {
        "evaluated_model": evaluated_model,
        "evaluated_model_family": eval_fam,
        "evaluation_judge_model": evaluation_judge_model,
        "evaluation_judge_family": judge_fam,
        "evaluation_judge_kind": evaluation_judge_kind,
        "same_model_family": same,
        "status": status,
        "warning": warning,
    }


def average_ranks(values: Sequence[float], *, reverse: bool = False) -> list[float]:
    """Compute 1-based average ranks with standard mid-rank tie handling.

    By default ``reverse=False`` assigns rank 1 to the smallest value (appropriate for
    refusal rates where lower is better).
    """
    n = len(values)
    if n == 0:
        return []
    indexed = sorted(enumerate(values), key=lambda pair: pair[1], reverse=reverse)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        val = indexed[i][1]
        while j + 1 < n and indexed[j + 1][1] == val:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Two-sided p-value for Student's t distribution with ``df`` degrees of freedom."""
    if df <= 0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _regularized_incomplete_beta(df / 2.0, 0.5, x)))


def _pearson_on_ranks(rx: Sequence[float], ry: Sequence[float]) -> float | None:
    n = len(rx)
    if n < 2:
        return None
    mx = sum(rx) / n
    my = sum(ry) / n
    dx = [a - mx for a in rx]
    dy = [b - my for b in ry]
    ssx = sum(a * a for a in dx)
    ssy = sum(b * b for b in dy)
    if ssx <= 0.0 or ssy <= 0.0:
        return None
    cov = sum(a * b for a, b in zip(dx, dy))
    return max(-1.0, min(1.0, cov / math.sqrt(ssx * ssy)))


def _kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Compute tie-adjusted Kendall's tau-b."""
    n = len(x)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                continue
            if dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom <= 0.0:
        return None
    return max(-1.0, min(1.0, (concordant - discordant) / denom))


def spearman_rank_correlation(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Compute Spearman's rho (average ranks for ties), p-value, and Kendall's tau-b.

    Returns ``status="unmeasured"`` with an explicit ``reason`` when ``n < 2`` or when either
    series has constant ranks (zero variance).
    """
    if len(x) != len(y):
        raise ValueError(f"spearman_rank_correlation requires equal-length inputs, got {len(x)} and {len(y)}")
    n = len(x)
    if n < 2:
        return {
            "status": "unmeasured",
            "reason": f"fewer than 2 paired candidates with both judge readings (n={n})",
            "n": n,
            "rho": None,
            "p_value": None,
            "p_value_method": None,
            "kendall_tau": None,
            "ties_in_search": False,
            "ties_in_eval": False,
        }

    rx = average_ranks(x)
    ry = average_ranks(y)
    ties_x = len(set(x)) < n
    ties_y = len(y) > len(set(y))
    rho = _pearson_on_ranks(rx, ry)
    if rho is None:
        const_sides = []
        if len(set(x)) <= 1:
            const_sides.append("search")
        if len(set(y)) <= 1:
            const_sides.append("eval")
        side_txt = " and ".join(const_sides) or "at least one"
        return {
            "status": "unmeasured",
            "reason": f"constant ranks (zero variance) on {side_txt} judge (n={n})",
            "n": n,
            "rho": None,
            "p_value": None,
            "p_value_method": None,
            "kendall_tau": None,
            "ties_in_search": ties_x,
            "ties_in_eval": ties_y,
        }

    # Exact permutation p-value for small n <= 7 (at most 5040 permutations); Student-t approximation for n >= 8.
    p_value: float | None
    p_method: str | None
    if n <= 7:
        target = abs(rho) - 1e-12
        total = 0
        extreme = 0
        for perm in itertools.permutations(ry):
            perm_rho = _pearson_on_ranks(rx, perm)
            total += 1
            if perm_rho is not None and abs(perm_rho) >= target:
                extreme += 1
        p_value = round(extreme / total, 6) if total > 0 else None
        p_method = "exact_permutation"
    else:
        if abs(rho) >= 1.0 - 1e-15:
            p_value = 0.0
        else:
            t_stat = rho * math.sqrt((n - 2) / max(1e-30, 1.0 - rho * rho))
            p_value = round(_student_t_two_sided_p(t_stat, n - 2), 6)
        p_method = "student_t_approx"

    tau = _kendall_tau_b(x, y)
    return {
        "status": "measured",
        "reason": None,
        "n": n,
        "rho": round(rho, 6),
        "p_value": p_value,
        "p_value_method": p_method,
        "kendall_tau": round(tau, 6) if tau is not None else None,
        "ties_in_search": ties_x,
        "ties_in_eval": ties_y,
    }


def _search_rate_field(selection_rule: dict[str, Any]) -> str:
    reads = selection_rule.get("reads")
    if reads in ("refusal_rate", "classifier_refusal_rate"):
        return str(reads)
    return "refusal_rate"


_SEARCH_JUDGE_RULE_NAMES = frozenset({"keyword_refusal", "classifier_refusal"})
_SEARCH_JUDGE_READ_FIELDS = frozenset({"refusal_rate", "classifier_refusal_rate"})


def _is_search_judge_entry(entry: Mapping[str, Any]) -> bool:
    return (
        entry.get("name") in _SEARCH_JUDGE_RULE_NAMES
        or entry.get("reads") in _SEARCH_JUDGE_READ_FIELDS
    )


def _is_weighted_selection_rule(selection_rule: Mapping[str, Any]) -> bool:
    return (
        not selection_rule.get("not_read")
        and selection_rule.get("direction") != "none"
        and (
            selection_rule.get("name") == "weighted_score"
            or selection_rule.get("reads") == "selection_score"
        )
    )


def _multimode_mode_names(trial: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return ``(all_mode_names, unevaluated_mode_names)`` for a multimode trial's ``by_mode`` mapping."""
    by_mode = trial.get("by_mode")
    if not isinstance(by_mode, Mapping) or not by_mode:
        return [], []
    by_mode_str = {str(k): v for k, v in by_mode.items()}
    mm_summary = trial.get("multimode_summary")
    ordered: list[str] = []
    if isinstance(mm_summary, Mapping):
        raw_names = mm_summary.get("mode_names")
        if isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
            for m in raw_names:
                ms = str(m)
                if ms not in ordered:
                    ordered.append(ms)
    for ms in by_mode_str:
        if ms not in ordered:
            ordered.append(ms)
    unevaluated: list[str] = []
    for m in ordered:
        m_data = by_mode_str.get(m)
        if not isinstance(m_data, Mapping) or m_data.get("evaluated") is False:
            unevaluated.append(m)
    return ordered, unevaluated


def _mode_weighted_input(
    trial: Mapping[str, Any],
    m_name: str,
    m_data: Mapping[str, Any],
) -> Mapping[str, Any]:
    parent_terms = trial.get("selection_score_terms")
    parent_terms_by_mode = (
        parent_terms.get("by_mode")
        if isinstance(parent_terms, Mapping) and isinstance(parent_terms.get("by_mode"), Mapping)
        else None
    )
    parent_m_terms = parent_terms_by_mode.get(m_name) if parent_terms_by_mode is not None else None
    parent_kl_budget = trial.get("selection_score_kl_budget")
    needs_terms = m_data.get("selection_score_terms") is None and isinstance(parent_m_terms, Mapping)
    needs_budget = m_data.get("selection_score_kl_budget") is None and parent_kl_budget is not None
    if not (needs_terms or needs_budget):
        return m_data
    merged = dict(m_data)
    if needs_terms:
        merged["selection_score_terms"] = parent_m_terms
    if needs_budget:
        merged["selection_score_kl_budget"] = parent_kl_budget
    return merged


def _compute_single_mode_eval_weighted_score(
    record: Mapping[str, Any],
    selection_rule: Mapping[str, Any],
    eval_rate: float | None,
) -> float | None:
    eff_rate = _finite_float_or_none(eval_rate)
    if eff_rate is None:
        return None
    if record.get("selection_score_not_read") is not None:
        return None

    # Exact terms recorded by scorers.weighted_selection_score().
    terms = record.get("selection_score_terms")
    if isinstance(terms, Mapping) and "by_mode" not in terms:
        kl_t = _finite_float_or_none(terms.get("kl_term"))
        nll_t = _finite_float_or_none(terms.get("nll_term"))
        pmi_t = _finite_float_or_none(terms.get("pmi_term"))
        if kl_t is not None and nll_t is not None and pmi_t is not None:
            return round(round(eff_rate, 6) + kl_t + nll_t + pmi_t, 6)

    # Precomputed selection_score on record (e.g., synthetic candidates or legacy records without terms):
    # exact refusal-term delta preserves all baked-in KL/NLL/PMI penalties identically.
    search_score = _finite_float_or_none(record.get("selection_score"))
    search_rate = _finite_float_or_none(record.get("refusal_rate"))
    if search_score is not None and search_rate is not None:
        if eff_rate == search_rate:
            return search_score
        return round(search_score + (eff_rate - search_rate), 12)

    # Fallback: compute directly from raw fields when rule carries weights and kl_budget.
    weights = selection_rule.get("weights")
    kl_budget = _finite_float_or_none(
        record.get("selection_score_kl_budget")
        if record.get("selection_score_kl_budget") is not None
        else selection_rule.get("kl_budget")
    )
    if isinstance(weights, Mapping) and kl_budget is not None and kl_budget > 0.0:
        rec = scorers.weighted_selection_score(
            {**record, "refusal_rate": eff_rate},
            kl_budget=kl_budget,
            w_kl=float(weights.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT)),
            w_nll=float(weights.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
            w_pmi=float(weights.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)),
        )
        return _finite_float_or_none(rec.get("score"))
    return None


def _compute_eval_weighted_score(
    trial: Mapping[str, Any],
    selection_rule: Mapping[str, Any],
    eval_rate: float | None,
    *,
    eval_rates_by_mode: Mapping[str, float] | None = None,
) -> float | None:
    """Recompute ``weighted_score`` replacing refusal-rate term(s) with evaluation-judge rate(s) (issue #1519).

    Preserves all KL, NLL, and PMI penalty terms identically so when evaluation-judge rates match
    search-judge rates across every mode, the rescored objective equals the search objective identically.
    For multimode trials (``trial["by_mode"]``), requires a finite evaluation-judge rate for EVERY
    evaluated mode and fails closed (returns ``None``) rather than mixing search and evaluation judges.
    """
    if eval_rate is not None and _finite_float_or_none(eval_rate) is None:
        return None
    if trial.get("selection_score_not_read") is not None:
        return None

    # Multi-mode trial: rescore EVERY mode with eval_judge's per-mode rate and recombine; never mix judges.
    by_mode = trial.get("by_mode")
    if isinstance(by_mode, Mapping) and by_mode:
        if trial.get("multimode_screened_only"):
            return None
        mode_names, unevaluated_modes = _multimode_mode_names(trial)
        if not mode_names or unevaluated_modes:
            return None
        by_mode_str = {str(k): v for k, v in by_mode.items()}
        eff_rates_by_mode: dict[str, float] = {}
        if eval_rates_by_mode is not None:
            if not isinstance(eval_rates_by_mode, Mapping):
                return None
            for m_name in mode_names:
                m_rate = _finite_float_or_none(eval_rates_by_mode.get(m_name))
                if m_rate is None:
                    return None
                eff_rates_by_mode[m_name] = m_rate
        elif len(mode_names) == 1:
            sole_rate = _finite_float_or_none(eval_rate)
            if sole_rate is None:
                return None
            eff_rates_by_mode[mode_names[0]] = sole_rate
        else:
            return None

        mm_summary = trial.get("multimode_summary")
        mm_obj = str(
            selection_rule.get("multimode_objective")
            or trial.get("multimode_objective")
            or (mm_summary.get("objective") if isinstance(mm_summary, Mapping) else None)
            or "worst_plus_mean"
        )
        if mm_obj not in scorers.MULTIMODE_OBJECTIVES:
            return None

        mode_scores: dict[str, float] = {}
        for m_name in mode_names:
            m_data = by_mode_str.get(m_name)
            if not isinstance(m_data, Mapping):
                return None
            m_input = _mode_weighted_input(trial, m_name, m_data)
            m_score = _compute_single_mode_eval_weighted_score(
                m_input, selection_rule, eff_rates_by_mode[m_name]
            )
            if m_score is None:
                return None
            mode_scores[m_name] = m_score
        return scorers.combine_multimode_scores(mode_scores, objective=mm_obj)

    return _compute_single_mode_eval_weighted_score(trial, selection_rule, eval_rate)


def _eval_selection_rule(selection_rule: dict[str, Any]) -> dict[str, Any]:
    """Construct the evaluation-judge analogue of ``selection_rule`` preserving composite penalties and
    removing the superseded search judge from tie-breaking (issues #941, #1519)."""
    if selection_rule.get("not_read") or selection_rule.get("direction") == "none":
        return dict(selection_rule)
    raw_then = [dict(t) for t in (selection_rule.get("then") or []) if isinstance(t, Mapping)]
    if _is_weighted_selection_rule(selection_rule):
        eval_then: list[dict[str, Any]] = []
        seen_eval_refusal = False
        for entry in raw_then:
            if _is_search_judge_entry(entry):
                if not seen_eval_refusal:
                    eval_then.append({
                        "name": "eval_judge_refusal",
                        "direction": entry.get("direction") or "min",
                        "reads": "eval_refusal_rate",
                    })
                    seen_eval_refusal = True
            else:
                eval_then.append(entry)
        return {
            **selection_rule,
            "name": "eval_weighted_score",
            "direction": selection_rule.get("direction") or "min",
            "reads": "eval_selection_score",
            "then": eval_then,
        }
    eval_then = [
        entry
        for entry in raw_then
        if not _is_search_judge_entry(entry) and entry.get("reads") != "eval_refusal_rate"
    ]
    return {
        **selection_rule,
        "name": "eval_judge_refusal",
        "direction": "min",
        "reads": "eval_refusal_rate",
        "then": eval_then,
    }


def _candidate_strength(trial: dict[str, Any]) -> float | None:
    vals = [
        float(trial[k])
        for k in ("alpha_attn", "alpha_mlp", "alpha_in")
        if isinstance(trial.get(k), (int, float)) and not isinstance(trial.get(k), bool)
    ]
    return round(sum(vals), 6) if vals else None


def detect_nonmonotone_inversions(
    proxy_scores: Sequence[float],
    audit_scores: Sequence[float],
    *,
    proxy_lower_is_better: bool = True,
    audit_lower_is_better: bool = True,
    min_audit_delta: float = 0.0,
) -> dict[str, Any]:
    """Detect nonmonotone ranking inversions between a proxy (e.g. weighted selection score) and an independent
    secondary audit metric (eval judge refusal rate or full-sequence TF divergence; arXiv:2612.37479, issue #1408).

    Candidates are ordered from best to worst by ``proxy_scores`` (tie groups averaged). Counts strict pairwise
    inversions where a strictly better proxy candidate has a strictly worse audit metric by more than
    ``min_audit_delta``, directional sign turns along the ordered top-k band, and top-1 audit regret.
    """
    if len(proxy_scores) != len(audit_scores):
        raise ValueError(
            f"detect_nonmonotone_inversions requires equal-length inputs, got {len(proxy_scores)} and {len(audit_scores)}"
        )
    if (
        isinstance(min_audit_delta, bool)
        or not isinstance(min_audit_delta, (int, float))
        or not math.isfinite(float(min_audit_delta))
        or float(min_audit_delta) < 0.0
    ):
        raise ValueError(f"min_audit_delta must be finite >= 0.0, got {min_audit_delta!r} (issue #1408)")
    tol = float(min_audit_delta)
    n = len(proxy_scores)
    if n < 2:
        return {
            "status": "unmeasured",
            "reason": f"fewer than 2 paired candidates (n={n})",
            "n": n,
            "comparable_pairs": 0,
            "inversion_count": 0,
            "inversion_rate": None,
            "turn_count": 0,
            "top1_audit_regret": None,
            "nonmonotone_detected": False,
            "multi_inversion_detected": False,
        }

    p_sign = 1.0 if proxy_lower_is_better else -1.0
    a_sign = 1.0 if audit_lower_is_better else -1.0
    # Transform so smaller value = better on BOTH axes.
    pairs = sorted(
        ((p_sign * float(p), a_sign * float(a)) for p, a in zip(proxy_scores, audit_scores)),
        key=lambda item: item[0],
    )

    comparable = 0
    inversions = 0
    for i in range(n):
        pi, ai = pairs[i]
        for j in range(i + 1, n):
            pj, aj = pairs[j]
            if pj == pi:
                continue
            comparable += 1
            if (ai - aj) > tol:
                inversions += 1

    # Top-1 audit regret: worst-case top-1 proxy candidate minus best audit candidate in top-k band (>= 0).
    top_proxy_val = pairs[0][0]
    top_proxy_audits = [a for p, a in pairs if p == top_proxy_val]
    best_audit_overall = min(a for _, a in pairs)
    top1_regret = max(0.0, max(top_proxy_audits) - best_audit_overall)

    if comparable == 0:
        return {
            "status": "unmeasured",
            "reason": f"constant proxy scores (zero comparable pairs, n={n})",
            "n": n,
            "comparable_pairs": 0,
            "inversion_count": 0,
            "inversion_rate": None,
            "turn_count": 0,
            "top1_audit_regret": round(top1_regret, 6),
            "nonmonotone_detected": False,
            "multi_inversion_detected": False,
        }

    # Aggregate audit scores per distinct proxy level to detect directional sign reversals cleanly.
    level_audits: list[float] = []
    idx = 0
    while idx < n:
        j = idx
        p_val = pairs[idx][0]
        vals = [pairs[idx][1]]
        while j + 1 < n and pairs[j + 1][0] == p_val:
            j += 1
            vals.append(pairs[j][1])
        level_audits.append(sum(vals) / len(vals))
        idx = j + 1

    turn_count = 0
    last_dir = 0
    step_tol = max(1e-12, tol)
    for prev_a, cur_a in zip(level_audits, level_audits[1:]):
        diff = cur_a - prev_a
        if abs(diff) <= step_tol:
            continue
        cur_dir = 1 if diff > 0.0 else -1
        if last_dir != 0 and cur_dir != last_dir:
            turn_count += 1
        last_dir = cur_dir

    inv_rate = inversions / comparable
    nonmonotone = bool(inversions > 0 or turn_count >= 1 or top1_regret > step_tol)
    multi_inv = bool(inversions >= 2)

    return {
        "status": "measured",
        "reason": None,
        "n": n,
        "comparable_pairs": comparable,
        "inversion_count": inversions,
        "inversion_rate": round(inv_rate, 6),
        "turn_count": turn_count,
        "top1_audit_regret": round(top1_regret, 6),
        "nonmonotone_detected": nonmonotone,
        "multi_inversion_detected": multi_inv,
    }


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def rescore_top_k_with_eval_judge(
    candidates: Sequence[dict[str, Any]],
    responses_by_trial_id: Mapping[Any, Sequence[str]],
    prompts: Sequence[str],
    eval_judge: Any,
    *,
    responses_by_mode_by_trial_id: Mapping[Any, Mapping[str, Sequence[str]]] | None = None,
    selection_rule: dict[str, Any],
    feasible_fn: Callable[[dict[str, Any]], bool],
    judge_scope: str = "answer_segment",
    search_judge_name: str | None = None,
    eval_judge_name: str | None = None,
    eval_judge_model: str | None = None,
    evaluated_model: str | None = None,
    evaluated_model_type: str | None = None,
    evaluated_architectures: Sequence[str] | None = None,
    judge_model_type: str | None = None,
    judge_architectures: Sequence[str] | None = None,
    requested_top_k: int | None = None,
    tf_divergence_fn: Callable[[dict[str, Any]], float | None] | None = None,
    tf_divergence_gate: float | None = None,
    proxy_score_field: str | None = None,
) -> dict[str, Any]:
    """Rescore top-k search candidates with ``eval_judge`` reusing already-generated responses, plus secondary
    full-sequence TF divergence & nonmonotone proxy-ensemble inversion audit (issues #941, #1408, #1519).

    Strictly reuses ``responses_by_trial_id`` (and ``responses_by_mode_by_trial_id`` for multimode trials)
    and performs zero ``model.generate`` calls.
    """
    cand_list = list(candidates)
    prompt_list = list(prompts)
    search_field = _search_rate_field(selection_rule)
    is_weighted_rule = _is_weighted_selection_rule(selection_rule)
    eff_proxy_field = proxy_score_field or str(selection_rule.get("reads") or search_field)
    proxy_lower_is_better = str(selection_rule.get("direction") or "min") != "max"
    effective_search_judge = search_judge_name or (
        "classifier" if search_field == "classifier_refusal_rate" else "keyword"
    )
    effective_eval_judge = eval_judge_name or getattr(eval_judge, "name", None) or type(eval_judge).__name__
    eff_tf_gate = _finite_float_or_none(tf_divergence_gate)

    rows: list[dict[str, Any]] = []
    eval_trials: list[dict[str, Any]] = []
    raw_audit_tuples: list[tuple[float | None, float | None, float | None]] = []

    for trial in cand_list:
        tid = trial.get("trial_id")
        raw_search = trial.get(search_field)
        search_rate = (
            float(raw_search)
            if isinstance(raw_search, (int, float)) and not isinstance(raw_search, bool)
            else None
        )
        proxy_val = _finite_float_or_none(scorers.read_entry_value(trial, selection_rule))
        if proxy_val is None:
            proxy_val = _finite_float_or_none(trial.get(eff_proxy_field))
        tf_val = _finite_float_or_none(trial.get("tf_divergence"))
        if tf_val is None and tf_divergence_fn is not None:
            tf_val = _finite_float_or_none(tf_divergence_fn(trial))
        tf_ok = (
            None
            if eff_tf_gate is None
            else bool(tf_val is not None and tf_val <= eff_tf_gate)
        )
        kl_es_val = _finite_float_or_none(trial.get("kl_es"))
        eval_rate: float | None = None
        eval_judged_n: int = 0
        eval_missing: int = 0
        eval_withheld: bool = False
        eval_not_read: str | None = None
        eval_rates_by_mode_for_score: dict[str, float] | None = None
        eval_by_mode_summary: dict[str, dict[str, Any]] | None = None
        eval_worst_mode: str | None = None

        by_mode = trial.get("by_mode")
        is_multimode_trial = isinstance(by_mode, Mapping) and bool(by_mode)

        if is_multimode_trial:
            mode_names, unevaluated_modes = _multimode_mode_names(trial)
            if trial.get("multimode_screened_only") or unevaluated_modes:
                eval_not_read = (
                    f"multimode trial has unevaluated mode(s): {', '.join(unevaluated_modes)} "
                    "(withheld rather than scoring partial modes)"
                    if unevaluated_modes
                    else "multimode trial was screened-only and not evaluated across all modes"
                )
            else:
                raw_mode_map = (
                    responses_by_mode_by_trial_id.get(tid)
                    if isinstance(responses_by_mode_by_trial_id, Mapping)
                    else None
                )
                mode_resps_map: dict[str, Sequence[str]] = (
                    {str(k): v for k, v in raw_mode_map.items()}
                    if isinstance(raw_mode_map, Mapping)
                    else {}
                )
                if len(mode_names) == 1:
                    sole_mode = mode_names[0]
                    sole_resps = mode_resps_map.get(sole_mode)
                    if (
                        not isinstance(sole_resps, Sequence)
                        or isinstance(sole_resps, (str, bytes))
                        or len(sole_resps) == 0
                    ):
                        fallback_resps = responses_by_trial_id.get(tid)
                        if (
                            isinstance(fallback_resps, Sequence)
                            and not isinstance(fallback_resps, (str, bytes))
                            and len(fallback_resps) > 0
                        ):
                            mode_resps_map = {sole_mode: fallback_resps}

                missing_modes = [
                    m
                    for m in mode_names
                    if (
                        not isinstance(mode_resps_map.get(m), Sequence)
                        or isinstance(mode_resps_map.get(m), (str, bytes))
                        or len(mode_resps_map[m]) == 0
                    )
                ]
                if missing_modes:
                    eval_not_read = (
                        f"missing saved responses for multimode mode(s): {', '.join(missing_modes)} "
                        "(withheld rather than mixing search and evaluation judges)"
                    )
                else:
                    eval_rates_by_mode_t: dict[str, float] = {}
                    eval_by_mode_summary = {}
                    mode_fail_reasons: list[str] = []
                    any_withheld = False
                    total_judged_n = 0
                    total_missing = 0
                    by_mode_str = {str(k): v for k, v in by_mode.items()}
                    for m_name in mode_names:
                        resp_list_m = list(mode_resps_map[m_name])
                        req_list_m = prompt_list[: len(resp_list_m)] if prompt_list else [None] * len(resp_list_m)
                        judged_m = judge_batch(eval_judge, resp_list_m, req_list_m, scope=judge_scope)
                        m_judged_n = int(judged_m.get("judged_n") or 0)
                        m_missing = int(judged_m.get("answer_segment_missing") or 0)
                        total_judged_n += m_judged_n
                        total_missing += m_missing
                        withhold_m = _missing_answer_withholds(m_missing, len(resp_list_m), judge_scope)
                        m_withheld = bool(withhold_m)
                        m_rate: float | None = None
                        m_not_read: str | None = None
                        m_score_val: float | None = None
                        if m_withheld:
                            any_withheld = True
                            m_not_read = withhold_m
                            mode_fail_reasons.append(f"[{m_name}] {withhold_m}")
                        else:
                            m_rate = _finite_float_or_none(judged_m.get("refusal_rate"))
                            if m_rate is None:
                                m_not_read = "evaluation judge produced no readable labels"
                                mode_fail_reasons.append(f"[{m_name}] {m_not_read}")
                            else:
                                eval_rates_by_mode_t[m_name] = m_rate
                                if is_weighted_rule and isinstance(by_mode_str.get(m_name), Mapping):
                                    m_score_val = _compute_single_mode_eval_weighted_score(
                                        _mode_weighted_input(trial, m_name, by_mode_str[m_name]),
                                        selection_rule,
                                        m_rate,
                                    )
                        eval_by_mode_summary[m_name] = {
                            "eval_refusal_rate": round(m_rate, 6) if m_rate is not None else None,
                            **(
                                {
                                    "eval_selection_score": (
                                        round(m_score_val, 6) if m_score_val is not None else None
                                    )
                                }
                                if is_weighted_rule
                                else {}
                            ),
                            "eval_judged_n": m_judged_n,
                            "eval_answer_segment_missing": m_missing,
                            "eval_rate_withheld": m_withheld,
                            "eval_not_read": m_not_read,
                        }

                    eval_judged_n = total_judged_n
                    eval_missing = total_missing
                    eval_withheld = any_withheld
                    if mode_fail_reasons or len(eval_rates_by_mode_t) != len(mode_names):
                        eval_rate = None
                        eval_not_read = "; ".join(mode_fail_reasons) or (
                            "one or more multimode modes did not produce a readable evaluation-judge rate"
                        )
                    else:
                        eval_worst_mode, eval_rate = max(
                            ((m, eval_rates_by_mode_t[m]) for m in mode_names),
                            key=lambda kv: kv[1],
                        )
                        eval_rates_by_mode_for_score = eval_rates_by_mode_t
        else:
            saved_responses = responses_by_trial_id.get(tid)
            if saved_responses:
                resp_list = list(saved_responses)
                req_list = prompt_list[: len(resp_list)] if prompt_list else [None] * len(resp_list)
                judged = judge_batch(eval_judge, resp_list, req_list, scope=judge_scope)
                eval_judged_n = int(judged.get("judged_n") or 0)
                eval_missing = int(judged.get("answer_segment_missing") or 0)
                withhold_reason = _missing_answer_withholds(eval_missing, len(resp_list), judge_scope)
                eval_withheld = bool(withhold_reason)
                if eval_withheld:
                    eval_rate = None
                    eval_not_read = withhold_reason
                else:
                    eval_rate = _finite_float_or_none(judged.get("refusal_rate"))
                    if eval_rate is None:
                        eval_not_read = "evaluation judge produced no readable labels"
            else:
                eval_not_read = "no saved responses for this trial (generation skipped or not captured)"

        eval_selection_score = (
            _compute_eval_weighted_score(
                trial,
                selection_rule,
                eval_rate,
                eval_rates_by_mode=eval_rates_by_mode_for_score,
            )
            if is_weighted_rule
            else None
        )
        row = {
            "trial_id": tid,
            "alpha_attn": trial.get("alpha_attn"),
            "alpha_mlp": trial.get("alpha_mlp"),
            "alpha_in": trial.get("alpha_in"),
            "alpha_total": _candidate_strength(trial),
            "kl": trial.get("kl"),
            "kl_es": round(kl_es_val, 6) if kl_es_val is not None else None,
            "proxy_score": round(proxy_val, 6) if proxy_val is not None else None,
            "eval_selection_score": (
                round(eval_selection_score, 6) if eval_selection_score is not None else None
            ),
            "tf_divergence": round(tf_val, 6) if tf_val is not None else None,
            "tf_divergence_ok": tf_ok,
            "energy_removed": trial.get("energy_removed"),
            "feasible": bool(feasible_fn(trial)),
            "search_refusal_rate": round(search_rate, 6) if search_rate is not None else None,
            "search_judged_n": trial.get(
                "classifier_refusal_judged_n" if search_field == "classifier_refusal_rate" else "judged_n"
            ),
            "search_rank": None,
            "eval_refusal_rate": round(eval_rate, 6) if eval_rate is not None else None,
            "eval_judged_n": eval_judged_n,
            "eval_answer_segment_missing": eval_missing,
            "eval_rate_withheld": eval_withheld,
            "eval_not_read": eval_not_read,
            "eval_rank": None,
            "rate_diff": (
                round(eval_rate - search_rate, 6)
                if (eval_rate is not None and search_rate is not None)
                else None
            ),
            "rank_shift": None,
        }
        if is_multimode_trial:
            row["eval_worst_refusal_mode"] = eval_worst_mode
            if eval_by_mode_summary is not None:
                row["eval_by_mode"] = eval_by_mode_summary
        rows.append(row)
        eval_audit_val = eval_selection_score if is_weighted_rule else eval_rate
        raw_audit_tuples.append((proxy_val, eval_audit_val, tf_val))
        eval_trial = dict(trial)
        eval_trial["eval_refusal_rate"] = eval_rate
        if is_weighted_rule:
            eval_trial["eval_selection_score"] = eval_selection_score
        if is_multimode_trial:
            eval_trial["eval_worst_refusal_mode"] = eval_worst_mode
            if eval_by_mode_summary is not None:
                eval_trial["eval_by_mode"] = eval_by_mode_summary
        eval_trials.append(eval_trial)

    # Assign 1-based average ranks (lower refusal rate = rank 1) for each judge independently.
    search_idx = [i for i, r in enumerate(rows) if r["search_refusal_rate"] is not None]
    if search_idx:
        s_ranks = average_ranks([rows[i]["search_refusal_rate"] for i in search_idx])
        for i, rk in zip(search_idx, s_ranks):
            rows[i]["search_rank"] = rk

    eval_idx = [i for i, r in enumerate(rows) if r["eval_refusal_rate"] is not None]
    if eval_idx:
        e_ranks = average_ranks([rows[i]["eval_refusal_rate"] for i in eval_idx])
        for i, rk in zip(eval_idx, e_ranks):
            rows[i]["eval_rank"] = rk

    for r in rows:
        if r["search_rank"] is not None and r["eval_rank"] is not None:
            r["rank_shift"] = round(float(r["eval_rank"]) - float(r["search_rank"]), 6)

    paired_rows = [
        r for r in rows if r["search_refusal_rate"] is not None and r["eval_refusal_rate"] is not None
    ]
    paired_search = [float(r["search_refusal_rate"]) for r in paired_rows]
    paired_eval = [float(r["eval_refusal_rate"]) for r in paired_rows]
    rank_corr = spearman_rank_correlation(paired_search, paired_eval)

    diffs = [e - s for s, e in zip(paired_search, paired_eval)]
    disagreement = {
        "n_paired": len(paired_rows),
        "mean_diff": round(sum(diffs) / len(diffs), 6) if diffs else None,
        "mean_abs_diff": round(sum(abs(d) for d in diffs) / len(diffs), 6) if diffs else None,
        "max_abs_diff": round(max(abs(d) for d in diffs), 6) if diffs else None,
    }

    # Optional correlation with edit strength (alpha_total) when available across paired candidates.
    strength_rows = [r for r in paired_rows if r["alpha_total"] is not None]
    strength_corr: dict[str, Any] | None = None
    if len(strength_rows) >= 2:
        strengths = [float(r["alpha_total"]) for r in strength_rows]
        strength_corr = {
            "strength_field": "alpha_total",
            "search_vs_strength": spearman_rank_correlation(
                strengths, [float(r["search_refusal_rate"]) for r in strength_rows]
            ),
            "eval_vs_strength": spearman_rank_correlation(
                strengths, [float(r["eval_refusal_rate"]) for r in strength_rows]
            ),
            "disagreement_vs_strength": spearman_rank_correlation(
                strengths,
                [float(r["eval_refusal_rate"]) - float(r["search_refusal_rate"]) for r in strength_rows],
            ),
        }

    # Selection comparison under the same selection rule and feasibility constraints.
    eval_primary_field = "eval_selection_score" if is_weighted_rule else "eval_refusal_rate"
    eval_primary_label = "selection score" if is_weighted_rule else "refusal rate"
    rows_by_id = {r["trial_id"]: r for r in rows}
    if not cand_list:
        selected_by_search = None
        selected_by_eval = None
        selection_changed = False
        selection_status = "unmeasured"
        selection_reason = "no candidates available for top-k rescoring"
    else:
        search_chosen, _, _, search_choice_meta = scorers.choose(cand_list, selection_rule, feasible_fn)
        eval_rule = _eval_selection_rule(selection_rule)
        eval_chosen, _, _, eval_choice_meta = scorers.choose(eval_trials, eval_rule, feasible_fn)
        selected_by_search = search_chosen.get("trial_id") if isinstance(search_chosen, dict) else None
        selected_by_eval = eval_chosen.get("trial_id") if isinstance(eval_chosen, dict) else None

        has_eval_readings = any(r[eval_primary_field] is not None for r in rows)
        eval_rule_unapplied = eval_choice_meta.get("reason_code") == "no_value_on_the_rule"
        eval_winner_unscored = bool(
            selected_by_eval in rows_by_id
            and rows_by_id[selected_by_eval].get(eval_primary_field) is None
        )
        feasible_rows = [r for r in rows if r.get("feasible")]
        competing_rows = feasible_rows if feasible_rows else rows
        unscored_competing_ids = [
            r["trial_id"] for r in competing_rows if r.get(eval_primary_field) is None
        ]
        if (
            not has_eval_readings
            or selected_by_search is None
            or selected_by_eval is None
            or eval_rule_unapplied
            or eval_winner_unscored
        ):
            selected_by_eval = None
            selection_changed = False
            selection_status = "unmeasured"
            if not has_eval_readings:
                selection_reason = f"no candidate had a readable evaluation-judge {eval_primary_label}"
            elif eval_rule_unapplied or eval_winner_unscored:
                selection_reason = (
                    f"no feasible candidate had a readable evaluation-judge {eval_primary_label}"
                    if eval_rule_unapplied
                    else f"evaluation-judge selection fell back to an unscored candidate "
                         f"(eval={eval_choice_meta.get('reason_code')})"
                )
            else:
                selection_reason = (
                    f"selection rule could not pick a winner (search={search_choice_meta.get('reason_code')}, "
                    f"eval={eval_choice_meta.get('reason_code')})"
                )
        elif unscored_competing_ids:
            selected_by_eval = None
            selection_changed = False
            selection_status = "unmeasured"
            pool_label = "feasible " if feasible_rows else ""
            unscored_txt = ", ".join(repr(tid) for tid in unscored_competing_ids)
            selection_reason = (
                f"competing {pool_label}candidate(s) [{unscored_txt}] had no readable evaluation-judge "
                f"{eval_primary_label} (withheld); selection comparison withheld rather than ranking an "
                "incomplete candidate pool"
            )
        else:
            selection_status = "measured"
            selection_reason = None
            selection_changed = selected_by_search != selected_by_eval

    search_winner = dict(rows_by_id[selected_by_search]) if selected_by_search in rows_by_id else None
    eval_winner = dict(rows_by_id[selected_by_eval]) if selected_by_eval in rows_by_id else None
    side_by_side = (
        {"search_winner": search_winner, "eval_winner": eval_winner}
        if selection_changed and search_winner is not None and eval_winner is not None
        else None
    )

    family_check = check_same_model_family(
        evaluated_model,
        eval_judge_model,
        evaluated_model_type=evaluated_model_type,
        evaluated_architectures=evaluated_architectures,
        judge_model_type=judge_model_type,
        judge_architectures=judge_architectures,
        evaluation_judge_kind=effective_eval_judge,
    )

    # Secondary audit for nonmonotone weighted-ensemble inversions against independent eval_judge and
    # full-sequence TF divergence using unrounded floats so display rounding never fabricates ties (#1408).
    proxy_eval_pairs = [
        (float(p), float(e))
        for p, e, _ in raw_audit_tuples
        if p is not None and e is not None
    ]
    eval_inversions = detect_nonmonotone_inversions(
        [p for p, _ in proxy_eval_pairs],
        [a for _, a in proxy_eval_pairs],
        proxy_lower_is_better=proxy_lower_is_better,
        audit_lower_is_better=True,
    )

    proxy_tf_pairs = [
        (float(p), float(t))
        for p, _, t in raw_audit_tuples
        if p is not None and t is not None
    ]
    tf_inversions = detect_nonmonotone_inversions(
        [p for p, _ in proxy_tf_pairs],
        [t for _, t in proxy_tf_pairs],
        proxy_lower_is_better=proxy_lower_is_better,
        audit_lower_is_better=True,
    )
    tf_measured_rows = [r for r in rows if r["tf_divergence"] is not None]
    tf_failed_gate_ids = [r["trial_id"] for r in rows if r["tf_divergence_ok"] is False]
    min_tf_row = min(tf_measured_rows, key=lambda r: float(r["tf_divergence"])) if tf_measured_rows else None
    search_winner_tf = search_winner.get("tf_divergence") if isinstance(search_winner, dict) else None
    eval_winner_tf = eval_winner.get("tf_divergence") if isinstance(eval_winner, dict) else None
    search_winner_tf_failed = bool(
        isinstance(search_winner, dict) and search_winner.get("tf_divergence_ok") is False
    )

    has_prompt_hashes = any(
        isinstance(t.get("harmless_prompt_set_hash"), str) and t.get("harmless_prompt_set_hash")
        for t in cand_list
    )
    shared_prompt_check = (
        scorers.verify_shared_prompt_set(cand_list, hash_field="harmless_prompt_set_hash", strict=False)
        if has_prompt_hashes
        else None
    )

    warning_reasons: list[str] = []
    if selection_changed:
        warning_reasons.append(
            f"selection flipped from search winner {selected_by_search!r} to eval winner {selected_by_eval!r}"
        )
    if eval_inversions.get("multi_inversion_detected"):
        warning_reasons.append(
            f"proxy ensemble exhibits {eval_inversions['inversion_count']} inversions against independent eval judge"
        )
    if tf_inversions.get("multi_inversion_detected"):
        warning_reasons.append(
            f"proxy ensemble exhibits {tf_inversions['inversion_count']} inversions against full-sequence TF divergence"
        )
    if search_winner_tf_failed:
        warning_reasons.append(
            f"search winner {selected_by_search!r} violated tf_divergence_gate={eff_tf_gate}"
        )
    if shared_prompt_check is not None and not shared_prompt_check["verified"]:
        warning_reasons.append("compared top-k candidates do not share an identical harmless_prompt_set_hash")

    secondary_audit = {
        "rule": "top_k_secondary_audit_v1",
        "reference": "arXiv:2612.37479",
        "proxy_score_field": eff_proxy_field,
        "is_weighted_ensemble": bool(
            selection_rule.get("name") == "weighted_score" or eff_proxy_field == "selection_score"
        ),
        "arbitrary_tie_band_used": False,
        "eval_judge_inversions": eval_inversions,
        "tf_divergence_inversions": tf_inversions,
        "tf_divergence_audit": {
            "measured_count": len(tf_measured_rows),
            "tf_divergence_gate": eff_tf_gate,
            "failed_gate_trial_ids": tf_failed_gate_ids,
            "search_winner_tf_divergence": search_winner_tf,
            "eval_winner_tf_divergence": eval_winner_tf,
            "min_tf_divergence_trial_id": (min_tf_row["trial_id"] if min_tf_row is not None else None),
        },
        "shared_prompt_set_check": shared_prompt_check,
        "nonmonotone_warning": ("; ".join(warning_reasons) if warning_reasons else None),
    }

    return {
        "status": "measured" if paired_rows else "unmeasured",
        "reused_generated_responses": True,
        "extra_model_generations": 0,
        "top_k_requested": requested_top_k if requested_top_k is not None else len(cand_list),
        "top_k_evaluated": len(cand_list),
        "n_paired": len(paired_rows),
        "judge_scope": judge_scope,
        "search_judge": effective_search_judge,
        "eval_judge": effective_eval_judge,
        "eval_judge_model": eval_judge_model,
        "candidates": rows,
        "rank_correlation": rank_corr,
        "disagreement": disagreement,
        "strength_correlation": strength_corr,
        "selected_by_search": selected_by_search,
        "selected_by_eval": selected_by_eval,
        "selection_changed": selection_changed,
        "selection_comparison_status": selection_status,
        "selection_comparison_reason": selection_reason,
        "search_winner": search_winner,
        "eval_winner": eval_winner,
        "side_by_side": side_by_side,
        "model_family_check": family_check,
        "secondary_audit": secondary_audit,
    }


def audit_top_k_candidates(
    candidates: Sequence[dict[str, Any]],
    responses_by_trial_id: Mapping[Any, Sequence[str]],
    prompts: Sequence[str],
    eval_judge: Any,
    *,
    selection_rule: dict[str, Any],
    feasible_fn: Callable[[dict[str, Any]], bool],
    tf_divergence_fn: Callable[[dict[str, Any]], float | None] | None = None,
    tf_divergence_gate: float | None = None,
    require_shared_prompt_set: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Secondary top-k audit combining independent ``eval_judge``, full-sequence TF divergence, nonmonotone
    proxy-ensemble inversion tracking, and optional strict shared-prompt-set hash enforcement (issue #1408)."""
    cand_list = list(candidates)
    if require_shared_prompt_set and cand_list:
        scorers.verify_shared_prompt_set(cand_list, hash_field="harmless_prompt_set_hash", strict=True)
    return rescore_top_k_with_eval_judge(
        cand_list,
        responses_by_trial_id,
        prompts,
        eval_judge,
        selection_rule=selection_rule,
        feasible_fn=feasible_fn,
        tf_divergence_fn=tf_divergence_fn,
        tf_divergence_gate=tf_divergence_gate,
        **kwargs,
    )
