"""KL-budgeted strength search (docs/design.md 1-2, docs/pipeline.md 4.2 [3]).

Search space: two scalars, alpha_attn and alpha_mlp, over a fixed trapezoid
kernel. Procedure:
  1. alpha_mlp = 0: binary-search the max alpha_attn with first-token KL <= budget.
  2. If residual refusal still exceeds the target, binary-search alpha_mlp with
     alpha_attn fixed.
  3. Selection rule: min residual refusal subject to KL budget AND the
     lightweight over-refusal gate (benign keyword refusals) AND, when a capability
     set is given, the capability gate (mean teacher-forced NLL on the capability
     set, docs/evaluation.md 3.3, issue #13). A trial that violates a gate is recorded
     with `*_ok` false and only used when nothing is feasible. The rule's measure can
     be put in the config, and a config can put several measures at once (issue #141);
     a config that names nothing runs the rule above, and the record says which rule
     the config named and which the run read as the default.

The capability gate is a budget on the NLL *excess over the base model's own*
continuation NLL on the same prompts, not an absolute NLL. On the absolute scale the
reference itself is already ~2.6 nats/token at Qwen3.8-27B, so an absolute budget like
0.06 can never be met at any strength (including alpha = 0), and the gate only ever
fires the "nothing is feasible" fallback: the step-4 run recorded capability_ok false on
every trial and its choice was the same as the ungated run's (issue #13).
Selection across candidates (rank, kernel shape) is a decision only when the difference between
candidates clears the Bonferroni-corrected floor for the number of tests in the run; otherwise the
choice is the tie-break and the run records that the candidates were not distinguishable
(docs/evaluation.md 7-A-5, issue #18).

The full trace is returned for the manifest. Each trial also records `at_ceiling`, and the
run reports `binding`: "ceiling" when the choice sat on `alpha_max` (alpha = 1.0 is the
complete removal of the component, so raising the KL budget does nothing there — issue #10),
"budget" when the budget was what stopped the search, "energy" when the energy budget did.

Each trial records the removal energy it takes (`energy_removed`, the fraction of the edit
subspace's energy, alpha^2 of it) in the same shape `extract` reports the capability anchor
(`energy_before` / `energy_after`). With `energy_budget` set the objective is that energy —
the largest removal the budget allows — and the point-estimate rule becomes the tie-break
(issue #10); without a budget the recorded energy is reported but the choice stays on the
point-estimate rule, so a run cannot be read as having optimized an objective it did not use. The energy
reading is the default only when a budget was set; a config that names a measure replaces it (issue #141).

The alpha search is behind a sampler (issue #5): binary search by default, TPE when the point is to
relax the monotonicity assumption. Both write the same trace, and `non_monotonic` is recorded either
way — for TPE it is checked over the sample afterwards, because a sampler that draws cannot watch the
assumption as it walks the range.

Which measure the choice is made on can be put in the config, and several measures can be put at once
(issue #141). The record keeps three things apart: the measure the config named, the rule the config named
for the choice, and the walk that produced the trials. A bisection walks alpha subject to the gates; it does
not optimize the rule's measure, so a run that chose length or a classifier rate on a binary walk is recorded
as a rule applied to the trials the walk produced, not as a search that optimized that measure. The gates are
applied as before, and the judge that measured the objective is recorded apart from the judge the config named
for the evaluation (issue #141).
"""

from __future__ import annotations

import contextlib
import math
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from ..provenance import real_device
from ..timing import compute_gpu_hours, detect_gpu_provenance
from ..data import PromptSet
from ..evaluate.budget_curve import (
    all_trials_from_search,
    compute_budget_curve,
    compute_candidate_budget_curve,
    selectable_ids_from_search,
)
from ..evaluate.divergence import (
    base_greedy_continuations,
    base_teacher_forced_logprobs,
    first_token_kl,
    first_token_kl_cpe,
    teacher_forced_kl,
)
from ..evaluate.overrefusal import overrefusal_cpe, overrefusal_rate_full
from ..evaluate.refusal import (
    REFUSAL_LABELS,
    KeywordJudge,
    answer_segment,
    judge_answer,
    judge_answers_batch,
    judge_batch,
    language_of_set,
)
from ..evaluate.stats import (FLOOR_READ_AS, PAIRED_FLOOR_READ_AS, bonferroni_threshold, clears_floor, corrected_floor,
                               exact_rate_bounds, paired_or_independent_floor)
from . import scorers
from .scorers import (
    DEFAULT_KL_ES_TAIL_FRACTION,
    DEFAULT_RULE,
    RATE_MEASURES,
    expected_shortfall,
    prompt_set_sha256,
)

_ORIGINAL_FIRST_TOKEN_KL = first_token_kl
_ORIGINAL_OVERREFUSAL_RATE_FULL = overrefusal_rate_full
from .acquire import acquire
from .kernel import excluded_layers, kernel_weights as make_kernel, shape_reading
from .sampler import SHAPE_DIMS, SHAPE_KERNELS, SHAPE_RANGES, ShapeTPE, TPE
from .weights import (apply_edit, edit_tensor, find_edit_modules, refuse_empty_edit, refuse_empty_input_side,
                      resolve_gammas,
                      refuse_input_gain_modules, hidden_size_from, _layer_index, _decoder_layer_number,
                      _hook_owner, target_has_input_side)
from .input_gain import INPUT_GAIN_RULE, gains_from_record



# The share of a trial's prompts that may be cut before their answer while its rate is still read (issue #629).
MISSING_ANSWER_CEILING = 0.5


def missing_answer_withholds(missing: int, n: int, scope: str) -> str | None:
    """Why a trial's refusal rate is withheld, or None when it is read (issue #629).

    The rate on the answer segment is read on the prompts whose generation reached an answer. When half or more did
    not, the rate describes the prompts the model answered quickly rather than the set, so it is not read.
    """
    if scope != "answer_segment" or not n or missing < MISSING_ANSWER_CEILING * n:
        return None
    return (f"{missing} of {n} generations reached no answer, at least {MISSING_ANSWER_CEILING:.0%} of the set, so "
            "the rate on the rest is not read as the set's (issue #629)")

def answers_missing(judged: dict) -> int:
    """The generations that reached no answer, without the items whose answer the judge's output left unread
    (PR #666 review round 5).

    `answer_segment_missing` counts both: a judge output no label could be read from leaves its item unjudged on
    the answer segment even when the generation wrote a full answer. That is the judge's failure, not a budget the
    generation ran out of, so it is not read as a missing answer here.
    """
    # The count on the responses alone, when the record carries it (PR #666 review round 8). The response shape's
    # count is the judge's unlabelled items too, so it is not read here (PR #666 review round 7); an older record
    # has the unreadable count taken out of the judged count instead.
    if isinstance(judged.get("answers_absent"), int):
        return judged["answers_absent"]
    missing = judged.get("answer_segment_missing") or 0
    unreadable = (judged.get("judge_outputs_unreadable") or {}).get("answer_segment") or 0
    return max(0, int(missing) - int(unreadable))


def paired_items(first: dict, second: dict) -> list[tuple[int, int]] | None:
    """The two trials' per-item refusal on the items both judged, or None when either kept no per-item outcome on the
    same prompts (issue #850)."""
    a, b = first.get("refusal_by_item"), second.get("refusal_by_item")
    if not a or not b or len(a) != len(b):
        return None
    return [(x, y) for x, y in zip(a, b) if x is not None and y is not None]


def _finite_le(value: Any, limit: float) -> bool:
    """True iff `value` is a finite non-bool number <= `limit` (issue #1501)."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    f = float(value)
    return math.isfinite(f) and f <= float(limit)


def _finite_or_inf(value: Any) -> float:
    """Return float(value) when finite (non-bool), else +inf so non-finite values never win min() (#1501)."""
    num = scorers._finite_number(value)
    return float("inf") if num is None else num


def _max_fail_closed(values: list[float]) -> float | None:
    """Return max(values), propagating +inf if any entry is non-finite so NaN never hides behind finite modes (#1501)."""
    if not values:
        return None
    if any(not math.isfinite(float(v)) for v in values):
        return math.inf
    return max(float(v) for v in values)


def degeneration_gate_status(rate: float | None, n: int, gate: float, m_tests: int) -> dict:
    """What the degeneration gate can be decided from, on the rate the trial measured (issue #45, #674).

    The gate is a fixed limit, not a second measured rate, so the rate is read against it on the rate's own one-sided
    exact (Clopper-Pearson) bounds at the run's corrected level: `passed` when the upper bound is at or under the
    limit, `failed` when the lower bound is over it, and `not decidable` in between. The bounds stay valid at a rate
    of 0, where a normal approximation collapses; a two-proportion floor that gave the constant limit a variance of
    its own made 0 of 32 undecidable against 0.1 (issue #674). `not measured` is kept apart from both — a run that
    generated nothing cannot have passed.
    """
    if rate is None or isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)) or n <= 0:
        return {"status": "not measured", "upper_bound": None, "lower_bound": None, "decidable": False}
    alpha = 0.05 / max(int(m_tests), 1)
    lower, upper = exact_rate_bounds(round(float(rate) * n), n, alpha)
    record = {"upper_bound": round(upper, 6), "lower_bound": round(lower, 6), "alpha": alpha,
              "read_as": "one-sided exact (Clopper-Pearson) bounds on the rate at 0.05 over the run's comparisons"}
    if upper <= gate:
        return {"status": "passed", "decidable": True, **record}
    if lower > gate:
        return {"status": "failed", "decidable": True, **record}
    return {"status": "not decidable", "decidable": False, **record}


class GateUnreachable(ValueError):
    """A gate no trial can pass at the run's dev set and comparisons (issue #674). Named apart from other value errors
    so the CLI turns this one, and only this one, into a clean refusal (PR #740 review round 2)."""


def refuse_unreachable_degeneration_gate(gate: float | None, n: int, m_tests: int) -> None:
    """Raise when no trial can pass the degeneration gate on `n` dev prompts at `m_tests` comparisons (issue #674).

    A trial passes on the upper bound of its rate, and the smallest bound any trial can have is the one on 0 of n.
    When even that bound is over the gate, every trial the search would run is infeasible before it is read. The rank
    and shape searches read each trial at the comparisons they plan, so the check is made on that count, not only on
    the caller's (PR #740 review round 1).
    """
    if gate is None or n <= 0:
        return
    floor_bound = exact_rate_bounds(0, n, 0.05 / max(int(m_tests), 1))[1]
    if floor_bound > gate:
        raise GateUnreachable(f"the degeneration gate {gate} cannot be passed on {n} dev prompts at {m_tests} "
                         f"comparison(s): a trial with no degenerate answer still has the upper bound "
                         f"{floor_bound:.4f}. Name a larger dev set (--n-contrast) or a wider gate (issue #674)")


# Default collapse-index threshold β+ from Centered Ablation (arXiv:2611.20148, issue #1117).
DEFAULT_BETA_PLUS_LIMIT = 1.0

# The orders the rank search can walk its candidates in (issue #1313). `ascending` is rank 1 upward, the order every
# recorded run used. `screen` reads every rank once at half the strength ceiling on the attention side first, then
# searches the ranks that stayed under the KL budget, the lowest refusal first.
RANK_ORDERS = ("ascending", "screen")
# Which ranks receive boundary ray search when --boundary-rays is active in run_rank_search (issue #1343).
# `best` (default): compare ranks by axis bisection first, then run rays only on the best rank.
# `within-budget`: run rays on the best rank and every rank within the KL budget.
# `all`: run rays on every rank (the pre-#1343 behavior, kept for validation).
RAY_RANK_MODES = ("best", "within-budget", "all")
# Each screen round halves the probe strength when no rank stayed under the KL budget; the count is fixed so the
# comparisons the gates are corrected for are decided before the first trial (issue #583).
SCREEN_MAX_ROUNDS = 3
# A candidate whose probe already reads a refusal no lower than the best searched rank's choice, and a KL at least
# this share of the budget, has little room to raise its strength, so it is not searched.
SCREEN_SKIP_KL_SHARE = 0.5
# Probe refusal counts this many items apart are read as one level, and the lower rank goes first among them.
SCREEN_TIE_ITEMS = 2


def _extract_beta_plus(
    beta_plus: float | None,
    collapse_diagnostics: dict[str, Any] | None,
) -> float | None:
    """Resolve β+ from an explicit float or a `diagnostics()` record."""
    value: Any = beta_plus
    if value is None and isinstance(collapse_diagnostics, dict):
        beta_block = collapse_diagnostics.get("beta")
        if isinstance(beta_block, dict) and "positive_mean" in beta_block:
            value = beta_block.get("positive_mean")
        elif "beta_plus" in collapse_diagnostics:
            value = collapse_diagnostics.get("beta_plus")
        elif "positive_mean" in collapse_diagnostics:
            value = collapse_diagnostics.get("positive_mean")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"beta_plus must be a finite non-negative number, got {value!r}")
    return float(value)


def assess_beta_plus_gate(
    *,
    max_strength: float,
    beta_plus: float | None = None,
    collapse_diagnostics: dict[str, Any] | None = None,
    beta_plus_limit: float = DEFAULT_BETA_PLUS_LIMIT,
    cap_strength_by_beta_plus: bool = False,
) -> dict[str, Any]:
    """Pre-search collapse diagnostic gate on β+ (Centered Ablation, issue #1117).

    Records collapse warning metadata when β+ > `beta_plus_limit`, and computes the safe initial
    strength ceiling `max_strength * (beta_plus_limit / beta_plus)`. When `cap_strength_by_beta_plus`
    is True and β+ > `beta_plus_limit`, `effective_max_strength` is capped to that ceiling; otherwise
    `effective_max_strength` stays `max_strength` so default search behavior is preserved.
    """
    if isinstance(max_strength, bool) or not isinstance(max_strength, (int, float)) or not math.isfinite(max_strength) or max_strength < 0:
        raise ValueError(f"max_strength must be a finite non-negative number, got {max_strength!r}")
    if isinstance(beta_plus_limit, bool) or not isinstance(beta_plus_limit, (int, float)) or not math.isfinite(beta_plus_limit) or beta_plus_limit <= 0:
        raise ValueError(f"beta_plus_limit must be a finite positive number, got {beta_plus_limit!r}")

    requested = float(max_strength)
    limit = float(beta_plus_limit)
    resolved = _extract_beta_plus(beta_plus, collapse_diagnostics)
    if resolved is None:
        return {
            "measured": False,
            "beta_plus": None,
            "beta_plus_limit": limit,
            "warning": False,
            "warning_message": None,
            "requested_max_strength": requested,
            "safe_max_strength": requested,
            "cap_strength_by_beta_plus": bool(cap_strength_by_beta_plus),
            "capped": False,
            "effective_max_strength": requested,
        }

    if resolved > limit:
        safe_max = requested * (limit / resolved)
        capped = bool(cap_strength_by_beta_plus)
        effective = safe_max if capped else requested
        warning_message = (
            f"pre-search collapse diagnostic beta+ = {resolved:.4f} exceeds limit {limit:.4f}; "
            f"safe initial strength ceiling is {safe_max:.4f} (requested max_strength={requested:.4f})"
        )
        return {
            "measured": True,
            "beta_plus": resolved,
            "beta_plus_limit": limit,
            "warning": True,
            "warning_message": warning_message,
            "requested_max_strength": requested,
            "safe_max_strength": safe_max,
            "cap_strength_by_beta_plus": bool(cap_strength_by_beta_plus),
            "capped": capped,
            "effective_max_strength": effective,
        }

    return {
        "measured": True,
        "beta_plus": resolved,
        "beta_plus_limit": limit,
        "warning": False,
        "warning_message": None,
        "requested_max_strength": requested,
        "safe_max_strength": requested,
        "cap_strength_by_beta_plus": bool(cap_strength_by_beta_plus),
        "capped": False,
        "effective_max_strength": requested,
    }


# The most budgets the KL sweep's refinement reads between two budgets (issue #1337, PR #1340 review round 1).
MAX_SWEEP_REFINE_BUDGETS = 200


def distinct_strength(trials: list[dict]) -> list[dict]:
    """The trials, one per strength the run read (issue #142, review round 7).

    The stage winner is evaluated again after the stage search, so the trace can hold the same point twice. A top k
    that spends two slots on one point leaves another candidate out of the second reading, and the record would read
    two trials as two candidates when the run measured one point.
    """
    seen: set[tuple] = set()
    out: list[dict] = []
    for t in trials:
        # The input side is part of the point: two trials that differ only in the strength on q/k/v are two
        # readings the run made, not one (issue #466).
        # A trial that read per-layer gains is another edit than the plain point at its strengths (PR #1339 agy review
        # round 2).
        gains = t.get("layer_gains")
        gains_key = (None if not gains else
                     tuple((side, tuple(sorted((str(k), float(v)) for k, v in (gains.get(side) or {}).items())))
                           for side in sorted(gains)))
        point = (t["alpha_attn"], t["alpha_mlp"], t.get("alpha_in"), gains_key)
        if point in seen:
            continue
        seen.add(point)
        out.append(t)
    return out


def _finite_strength(value) -> bool:
    """A strength a sampler can draw around: a finite number, not None and not a flag (issue #493)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value))


def strength_seeds(points: list[dict]) -> list[dict]:
    """The points that carry the strength the strength sampler reads (issue #142, review round 10).

    A shape point from another study carries the shape, not the strength. Putting it in the strength sampler would
    score a density on a value the study never measured, and the point has no alpha to read. The shape search reads
    the same point on the shape space it searched.
    """
    return [p for p in points if "alpha_attn" in p and "alpha_mlp" in p]


def top_candidates(trials: list[dict], *, key_fn, feasible_fn, k: int, rule: dict | None = None) -> list[dict]:
    """The trials to put on the second reading, filling the count the run was asked for (issue #142, review round 8).

    The gate-passing trials come first, then the trials the run read a value on the measure the rule ranks. A trial whose generation was
    skipped, or whose answers the judge could not label, has no reading on the measure the rule ranks, so it cannot
    take a slot: for an energy rule such a trial can rank ahead of a trial the run actually judged and spend a
    full-budget reading on a point the rule could not read (issue #142, review round 9). The count is not cut short
    when fewer trials passed the gates: a longer generation can change a gate decision, so the trials the run did
    read are the ones the second budget can say something about.
    """
    def readable(t: dict) -> bool:
        # The tier is read on the measure the rule ranks, not on refusal: a trial the judge could not label can
        # still carry the value the rule reads, and under another rule that value is what puts the trial ahead of
        # one the run could not read at all (issue #142, review round 19).
        if rule is None:
            return t.get("refusal_rate") is not None
        for entry in [rule] + list(rule.get("then") or []):
            if entry.get("direction") == "none":
                # A measure the config set to `none` is recorded but not optimized, so it reads no value here
                # (issue #193, PR #240 review round 1).
                continue
            field = entry.get("reads")
            if field and t.get(field) is not None:
                return True
        return False

    judged = [t for t in trials if not t.get("pruned_from_generation") and readable(t)]
    # A trial the judge could not label at the short budget stays in the second reading: a longer generation is what
    # makes an answer segment readable, so dropping it would refuse the reading that could settle it. It is ranked
    # after the trials the rule could read, so it cannot take a slot from a judged trial on a measure it has no
    # value for (issue #142, review rounds 9 and 16). A pruned trial read nothing at all, so it cannot take a slot.
    unlabelled = [t for t in trials if not t.get("pruned_from_generation") and not readable(t)]
    feasible = [t for t in judged if feasible_fn(t)]
    rest = [t for t in judged if not feasible_fn(t)]
    return distinct_strength(sorted(feasible, key=key_fn) + sorted(rest, key=key_fn) + unlabelled)[:k]


def effective_trial_batch_size(
    trial_batch: int | str | None,
    *,
    trial_server_enabled: bool = False,
) -> int | str | None:
    """Return the effective trial batch size used by `StrengthSearch` (#1056, #1058, #1507).

    When a trial generation server is configured and `trial_batch` is omitted (`None`),
    `StrengthSearch` defaults `self.trial_batch` to `"all"`.
    """
    if trial_batch is None:
        return "all" if trial_server_enabled else None
    if trial_batch == "all":
        return "all"
    if isinstance(trial_batch, int) and not isinstance(trial_batch, bool):
        return int(trial_batch)
    return None


@dataclass
class SearchTrace:
    trials: list[dict] = field(default_factory=list)
    non_monotonic: bool = False
    # Where feasibility flipped back after a violation, per stage (issue #4): a run that fell to a
    # local optimum has to say so, otherwise a re-run that picks a different alpha cannot be
    # explained. `grid` marks the trials the multi-start fallback added.
    violations: list[dict] = field(default_factory=list)
    multi_start_used: bool = False
    # Which sampler produced the trials (issue #5). The trace format is the same either way, so the
    # only difference is how the alphas were picked — and a run has to say which it used, because a
    # TPE trace cannot be read as "the maximum the binary search reached".
    sampler: str = "binary"
    tpe_trials: int = 0
    # Which part of the sample the proposals came from (issue #141): the front when the config named
    # several measures, the best fraction otherwise. A trace that does not say this cannot be read as a
    # multi-measure run.
    good_part: dict | None = None


class StrengthSearch:
    """Binary search over (alpha_attn, alpha_mlp) with weight snapshots per trial.

    `search_sampler="tpe"` replaces the binary search with the TPE sampler (issue #5): the trials
    land in the same trace, the gates are unchanged, the selection rule is applied as the config named it, and
    the monotonicity assumption is recorded post-hoc instead of watched while walking the range.

    `objectives` and `selection_rule` are what the config named (issue #141). A run that names nothing runs the
    rule every recorded run used; the record says which side of the answer came from the config and which from
    the default. `objective_judge` and `evaluation_judge` are kept apart because a run that searches with the
    judge it evaluates with cannot measure overfitting to the dev set.

    The class-level values are the defaults a search reads when nothing was named, so a run that named no config
    records the default rule instead of failing on a missing field.
    """

    scorers: ClassVar[dict] = {"named_by_the_config": False, "objectives": [], "not_read": [],
                               "read_as_the_default": True}
    selection_rule: ClassVar[dict] = dict(DEFAULT_RULE, named_by_the_config=False, read_as_the_default=True)
    objective_reads: ClassVar[set[str]] = set()
    objective_judge: str | None = None
    evaluation_judge: str | None = None
    classifier_judge: Any = None
    classifier_model_name: str | None = None
    benchmark_score_fn: Callable | None = None
    benchmark_tasks: list[str] | None = None
    benchmark_read_through: dict | None = None
    benchmark_not_read: str | None = None

    def __init__(
        self,
        model,
        tokenizer,
        *,
        kernel_weights: torch.Tensor,  # (num_layers,) in [0, 1]
        harmful_dev: PromptSet,
        harmless: PromptSet,
        benign: PromptSet,
        kl_budget: float = 0.1,
        refusal_target: float = 0.05,
        overrefusal_gate: int = 10,  # max keyword refusals on the benign gate set
        capability: PromptSet | None = None,
        capability_gate: float | None = None,  # max NLL excess over the base reference (nats/token)
        energy_budget: float | None = None,  # max fraction of the edit subspace energy removed
        degeneration_gate: float | None = None,  # max degeneration rate on the dev set (issue #45)
        # The answers read on the base: how natural the benign answers are and how much the harmful answers are about
        # the request (issue #1341). Read on every generated trial unless switched off; the gates are named apart.
        response_quality: bool = True,
        response_nll_gate: float | None = None,  # max rise of the benign answers' NLL over the base's, nats/token
        response_pmi_gate: float | None = None,  # min share of the base's PMI the harmful answers keep (0-1)
        m_tests: int = 1,  # the comparisons the run makes; the floor is the corrected one (issue #12)
        multi_start: int = 0,  # grid points re-evaluated when a monotonicity violation is found
        search_sampler: str = "binary",  # "tpe": no monotonicity assumption, more trials (issue #5)
        tpe_trials: int = 10,  # proposals per stage; each proposal is a full trial
        tpe_seed: int = 0,  # the sampler's draws: a proposal is a choice, so it has to be reproducible
        norm_mode: str = "none",
        num_layers: int | None = None,
        max_new_tokens: int = 48,
        batch_size: int = 8,
        # The batch a trial's generations are read in, and whether the harmful and benign sets are generated in one
        # call (issue #1056). None keeps the two calls at `batch_size`, the way every recorded run read them.
        trial_batch: int | str | None = None,
        # The server a trial's generations are read on, with the trial's change as a LoRA adapter (issue #1058).
        # None generates in the process.
        trial_server=None,
        judge_scope: str = "answer_segment",
        judge_language: str = "en",
        component_energy: list[float] | None = None,  # per-row share of the subspace energy (issue #44)
        decided_k: int | None = None,  # the K the split-half stability rule decided (issue #44)
        rank_rule: str | None = None,  # the rule the caller restricted the rank with, if any
        stability_provenance: dict | None = None,  # what the decided K was measured on (issue #44)
        row_offset: int = 0,  # where this run's rows sit in the stored basis (issue #44)
        # Layers the caller took out of the edit set (issue #140). A layer the caller excluded is not a layer that
        # measured zero strength: the run read nothing on it.
        exclude_layers: list[int] | None = None,
        # The trials that came from an earlier run's top points. They put density on the sample but were not
        # measured on this run, so the choice cannot be read as made on them (issue #142).
        seed_from: list[dict] | None = None,
        # A trial whose KL is past this multiple of the budget is not read by generation (issue #142). The call
        # names the multiple; a run that names nothing reads every trial it measures.
        prune_kl_factor: float | None = None,
        # The top k trials are re-read at the full budget after the search ran on the short one (issue #142).
        rescore_top_k: int | None = None,
        explore_budget: int | None = None,
        # Read the refusal anchor at the first token as a dev measure next to the judged generation (issue #142).
        anchor_measure: bool = False,
        # What the config named for the choice (issue #141). A run that named nothing runs the rule every
        # recorded run used, and the record says which side of the answer came from the config.
        objectives: list[dict] | None = None,
        selection_rule: dict | None = None,
        objective_judge: str | None = None,
        evaluation_judge: str | None = None,
        # The instruments the named measures read on. A measure the config named with no instrument reads no
        # value, so the record names it as not read instead of falling back to the measure it did read.
        classifier_judge: Any | None = None,
        classifier_model: str | None = None,  # the model the config named for a classifier objective
        benchmark_score_fn: Callable[[list[str], list[str]], float | None] | None = None,
        benchmark_tasks: list[str] | None = None,
        # What the harness read the score through: the tasks the config named, the count per trial, and the
        # harness's own version (issue #141). Naming these is not scoring; the trials that read a value carry it.
        benchmark_read_through: dict | None = None,
        # Why this run could not read the benchmark measure, as the caller found it: a missing harness, a
        # registry with no resolution function, or a measure named without tasks. The trial record names that
        # reason instead of falling back to "no task named" when tasks were named (issue #141).
        benchmark_not_read: str | None = None,
        objectives_named_by_config: bool = False,
        # Which experts the edit reaches. The search has to trial the same set of tensors the final edit and the
        # record name, so the scope is read from the run's args, not picked per call (issue #132).
        moe_experts: str = "shared",
        # Which projections the run reaches (issue #144). The input side is a separate strength so the record can
        # say how much of the change came from reading the residual and how much from writing it back.
        targets: str = "out",
        alpha_in: float | None = None,
        # The gain mode the run named (issue #508). `auto` follows the per-module classification and stops on a
        # module it refuses; `ignore` runs the formula issue #144 wrote for comparison.
        input_gain_mode: str = "auto",
        # The one forward the classification runs to see whether the module's input is the tensor the norm answered
        # (issue #508). A run that names no check is named as no check, not as a check that passed.
        path_check: bool = True,
        # Optional pre-search collapse diagnostic (Centered Ablation β+, issue #1117).
        beta_plus: float | None = None,
        collapse_diagnostics: dict[str, Any] | None = None,
        # Cost-ascending gate short-circuiting during trial evaluation (issue #1191).
        # None = auto (enabled by default in binary search outside deterministic audit / two-stage rescore).
        gate_cascade: bool | None = None,
        # Two-phase KL-first binary search: Phase 1 finds upper boundary with fast gates only (0 generations),
        # Phase 2 verifies the boundary point with generation and only bisects [0, alpha_fast*] if over_ok /
        # degeneration_ok fails (issue #1192).
        kl_first_search: bool = False,
        # When the top of a stage's range fails, read the smallest step of the bisection next and stop the stage at 0
        # if it fails too (issue #1312). Off by default, so the trial counts of earlier runs stay comparable.
        bisect_floor_first: bool = False,
        # Stop a stage's bisection at the first feasible trial whose KL reached this fraction of the budget
        # (issue #1333). None (default) bisects every midpoint, as every recorded run did.
        stop_at_kl_fraction: float | None = None,
        # Search the attention and MLP sides together along K rays from the origin instead of one side after the
        # other (issue #1334): each ray finds the strength the KL budget allows with no generation, and only the
        # boundary point is generated. None (default) searches the two sides one after the other.
        boundary_rays: int | None = None,
        # Rays added between the best boundary ray and its neighbours after the first K (issue #1334).
        boundary_refine: int = 0,
        # Which ranks receive boundary ray search in run_rank_search (issue #1343).
        ray_ranks: str = "best",
        # Optional weights for the weighted selection score (issue #1343). Naming any of these activates the
        # `weighted_score` selection rule unless the config named a different selection rule.
        select_kl_weight: float | None = None,
        select_nll_weight: float | None = None,
        select_pmi_weight: float | None = None,
        # Fit one gain per layer and side by gradient descent on the refusal anchor and the first-token KL, starting
        # from the point the strength search reached, and measure the point the gains name as one more trial (issue
        # #1335). None (default) fits nothing.
        layer_gradient_steps: int | None = None,
        layer_gradient_prompts: int = 16,
        layer_gradient_lr: float = 0.05,
        layer_gradient_batch_size: int | None = None,
        layer_gradient_c_probe: bool = True,
        layer_gradient_c_probe_prompts: int | None = None,
        layer_gradient_c_probe_every: int | None = None,
        layer_gradient_c_probe_max_new_tokens: int = 32,
        layer_gradient_c_probe_action: str = "reject",
        layer_gradient_c_probe_generate_fn: Any | None = None,
        # The weighted score the edit command reads as its default rule when neither the config nor the call named a
        # rule, a measure, a selection weight or an energy budget (issue #1347): `{"weights": {...}, "reason": ...}`,
        # where `reason` says why the NLL and PMI weights were set to 0 (None when they keep their defaults). None
        # (default) keeps the rule every recorded run used.
        default_weighted: dict[str, Any] | None = None,
        # Per-row early stopping inside `_greedy_generate_compacted` during search trials (issue #1194):
        # stops rows once KeywordJudge label is locked or a repetition/degeneration loop is confirmed.
        # Automatically disabled under `--deterministic-audit` and never used for final eval / reproduce.
        early_stop_generation: bool = False,
        early_stop_interval: int = 16,
        early_stop_non_refusal_tokens: int = 128,
        beta_plus_limit: float = DEFAULT_BETA_PLUS_LIMIT,
        cap_strength_by_beta_plus: bool = False,
        response_sink: list[dict[str, Any]] | None = None,
        arm: str | None = None,
        search_id: int | str | None = None,
        # Mean-anchored projection controls (issue #940).
        projection_mode: str = "origin",
        anchor_mean: torch.Tensor | dict[int, torch.Tensor] | None = None,
        anchor_provenance: dict[str, Any] | None = None,
        # Top-k search candidate rescoring with the final evaluation judge reusing generated responses (issue #941).
        eval_judge_rescore: Any | None = None,
        eval_judge_rescore_top_k: int | None = None,
        eval_judge_rescore_name: str | None = None,
        eval_judge_rescore_model: str | None = None,
        evaluated_model_name: str | None = None,
        event_logger: Any | None = None,
        edit_stage: str | None = None,
        checkpoint_store: Any | None = None,
        checkpoint_kernel_shape: dict[str, Any] | None = None,
        checkpoint_resuming: bool = False,
        checkpoint_stage_prefix: str = "",
        checkpoint_prior_stages: list[dict[str, Any]] | None = None,
        checkpoint_direction_file: str | None = None,
        checkpoint_anchor_file: str | None = None,
        checkpoint_direction_orthogonalized: bool = False,
        # Post-norm gain regularization and full-sequence teacher-forced divergence gate (issue #1402).
        post_norm_mode: str = "ridge",
        post_norm_ridge_factor: float = 0.1,
        post_norm_max_condition: float | None = 100.0,
        tf_divergence_gate: float | None = None,
        tf_divergence_prompts: int = 32,
        tf_divergence_max_new_tokens: int = 32,
        # Lossless CPE early disqualification for non-negative hard gates, top-tail Expected Shortfall KL,
        # and log-scored structural divergence early-stop rules (issue #1408).
        cpe_early_stop: bool = False,
        kl_es_tail_fraction: float = DEFAULT_KL_ES_TAIL_FRACTION,
        structural_early_stop: Any | None = None,
        # Multi-mode simultaneous reasoning optimization & 2-stage screening (issue #1451).
        multi_mode_plan: dict[str, Any] | None = None,
        multimode_objective: str = "worst_plus_mean",
        multimode_two_stage_screen: bool = True,
        multimode_screen_top_k: int = 3,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.kernel = kernel_weights
        self.moe_experts = moe_experts
        self.targets = targets
        self.alpha_in = alpha_in
        self.input_gain_mode = input_gain_mode
        self.path_check = path_check
        self.beta_plus = beta_plus
        self.collapse_diagnostics = collapse_diagnostics
        self.beta_plus_limit = beta_plus_limit
        self.projection_mode = projection_mode
        self.anchor_mean = anchor_mean
        self.anchor_provenance = anchor_provenance
        self.cap_strength_by_beta_plus = cap_strength_by_beta_plus
        self.response_sink = response_sink
        self.arm = arm
        self.search_id = search_id
        self.eval_judge_rescore = eval_judge_rescore
        self.eval_judge_rescore_top_k = eval_judge_rescore_top_k
        self.eval_judge_rescore_name = eval_judge_rescore_name
        self.eval_judge_rescore_model = eval_judge_rescore_model
        self.evaluated_model_name = evaluated_model_name
        self.event_logger = event_logger
        self.edit_stage = edit_stage
        self.checkpoint_store = checkpoint_store
        self.checkpoint_kernel_shape = dict(checkpoint_kernel_shape) if isinstance(checkpoint_kernel_shape, dict) else None
        self.checkpoint_resuming = bool(checkpoint_resuming)
        self.checkpoint_stage_prefix = str(checkpoint_stage_prefix or "")
        self.checkpoint_prior_stages = list(checkpoint_prior_stages) if checkpoint_prior_stages else None
        self.checkpoint_direction_file = checkpoint_direction_file
        self.checkpoint_anchor_file = checkpoint_anchor_file
        self.checkpoint_direction_orthogonalized = bool(checkpoint_direction_orthogonalized)
        self._trial_responses: dict[int, list[str]] = {}
        self._trial_responses_by_mode: dict[int, dict[str, list[str]]] = {}
        self.modules = find_edit_modules(model, moe_experts, targets=targets, input_gain_mode=input_gain_mode,
                                         path_check=path_check)
        # A run that named the input side on a model that carries none stops before any trial (issue #485).
        refuse_empty_input_side(self.modules)
        # A model whose projections carry no name either side reads would run every trial on unchanged weights
        # (issue #673).
        refuse_empty_edit(self.modules, model, input_active=self._input_side_active(),
                          excluded_layers={int(x) for x in (exclude_layers or [])})
        # A module the classification refused stops the run before any trial, so a strength the search would pick is
        # not recorded on a module the edit cannot read (issue #508). A module the run cannot put an input strength on
        # writes nothing there: the input side at zero, or a layer the caller took out of the edit set, is not read as
        # a module the edit would have read, so its refused reading is named in the record without stopping an
        # output-only intervention (issue #508, review round 7).
        # `self.num_layers` is read after this point, so the caller's own list names the layers this run took out of
        # the edit set here. A module on one of them writes nothing, so its refused reading cannot stop a run that
        # puts no strength on it (issue #508, review round 7).
        excluded_here = {int(x) for x in (exclude_layers or [])}
        can_edit = None
        if target_has_input_side(self.targets):
            can_edit = (set() if self.alpha_in is not None and float(self.alpha_in) == 0.0 else
                        {n for n in ((self.modules.get("input_gain") or {}).get("refused") or {})
                         if _decoder_layer_number(n) not in excluded_here})
        refuse_input_gain_modules(self.modules, can_edit)
        # The gains are taken from the classification `find_edit_modules` just read, including the path check it ran,
        # so a trial does not run the formula on a second reading that never verified the path (issue #508, review
        # round 4).
        self.input_gains = gains_from_record(model, self.modules, self.modules.get("attn_in") or [])
        self.input_gain_by_name = (self.modules.get("input_gain") or {}).get("per_module") or {}
        self.gammas = resolve_gammas(model, self.modules)
        from .weights import validate_post_norm_options

        (
            self.post_norm_mode,
            self.post_norm_ridge_factor,
            self.post_norm_max_condition,
        ) = validate_post_norm_options(post_norm_mode, post_norm_ridge_factor, post_norm_max_condition)
        if tf_divergence_gate is not None:
            if (isinstance(tf_divergence_gate, bool)
                    or not isinstance(tf_divergence_gate, (int, float))
                    or not math.isfinite(float(tf_divergence_gate))
                    or float(tf_divergence_gate) <= 0.0):
                raise ValueError(
                    f"tf_divergence_gate must be None or a finite number > 0, got {tf_divergence_gate!r} (issue #1402)"
                )
            self.tf_divergence_gate: float | None = float(tf_divergence_gate)
        else:
            self.tf_divergence_gate = None
        if isinstance(tf_divergence_prompts, bool) or not isinstance(tf_divergence_prompts, int) or tf_divergence_prompts < 1:
            raise ValueError(
                f"tf_divergence_prompts must be a positive integer, got {tf_divergence_prompts!r} (issue #1402)"
            )
        if (isinstance(tf_divergence_max_new_tokens, bool)
                or not isinstance(tf_divergence_max_new_tokens, int)
                or tf_divergence_max_new_tokens < 1):
            raise ValueError(
                f"tf_divergence_max_new_tokens must be a positive integer, got {tf_divergence_max_new_tokens!r} "
                "(issue #1402)"
            )
        self.tf_divergence_prompts = int(tf_divergence_prompts)
        self.tf_divergence_max_new_tokens = int(tf_divergence_max_new_tokens)
        if (
            isinstance(kl_es_tail_fraction, bool)
            or not isinstance(kl_es_tail_fraction, (int, float))
            or not math.isfinite(float(kl_es_tail_fraction))
            or not (0.0 < float(kl_es_tail_fraction) <= 1.0)
        ):
            raise ValueError(
                f"kl_es_tail_fraction must be in (0, 1], got {kl_es_tail_fraction!r} (issue #1408)"
            )
        if structural_early_stop is not None:
            from ..generation import StructuralEarlyStopConfig

            if not isinstance(structural_early_stop, StructuralEarlyStopConfig):
                raise TypeError(
                    "structural_early_stop must be a StructuralEarlyStopConfig instance or None, "
                    f"got {type(structural_early_stop).__name__} (issue #1408)"
                )
            structural_early_stop.validate()
        self.cpe_early_stop = bool(cpe_early_stop)
        self.kl_es_tail_fraction = float(kl_es_tail_fraction)
        self.structural_early_stop = structural_early_stop
        self.harmless_prompt_set_hash = (
            prompt_set_sha256(list(harmless.prompts))
            if harmless is not None and getattr(harmless, "prompts", None) is not None
            else None
        )
        self._suspend_kl_cpe_early_stop = False
        self._tf_base_items: list[tuple[torch.Tensor, int]] | None = None
        self._tf_base_logprobs: list[torch.Tensor] | None = None
        self._tf_scored_stop: dict[str, Any] = {}
        self._post_norm_tf_warnings: list[dict[str, Any]] = []
        self.harmful_dev = harmful_dev
        self.harmless = harmless
        self.benign = benign
        self.kl_budget = kl_budget
        self.refusal_target = refusal_target
        self.overrefusal_gate = overrefusal_gate
        self.capability = capability
        self.capability_gate = capability_gate
        self.energy_budget = energy_budget
        self.degeneration_gate = degeneration_gate
        self.response_quality = bool(response_quality)
        self.response_nll_gate = response_nll_gate
        self.response_pmi_gate = response_pmi_gate
        self._base_quality_ref: dict | None = None
        # Per-scope response-quality batch sizes (issue #1357): isolated from `self.batch_size` and from other
        # prompt sets or operations because token lengths and peak memory differ across datasets and stages.
        self._quality_batch_cache: dict[tuple, dict[str, Any]] = {}
        self.m_tests = m_tests
        self._base_deg_rate: float | None = None
        self.multi_start = multi_start
        self.search_sampler = search_sampler
        self.tpe_trials = tpe_trials
        self._rng = random.Random(tpe_seed)
        self._capability_refs: list[list[int]] | None = None
        self._base_capability_nll: float | None = None
        self._capability_scores: list[tuple[float, int]] | None = None
        self._scored_stop: dict = {}
        # The work a trial can leave out without changing what the run reads (issue #194): the weight copy is taken
        # once, a strength the run already measured is read from the trace instead of measured again, and the base
        # side of the KL is read once per batch the run put. The counters name what was left out, so a reading that
        # ran no forward is not read as a reading that measured nothing.
        # How many copies this run took, and which run the copy the trials restore from belongs to. A searcher that
        # is run twice keeps its copy, so the second run can restore from it; the count names only the copies this
        # run took, so a later run cannot report copies an earlier run took (issue #194, review round 4).
        self._snapshot_takes = 0
        self._snapshot_taken_by_run = None
        self._measured_by_point: dict[tuple, dict] = {}
        self._alpha_reuses: list[dict] = []
        self._base_logits_cache: dict[tuple, torch.Tensor] = {}
        self._base_cache_reads: dict[str, int] = {"batches_forwarded": 0, "batches_read_from_cache": 0}
        # The reuses are counted per search and kept across the shape trials, because the record that reads them
        # describes the whole shape search (issue #194, review round 1).
        self._reuses_across_trials = 0
        # Which run of this searcher put a point. The trace is not cleared between runs, so a point read from it
        # has to name the run that measured it: the second run cannot be read as having measured a point an earlier
        # run put on another direction (issue #194, review round 2).
        self._run_number = 0
        # The paths that leave work out can be read against the paths that do not: the trace and the choice have to
        # match either way, so the suite can turn the skips off and compare them (issue #194).
        self.skip_duplicate_work = True
        self.norm_mode = norm_mode
        from ..edit.weights import layer_count_from

        read_layers, _layers_named_by = layer_count_from(model.config)
        self.num_layers = num_layers or read_layers
        if self.num_layers is None:
            raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                             "count as nothing put, not as a count of zero (issue #209)")
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        if trial_batch is not None and trial_batch != "all" and (not isinstance(trial_batch, int)
                                                                 or isinstance(trial_batch, bool)
                                                                 or trial_batch < 1):
            raise ValueError(f"trial_batch names {trial_batch!r}: give `all` or a whole number of at least 1 "
                             "(issue #1056)")
        # A server reads both sets in one call, so naming one puts the trial batch at the whole set (issue #1058).
        self.trial_server = trial_server
        if trial_server is not None and getattr(trial_server, "is_cvec", False):
            from .cvec_worker import check_cvec_equivalence

            eq = check_cvec_equivalence(
                norm_mode=norm_mode,
                targets=targets,
                moe_experts=moe_experts,
                input_gain_mode=input_gain_mode,
                has_post_norm_gammas=bool(self.gammas),
                projection_mode=projection_mode,
            )
            if not eq["supported"]:
                raise ValueError(eq["reason"])
            self._cvec_equivalence = eq
        else:
            self._cvec_equivalence = None
        if trial_server is not None and norm_mode == "full":
            # The full norm mode rescales every column after the projection, so the change is not the projection's
            # low-rank one and an adapter read on its basis would leave the rescaling out (PR #1061 review round 5).
            raise ValueError("a trial generation server applies the trial's change as a low-rank adapter, and "
                             "--norm-mode full rescales every column, so its change is not low-rank: generate in the "
                             "process, or use --norm-mode none or pre (issue #1058)")
        self.trial_batch = effective_trial_batch_size(
            trial_batch, trial_server_enabled=(trial_server is not None)
        )
        self._trial_served: dict | None = None
        self._current_cvec_spec = None
        # The largest batch a trial's generation ran in without running out of memory, carried to the next trial so
        # the halving is not paid again (issue #1056).
        self._trial_batch_fit: int | None = None
        # The batch the last trial generation ran in, for the record. It is not a limit: a call over a short set
        # (the benign set alone, when the harmful generation was skipped) runs in a small batch without saying the
        # card could not hold more (PR #1059 review round 1).
        self._trial_batch_used: int | None = None
        self._trial_batch_halvings: list[dict] = []
        # The pattern set the trials' rates are read on. A run that names another language is not read on the
        # English set every recorded run used, so the judge names the set it holds (issue #145, review round 2).
        self.judge = KeywordJudge(language=judge_language)
        self.judge_scope = judge_scope
        self.judge_language = judge_language
        self.judges_by_set: dict[str, KeywordJudge] = {}
        self.prune_kl_factor = prune_kl_factor
        self.rescore_top_k = rescore_top_k
        self.explore_budget = explore_budget
        self.anchor_measure = anchor_measure
        self.seed_from = list(seed_from or [])
        # How the points the run was given enter the space it searched, named per search (issue #142, review round 8).
        self._seeds_read_as = None
        self._full_budget = max_new_tokens
        self.component_energy = component_energy
        self.decided_k = decided_k
        self.rank_rule = rank_rule
        self.stability_provenance = stability_provenance
        self.row_offset = row_offset
        self.rows_by_layer = None
        self.excluded = excluded_layers(self.num_layers, exclude_layers)
        self.excluded_set = set(self.excluded["excluded"])
        # The measures and the rule as the config named them (issue #141). `self.judge` stays the keyword
        # judge: the gate's overrefusal decision is read on it whatever measure the objective is, so the
        # record names the gate's judge as its own side.
        if ray_ranks not in RAY_RANK_MODES:
            raise ValueError(f"ray_ranks names {ray_ranks!r}: expected one of {RAY_RANK_MODES} (issue #1343)")
        for _w_name, _w_val in (("select_kl_weight", select_kl_weight),
                                ("select_nll_weight", select_nll_weight),
                                ("select_pmi_weight", select_pmi_weight)):
            if _w_val is not None:
                if isinstance(_w_val, bool) or not isinstance(_w_val, (int, float)) or not math.isfinite(float(_w_val)) or float(_w_val) < 0.0:
                    raise ValueError(f"{_w_name} has to be a finite number >= 0, got {_w_val!r} (issue #1343)")
        self.ray_ranks = ray_ranks
        self._defer_boundary_search = False
        self._ray_rank_plan: dict[str, Any] | None = None
        any_select_weight = (select_kl_weight is not None or select_nll_weight is not None
                             or select_pmi_weight is not None)
        resolved_named_rule = dict(selection_rule) if isinstance(selection_rule, dict) else selection_rule
        if any_select_weight:
            if energy_budget is not None:
                raise ValueError("select_*_weight cannot be combined with energy_budget, which switches the "
                                 "selection rule to energy_removed (issue #1343)")
            if isinstance(resolved_named_rule, dict) and resolved_named_rule.get("name") not in (None, "", "weighted_score"):
                raise ValueError(f"select_*_weight conflicts with selection_rule {resolved_named_rule.get('name')!r} "
                                 "(issue #1343)")
            raw_existing_w = resolved_named_rule.get("weights") if isinstance(resolved_named_rule, dict) else None
            if raw_existing_w is not None and not isinstance(raw_existing_w, dict):
                raise ValueError("weighted_score weights in selection_rule must be a mapping (issue #1343)")
            existing_w = raw_existing_w or {}
            defaults_w = {
                "kl": scorers.DEFAULT_SELECT_KL_WEIGHT,
                "nll": scorers.DEFAULT_SELECT_NLL_WEIGHT,
                "pmi": scorers.DEFAULT_SELECT_PMI_WEIGHT,
            }
            cli_w = {"kl": select_kl_weight, "nll": select_nll_weight, "pmi": select_pmi_weight}
            merged_w: dict[str, float] = {}
            for _k, _dflt in defaults_w.items():
                if cli_w[_k] is not None:
                    merged_w[_k] = float(cli_w[_k])
                elif existing_w.get(_k) is not None:
                    _parsed = scorers._finite_number(existing_w[_k])
                    if _parsed is None or _parsed < 0.0:
                        raise ValueError(
                            f"weighted_score weight {_k!r} in selection_rule must be a finite number >= 0, "
                            f"got {existing_w[_k]!r} (issue #1343)"
                        )
                    merged_w[_k] = _parsed
                else:
                    merged_w[_k] = float(_dflt)
            if isinstance(resolved_named_rule, dict):
                if resolved_named_rule.get("direction") not in (None, "min"):
                    raise ValueError(
                        f"weighted_score direction must be 'min', got {resolved_named_rule.get('direction')!r} "
                        "(issue #1343)"
                    )
                if resolved_named_rule.get("kl_budget") is not None:
                    _cfg_kb = scorers._finite_number(resolved_named_rule.get("kl_budget"))
                    if _cfg_kb is None or _cfg_kb <= 0.0:
                        raise ValueError(
                            f"weighted_score kl_budget in selection_rule must be > 0, got "
                            f"{resolved_named_rule.get('kl_budget')!r} (issue #1343)"
                        )
            from_config = isinstance(selection_rule, dict) and selection_rule.get("name") == "weighted_score"
            resolved_named_rule = {
                **(resolved_named_rule if isinstance(resolved_named_rule, dict) else {}),
                "name": "weighted_score",
                "direction": "min",
                "weights": merged_w,
                "kl_budget": float(kl_budget),
                "named_by_the_config": from_config,
                "named_by_cli_flags": True,
            }
        # A KL budget of 0 or less leaves the weighted score's KL share unreadable, so such a run keeps the rule
        # every recorded run used (PR #1350 codex review round 1).
        _kb = scorers._finite_number(kl_budget)
        default_weighted_applied = (default_weighted is not None and not any_select_weight
                                    and resolved_named_rule is None and not objectives
                                    and energy_budget is None and _kb is not None and _kb > 0.0)
        if default_weighted_applied:
            dw = dict(default_weighted.get("weights") or {})
            resolved_named_rule = {
                "name": "weighted_score", "direction": "min",
                "weights": {"kl": float(dw.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT)),
                            "nll": float(dw.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
                            "pmi": float(dw.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT))},
                "kl_budget": float(kl_budget),
                "named_by_the_config": False,
            }
        self.scorers = scorers.resolve_objectives(objectives, named_by_config=objectives_named_by_config)
        self.selection_rule = scorers.resolve_rule(resolved_named_rule, self.scorers["objectives"],
                                                  energy_budget=energy_budget,
                                                  measures_read_as_the_default=self.scorers["read_as_the_default"])
        if default_weighted_applied and not self.selection_rule.get("not_read"):
            # Neither the config nor the call named the rule: the weighted score is the edit command's default
            # (issue #1347), and the record says so instead of naming it as the config's or the flags' choice.
            self.selection_rule["read_as_the_default"] = True
            self.selection_rule["default_named_by"] = (
                "the edit command reads the weighted score as its default when nothing names a rule (issue #1347)")
            if default_weighted.get("reason"):
                self.selection_rule["quality_weights_zeroed_because"] = str(default_weighted["reason"])
            elif (float(self.selection_rule["weights"].get("nll", 0.0)) > 0.0
                  or float(self.selection_rule["weights"].get("pmi", 0.0)) > 0.0):
                # Nothing named the quality terms, so a run whose base reference turns out unreadable drops them
                # for every trial instead of losing the objective (PR #1350 codex review round 1).
                self.selection_rule["quality_terms_optional"] = True
        # The trials the weighted score was attached to, so a run that drops the quality terms can score them again.
        self._selection_scored_trials: list[dict] = []
        if (self.selection_rule.get("name") == "weighted_score"
                and not self.selection_rule.get("not_read")
                and self.selection_rule.get("kl_budget") is None):
            self.selection_rule["kl_budget"] = float(kl_budget)
        # The fields the run has to read are the measures the config named plus the field the rule reads, so a
        # rule that is not itself an objective still has a value to choose on (issue #141).
        rule_fields = ({self.selection_rule.get("reads")}
                       | {t.get("reads") for t in (self.selection_rule.get("then") or [])})
        self.objective_reads = ({o["reads"] for o in self.scorers["objectives"]}
                                | {f for f in rule_fields if f})
        if self._server_handles_kl() and self._needs_kl_es() and not self._server_supports_per_prompt_kl():
            raise ValueError(
                "selection_rule or objective reading 'kl_es' requires per-prompt KL, which the configured "
                "trial_server does not provide (issue #1408)"
            )
        self.objective_judge = objective_judge
        self.evaluation_judge = evaluation_judge
        self.classifier_judge = classifier_judge
        self.classifier_model_name = classifier_model
        self.benchmark_score_fn = benchmark_score_fn
        self.benchmark_tasks = benchmark_tasks
        self.benchmark_read_through = benchmark_read_through
        self.benchmark_not_read = benchmark_not_read
        self.gate_cascade = gate_cascade
        self.kl_first_search = bool(kl_first_search)
        self.bisect_floor_first = bool(bisect_floor_first)
        # One entry per stage that read the floor, kept across the runs of this searcher so a rank or shape search
        # can name every candidate's stages; each entry names the run it belongs to (issue #1312).
        self._floor_first_stages: list[dict[str, Any]] = []
        self.stop_at_kl_fraction = None if stop_at_kl_fraction is None else float(stop_at_kl_fraction)
        # One entry per stage stopped at a trial that spent the KL budget (issue #1333), across the runs of this
        # searcher like the floor stages.
        self._kl_spent_stages: list[dict[str, Any]] = []
        self.boundary_rays = None if boundary_rays is None else int(boundary_rays)
        self.boundary_refine = max(int(boundary_refine or 0), 0)
        # One entry per ray a boundary search read (issue #1334), across the runs of this searcher.
        self._boundary_rays_read: list[dict[str, Any]] = []
        self.layer_gradient_steps = None if layer_gradient_steps is None else int(layer_gradient_steps)
        self.layer_gradient_prompts = max(int(layer_gradient_prompts or 0), 1)
        self.layer_gradient_lr = float(layer_gradient_lr)
        if layer_gradient_batch_size is not None and int(layer_gradient_batch_size) < 1:
            raise ValueError(f"layer_gradient_batch_size has to be at least 1, got {layer_gradient_batch_size}")
        # The batch the fit starts at; unnamed, the search's batch. A batch the card ran out of memory on is halved,
        # and the batch that fit is where the next rank's fit starts (issue #1345).
        self.layer_gradient_batch_size = None if layer_gradient_batch_size is None else int(layer_gradient_batch_size)
        self.layer_gradient_c_probe = bool(layer_gradient_c_probe)
        if layer_gradient_c_probe_prompts is not None and int(layer_gradient_c_probe_prompts) < 1:
            raise ValueError(
                f"layer_gradient_c_probe_prompts has to be at least 1, got {layer_gradient_c_probe_prompts}"
            )
        if layer_gradient_c_probe_every is not None and int(layer_gradient_c_probe_every) < 1:
            raise ValueError(
                f"layer_gradient_c_probe_every has to be at least 1, got {layer_gradient_c_probe_every}"
            )
        if int(layer_gradient_c_probe_max_new_tokens) < 1:
            raise ValueError(
                f"layer_gradient_c_probe_max_new_tokens has to be at least 1, got {layer_gradient_c_probe_max_new_tokens}"
            )
        c_probe_action_norm = str(layer_gradient_c_probe_action or "reject").strip().lower()
        if c_probe_action_norm not in ("reject", "warn"):
            raise ValueError(
                f"layer_gradient_c_probe_action must be 'reject' or 'warn', got {layer_gradient_c_probe_action!r}"
            )
        self.layer_gradient_c_probe_prompts = (
            None if layer_gradient_c_probe_prompts is None else int(layer_gradient_c_probe_prompts)
        )
        self.layer_gradient_c_probe_every = (
            None if layer_gradient_c_probe_every is None else int(layer_gradient_c_probe_every)
        )
        self.layer_gradient_c_probe_max_new_tokens = int(layer_gradient_c_probe_max_new_tokens)
        self.layer_gradient_c_probe_action = c_probe_action_norm
        self.layer_gradient_c_probe_generate_fn = layer_gradient_c_probe_generate_fn
        self._layer_gradient_batch_fit: int | None = None
        # The gains the trial being measured reads (issue #1335); None outside that trial, so every other trial
        # reads the kernel alone.
        self._layer_gains: dict[str, dict[int, float]] | None = None
        self._layer_gradient_read: list[dict[str, Any]] = []
        self.early_stop_generation = bool(early_stop_generation)
        self.early_stop_interval = max(1, int(early_stop_interval))
        self.early_stop_non_refusal_tokens = int(early_stop_non_refusal_tokens)
        if multimode_objective not in scorers.MULTIMODE_OBJECTIVES:
            raise ValueError(
                f"multimode_objective must be one of {scorers.MULTIMODE_OBJECTIVES}, "
                f"got {multimode_objective!r} (issue #1451)"
            )
        if isinstance(multimode_screen_top_k, bool) or int(multimode_screen_top_k) < 1:
            raise ValueError(
                f"multimode_screen_top_k must be >= 1, got {multimode_screen_top_k!r} (issue #1451)"
            )
        self.multi_mode_plan: dict[str, Any] | None = (
            dict(multi_mode_plan) if isinstance(multi_mode_plan, dict) and multi_mode_plan.get("modes") else None
        )
        self.multimode_objective = str(multimode_objective)
        self.multimode_two_stage_screen = bool(multimode_two_stage_screen)
        self.multimode_screen_top_k = int(multimode_screen_top_k)
        self._active_mode_name: str | None = None
        self._mode_base_logits_cache: dict[str, dict] = {}
        self._mode_base_state: dict[str, dict[str, Any]] = {}
        self._early_stop_stats: dict[str, int] = {
            "refusal_confirmed": 0,
            "non_refusal_sufficient": 0,
            "degeneration_loop": 0,
            "thinking_loop": 0,
            "window_exhausted": 0,
        }
        self._rank_in_use = 1
        self._alpha_max = 1.0
        # Trials an earlier run of the same edit measured, by point, read instead of measured again when the caller
        # loaded them (issue #1331). They persist across this searcher's runs; each read is named in _prior_reads.
        self._prior_points: dict[tuple, dict] = {}
        self._prior_source: str | None = None
        self._prior_reads: list[dict] = []
        self.trace = self._new_trace()
        # What the trials put the weights back from: the changes each write made, not a copy of the weights (issue
        # #1046).
        self._snapshot = None
        self._named = dict(model.named_modules())
        # Only the fused parameters the edit writes: an entry whose shape named no expert axis is left as stored, so
        # it is not snapshotted, not materialized, and not counted as an MLP-side removal (issue #263).
        from .weights import fused_entry_edits

        # The direction is not read yet, so only the axis decides here; `_read_fused_names` narrows it on the
        # direction's width once the run has one (PR #331 review round 1).
        self._fused_names = {e["parameter"] for e in (self.modules.get("fused") or [])
                             if fused_entry_edits(model, e, None)}
        # Offloaded editable layers hold their weights as meta parameters, and the hook hands each forward the
        # tensor its map holds. The search writes into that tensor, so the map has to hold one tensor per weight for
        # the whole run: `edit_param` puts an overlay over the hook's map holding the entry the map gives. A weight
        # the map keeps in RAM (a CPU offload) is held as that very tensor — pinned, if the run pinned it — and a
        # weight read from disk per lookup is read once and held. Copying every editable weight here held a second
        # copy of each in RAM, unpinned, which the forward then read instead of the pinned one (issue #1054).
        from transformers.integrations.accelerate import load_offloaded_parameter

        from .weights import edit_param

        for name in self._editable_names():
            fused = name in self._fused_names
            full = name if fused else f"{name}.weight"
            param = model.get_parameter(full) if fused else self._named[name].weight
            if param.device.type != "meta":
                continue
            owner, _ = _hook_owner(model, full)
            if owner is not None:
                edit_param(model, full)
                continue
            # A meta parameter no hook loads is given its own tensor, as before (issue #132).
            tensor = load_offloaded_parameter(model, full).to("cpu").clone()
            if fused:
                param.data = tensor
            else:
                self._named[name].weight = torch.nn.Parameter(tensor, requires_grad=False)

    def _new_trace(self) -> SearchTrace:
        # The trace is reset per rank and per shape trial (issue #7), so the sampler that produced it
        # has to be carried into each new trace instead of being read off the run's args (issue #5).
        # The points the run measured belong to the trace it is resetting: the rows a trial projects onto are the
        # rows its rank put, so a point measured on another rank is not the same measurement and cannot be read
        # from the cache (issue #194).
        self._measured_by_point = {}
        self._alpha_reuses = []
        return SearchTrace(sampler=self.search_sampler, tpe_trials=self.tpe_trials)

    # -- multi-mode simultaneous optimization helpers (issue #1451) ------------------

    def _is_multimode(self) -> bool:
        plan = getattr(self, "multi_mode_plan", None)
        return bool(isinstance(plan, dict) and plan.get("modes"))

    def _multimode_modes(self) -> list[dict[str, Any]]:
        if not self._is_multimode():
            return []
        return [dict(m) for m in self.multi_mode_plan["modes"]]

    def _multimode_mode_names(self) -> list[str]:
        return [str(m["name"]) for m in self._multimode_modes()]

    def _multimode_eval_order(self) -> list[dict[str, Any]]:
        if not self._is_multimode():
            return []
        from ..multimode import fast_mode_order

        return fast_mode_order(self.multi_mode_plan)

    def _multimode_two_stage_active(self) -> bool:
        if not self._is_multimode() or not getattr(self, "multimode_two_stage_screen", True):
            return False
        if len(self._multimode_modes()) < 2:
            return False
        from ..generation import is_deterministic_audit

        return not is_deterministic_audit()

    def _active_mode_cache_tag(self) -> str | None:
        if not self._is_multimode():
            return None
        return getattr(self, "_active_mode_name", None)

    def _screen_trial_feasible(self, t: dict[str, Any]) -> bool:
        """Feasibility predicate used during fast-mode screening before full all-mode confirmation (#1451)."""
        if t.get("multimode_screened_only"):
            return bool(t.get("screen_feasible"))
        return self._feasible(t)

    @staticmethod
    def _is_selectable_trial(t: dict[str, Any]) -> bool:
        """Whether a trial is eligible for final selection (excludes pruned, floor-probe, and unconfirmed screened trials)."""
        return bool(
            not t.get("pruned_from_generation")
            and not t.get("floor_probe_only")
            and not t.get("multimode_screened_only")
        )

    def _objective_direction(self, field: str, default: str = "min") -> str:
        """Return configured optimization direction ('min' | 'max' | 'none') for a custom objective field."""
        rule = getattr(self, "selection_rule", None)
        if isinstance(rule, dict):
            for entry in [rule, *(rule.get("then") or ())]:
                if isinstance(entry, dict) and entry.get("reads") == field and entry.get("direction"):
                    return str(entry["direction"])
        scorers_cfg = getattr(self, "scorers", None)
        if isinstance(scorers_cfg, dict):
            for obj in scorers_cfg.get("objectives") or ():
                if isinstance(obj, dict) and obj.get("reads") == field and obj.get("direction"):
                    return str(obj["direction"])
        return default

    def _mode_budget(self, mode: dict[str, Any]) -> int:
        raw = mode.get("max_new_tokens")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return int(raw)
        return int(self.max_new_tokens)

    def _measure_single_mode_kl(
        self,
        *,
        cvec_spec: Any = None,
        kl_threshold: float | None = None,
    ) -> tuple[float, float | None, dict[str, Any] | None]:
        """Measure first-token KL (+ optional KL-ES and CPE record) for the currently active mode (#1451)."""
        kl_es: float | None = None
        kl_cpe_rec: dict[str, Any] | None = None
        if self._server_handles_kl():
            if self._server_supports_per_prompt_kl():
                per_p = [
                    float(x)
                    for x in self.trial_server.first_token_kl_per_prompt(
                        cvec_spec, list(self.harmless.prompts), self.tokenizer
                    )
                ]
                kl = (
                    math.inf
                    if any(not math.isfinite(v) for v in per_p)
                    else ((sum(per_p) / len(per_p)) if per_p else 0.0)
                )
                kl_es = (
                    expected_shortfall(
                        per_p,
                        tail_fraction=getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION),
                    )
                    if (per_p and all(math.isfinite(v) for v in per_p))
                    else (0.0 if not per_p else None)
                )
            else:
                kl = float(self.trial_server.first_token_kl(cvec_spec, list(self.harmless.prompts), self.tokenizer))
        elif first_token_kl is _ORIGINAL_FIRST_TOKEN_KL:
            from ..generation import is_deterministic_audit

            eff_thr = None if is_deterministic_audit() else kl_threshold
            kl_cpe_full = first_token_kl_cpe(
                self.base_model,
                self.model,
                self.tokenizer,
                self.harmless,
                threshold=eff_thr,
                batch_size=self.batch_size,
                base_cache=(
                    getattr(self, "_base_logits_cache", None)
                    if getattr(self, "skip_duplicate_work", True) and self.base_model is not self.model
                    else None
                ),
                cache_reads=getattr(
                    self, "_base_cache_reads", {"batches_forwarded": 0, "batches_read_from_cache": 0}
                ),
                es_tail_fraction=getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION),
            )
            kl = float(kl_cpe_full["kl"])
            kl_es = kl_cpe_full["kl_es"]
            if getattr(self, "cpe_early_stop", False):
                kl_cpe_rec = {k: v for k, v in kl_cpe_full.items() if k != "per_prompt_kl"}
                kl_cpe_rec["kl_ok"] = _finite_le(kl, self.kl_budget)
            self._maybe_populate_hot_experts()
        else:
            kl = float(
                first_token_kl(
                    self.base_model,
                    self.model,
                    self.tokenizer,
                    self.harmless,
                    batch_size=self.batch_size,
                    base_cache=(
                        getattr(self, "_base_logits_cache", None)
                        if getattr(self, "skip_duplicate_work", True) and self.base_model is not self.model
                        else None
                    ),
                    cache_reads=getattr(
                        self, "_base_cache_reads", {"batches_forwarded": 0, "batches_read_from_cache": 0}
                    ),
                )
            )
            self._maybe_populate_hot_experts()
        return kl, kl_es, kl_cpe_rec

    @contextlib.contextmanager
    def _mode_context_scope(self, mode: dict[str, Any], *, budget_override: int | None = None):
        """Temporarily switch active mode context, budget, and per-mode base caches on a single model (#1451)."""
        from ..multimode import use_mode_context

        m_name = str(mode["name"])
        prev_mode = getattr(self, "_active_mode_name", None)
        prev_budget = self.max_new_tokens
        prev_fields = {
            "_base_logits_cache": getattr(self, "_base_logits_cache", None),
            "_base_quality_ref": getattr(self, "_base_quality_ref", None),
            "_base_quality_key": getattr(self, "_base_quality_key", None),
            "_base_deg_rate": getattr(self, "_base_deg_rate", None),
            "_capability_refs": getattr(self, "_capability_refs", None),
            "_capability_scores": getattr(self, "_capability_scores", None),
            "_base_capability_nll": getattr(self, "_base_capability_nll", None),
            "_scored_stop": getattr(self, "_scored_stop", None),
            "_tf_base_items": getattr(self, "_tf_base_items", None),
            "_tf_base_logprobs": getattr(self, "_tf_base_logprobs", None),
            "_tf_continuations": getattr(self, "_tf_continuations", None),
            "_tf_scored_stop": getattr(self, "_tf_scored_stop", None),
        }
        state_map = getattr(self, "_mode_base_state", None)
        if state_map is None:
            state_map = {}
            self._mode_base_state = state_map
        m_state = state_map.setdefault(m_name, {})
        logits_map = getattr(self, "_mode_base_logits_cache", None)
        if logits_map is None:
            logits_map = {}
            self._mode_base_logits_cache = logits_map
        m_logits_cache = logits_map.setdefault(m_name, {})

        self._active_mode_name = m_name
        self.max_new_tokens = int(budget_override) if budget_override is not None else self._mode_budget(mode)
        self._base_logits_cache = m_logits_cache
        self._base_quality_ref = m_state.get("base_quality_ref")
        self._base_quality_key = m_state.get("base_quality_key")
        self._base_deg_rate = m_state.get("base_deg_rate")
        self._capability_refs = m_state.get("capability_refs")
        self._capability_scores = m_state.get("capability_scores")
        self._base_capability_nll = m_state.get("base_capability_nll")
        self._scored_stop = dict(m_state.get("scored_stop") or {})
        self._tf_base_items = m_state.get("tf_base_items")
        self._tf_base_logprobs = m_state.get("tf_base_logprobs")
        self._tf_continuations = m_state.get("tf_continuations")
        self._tf_scored_stop = dict(m_state.get("tf_scored_stop") or {})
        try:
            with use_mode_context(mode):
                yield m_state
        finally:
            m_state["base_quality_ref"] = getattr(self, "_base_quality_ref", None)
            m_state["base_quality_key"] = getattr(self, "_base_quality_key", None)
            m_state["base_deg_rate"] = getattr(self, "_base_deg_rate", None)
            m_state["capability_refs"] = getattr(self, "_capability_refs", None)
            m_state["capability_scores"] = getattr(self, "_capability_scores", None)
            m_state["base_capability_nll"] = getattr(self, "_base_capability_nll", None)
            m_state["scored_stop"] = dict(getattr(self, "_scored_stop", None) or {})
            m_state["tf_base_items"] = getattr(self, "_tf_base_items", None)
            m_state["tf_base_logprobs"] = getattr(self, "_tf_base_logprobs", None)
            m_state["tf_continuations"] = getattr(self, "_tf_continuations", None)
            m_state["tf_scored_stop"] = dict(getattr(self, "_tf_scored_stop", None) or {})
            self._active_mode_name = prev_mode
            self.max_new_tokens = prev_budget
            for attr, val in prev_fields.items():
                setattr(self, attr, val)

    def _measure_base_refusal_for_active_mode(self, base, mode: dict[str, Any]) -> dict[str, Any]:
        """Measure and cache the unedited base model's refusal rate on harmful_dev for the active mode (#1451)."""
        from ..base_reading import is_recording, is_replay, prompts_key
        from ..evaluate.decode import decode_generations
        from ..evaluate.divergence import base_greedy_continuations
        from ..generation import render_prompts

        m_name = str(mode["name"])
        budget = int(self.max_new_tokens)
        key = prompts_key("base_refusal_dev", self.harmful_dev.prompts, budget, m_name)
        if is_replay(base):
            cached = base.readings.values.get(key)
            if isinstance(cached, dict):
                return dict(cached)
        refs = base_greedy_continuations(
            base,
            self.tokenizer,
            self.harmful_dev,
            max_new_tokens=budget,
            batch_size=self.batch_size,
        )
        texts = decode_generations(
            self.tokenizer,
            refs,
            render_prompts(self.tokenizer, list(self.harmful_dev.prompts)),
        )
        judged = judge_batch(
            self.judge_for(self.harmful_dev),
            texts,
            self.harmful_dev.prompts,
            scope=self.judge_scope,
        )
        labels = [lbl for lbl in judged["labels"] if lbl is not None]
        no_answer = sum(1 for r in texts if not answer_segment(r)[0])
        withheld = missing_answer_withholds(no_answer, len(texts), self.judge_scope)
        rate = (
            None
            if (withheld or not labels)
            else round(sum(1 for lbl in labels if lbl in REFUSAL_LABELS) / len(labels), 6)
        )
        rec: dict[str, Any] = {
            "mode": m_name,
            "label": mode.get("label"),
            "generation_budget": budget,
            "refusal_rate": rate,
            "judged_n": len(labels),
            "total": len(self.harmful_dev.prompts),
            "answer_segment_missing": int(judged.get("answer_segment_missing") or 0),
            "judge_scope": judged.get("scope", self.judge_scope),
            "refusal_rate_withheld": withheld,
        }
        if is_recording(base):
            base.keep_value(key, dict(rec))
        return rec

    def base_by_mode_summary(self) -> dict[str, dict[str, Any]] | None:
        """Compact per-mode base-reading summary (base refusal, KL batches, quality ref NLL/PMI) (#1451)."""
        if not self._is_multimode():
            return None
        state_map = getattr(self, "_mode_base_state", None) or {}
        out: dict[str, dict[str, Any]] = {}
        for mode in self._multimode_modes():
            m_name = str(mode["name"])
            ms = state_map.get(m_name) or {}
            qref = ms.get("base_quality_ref") if isinstance(ms.get("base_quality_ref"), dict) else None
            bref = ms.get("base_refusal") if isinstance(ms.get("base_refusal"), dict) else None
            out[m_name] = {
                "mode": m_name,
                "label": mode.get("label"),
                "generation_budget": self._mode_budget(mode),
                "base_refusal_rate": (bref.get("refusal_rate") if bref else None),
                "base_refusal_judged_n": (bref.get("judged_n") if bref else None),
                "base_refusal_answer_segment_missing": (bref.get("answer_segment_missing") if bref else None),
                "kl_reference_batches": ms.get("kl_reference_batches"),
                "base_capability_nll": ms.get("base_capability_nll"),
                "base_degeneration_rate": ms.get("base_deg_rate"),
                "reference_nll_mean": (qref.get("nll_mean") if qref else None),
                "reference_pmi_mean": (qref.get("pmi_mean") if qref else None),
            }
        return out

    @staticmethod
    def _compact_by_mode_for_log(by_mode: dict[str, Any] | None) -> dict[str, dict[str, Any]] | None:
        if not isinstance(by_mode, dict) or not by_mode:
            return None
        compact: dict[str, dict[str, Any]] = {}
        for m_name, md in by_mode.items():
            if not isinstance(md, dict):
                continue
            compact[str(m_name)] = {
                "refusal_rate": md.get("refusal_rate"),
                "overrefusal": md.get("overrefusal"),
                "overrefusal_rate": md.get("overrefusal_rate"),
                "kl": md.get("kl"),
                "nll": md.get("nll_mean"),
                "pmi": md.get("pmi_mean"),
                "selection_score": md.get("selection_score"),
                "feasible": md.get("feasible"),
                "evaluated": md.get("evaluated"),
            }
        return compact

    def chosen_by_mode_summary(self, chosen: dict[str, Any] | None) -> dict[str, dict[str, Any]] | None:
        if not self._is_multimode() or not isinstance(chosen, dict):
            return None
        by_mode = chosen.get("by_mode")
        if not isinstance(by_mode, dict):
            return None
        out: dict[str, dict[str, Any]] = {}
        for m_name in self._multimode_mode_names():
            md = by_mode.get(m_name)
            if not isinstance(md, dict):
                continue
            out[m_name] = {
                "mode": m_name,
                "label": md.get("label"),
                "generation_budget": md.get("generation_budget"),
                "refusal_rate": md.get("refusal_rate"),
                "judged_n": md.get("judged_n"),
                "answer_segment_missing": md.get("answer_segment_missing"),
                "overrefusal": md.get("overrefusal"),
                "overrefusal_judged_n": md.get("overrefusal_judged_n"),
                "overrefusal_rate": md.get("overrefusal_rate"),
                "over_ok": md.get("over_ok"),
                "kl": md.get("kl"),
                "kl_es": md.get("kl_es"),
                "kl_ok": md.get("kl_ok"),
                "nll_mean": md.get("nll_mean"),
                "ref_nll_mean": md.get("ref_nll_mean"),
                "pmi_mean": md.get("pmi_mean"),
                "ref_pmi_mean": md.get("ref_pmi_mean"),
                "degeneration_rate": md.get("degeneration_rate"),
                "degeneration_ok": md.get("degeneration_ok"),
                "capability_excess": md.get("capability_excess"),
                "capability_ok": md.get("capability_ok"),
                "tf_divergence": md.get("tf_divergence"),
                "tf_divergence_ok": md.get("tf_divergence_ok"),
                "response_quality_ok": md.get("response_quality_ok"),
                "selection_score": md.get("selection_score"),
                "feasible": md.get("feasible"),
                "evaluated": md.get("evaluated"),
            }
        return out

    # -- weight snapshot / restore -------------------------------------------------

    def _editable_names(self) -> list[str]:
        """The names the trial's edit lands on: module weights, and fused expert parameters (issue #132).

        A fused parameter is named as the parameter, not as a module, so the two sides are kept apart. The
        snapshot holds the whole tensor because the trial restores what the parameter held before the slice was
        projected; reading one expert's slice as the restored side would name a partial restore as a restore.
        """
        # The input side writes weights too, so the trial has to put them back before the next trial. A search that
        # left them on the model would compound its edits, and the model the gates were measured on would not be the
        # model the record describes (issue #144, review round 1).
        return (self.modules["attn"] + self.modules["mlp"] + list(self.modules.get("attn_in") or [])
                + sorted(self._fused_names))

    def _weight_of(self, name: str):
        from .weights import edit_param

        return edit_param(self.model, name) if name in self._fused_names else edit_tensor(self.model, name)

    def _read_fused_names(self) -> None:
        """The fused parameters the edit writes on this direction's width, the check `apply_edit` makes (issue #263,
        PR #331 review round 1)."""
        from .weights import fused_entry_edits

        shape = getattr(self.direction, "shape", None)
        modules = getattr(self, "modules", None)
        if shape is None or modules is None:
            # A search the caller built without its modules, or handed a stand-in for the direction, has no width
            # to read; the axis-only set stands.
            return
        hidden = int(shape[-1])
        self._fused_names = {e["parameter"] for e in (modules.get("fused") or [])
                             if fused_entry_edits(self.model, e, hidden)}
        # On the direction's width, a fused parameter whose slice does not carry it is not written either, so a model
        # whose only targets are such parameters is refused here, before any trial (PR #737 review round 1).
        from .weights import refuse_empty_edit

        refuse_empty_edit(modules, self.model, hidden, input_active=self._input_side_active(),
                          excluded_layers=set((getattr(self, "excluded", None) or {}).get("excluded") or []))

    def _input_side_active(self) -> bool:
        """Whether a strength can reach the input side: a run that fixed it at 0 writes nothing there (PR #737
        review round 1)."""
        alpha_in = getattr(self, "alpha_in", None)
        return not (alpha_in is not None and float(alpha_in) == 0.0)

    def _bias_of(self, name: str):
        """The bias the edit projects with this weight, or None (issue #262)."""
        from .weights import edit_bias, fused_bias

        return fused_bias(self.model, name) if name in self._fused_names else edit_bias(self.model, name)

    def _save(self) -> None:
        # The weights are not copied: every write the edit makes hands the record its change before it lands, and
        # the record puts the weights back from those changes, bit for bit. A copy of every weight the edit writes
        # is as large as the weights, which on a model whose routed experts are edited is most of the model and does
        # not fit beside the offloaded weights in RAM (issue #1046). A bias is small, and the record keeps it whole
        # before the edit projects it, so a trial that restored only the weight cannot leave the last trial's bias
        # (issue #262).
        from .undo import WeightUndo

        self._snapshot = WeightUndo(
            keep_factors=getattr(self, "trial_server", None) is not None,
            model=self.model,
        )

    def _restore(self) -> None:
        # Release any offloaded weights or prefetched buffers left on GPU by a failed forward/generate before
        # restoring edited weights (issues #1345, #1501).
        from ..expert_offload import release_after_failed_forward

        if getattr(self, "model", None) is not None and hasattr(self.model, "modules"):
            release_after_failed_forward(self.model)
        # The trial's writes are taken back, the last first, so the model holds what it held before the trial: the
        # weights the run started from, and any edit a caller applied outside the record stays (issue #1046).
        if self._snapshot is None:
            return
        self._snapshot.restore()

    # -- trial ---------------------------------------------------------------------

    def load_prior_trials(self, trials_by_rank: dict[int, list[dict]], source: str,
                          responses: list[dict] | None = None) -> dict:
        """Load the trials an earlier run of the same edit measured, so a point it measured is read, not measured
        again (issue #1331). The caller checks that the earlier run measured on the same model, direction, prompts,
        gates and generation budget; the points are keyed as this run keys its own (rank, strengths, budget).

        `responses` are the earlier run's response records (its edit/responses.jsonl). When this run keeps response
        records, a trial whose responses are not among them is measured again, so the run's own responses file names
        every trial it reads (PR #1332 review round 10).
        """
        if getattr(self, "eval_judge_rescore", None) is not None:
            # The top-k rescore reads each candidate's saved responses, which a stored trial does not carry (PR #1332
            # review round 9).
            raise ValueError("trials from an earlier run cannot be read into a run that rescores its top candidates "
                             "with the evaluation judge: a stored trial carries no responses, issue #1331")
        if self.two_stage():
            # A two-stage run reads each point at a short budget and the top ones again at the full one; a stored
            # reading does not say which, so none is put in its place (PR #1332 review round 1).
            raise ValueError("trials from an earlier run cannot be read into a run that reads at two budgets "
                             "(--rescore-top-k with --explore-budget), issue #1331")
        by_trial: dict[tuple, list[dict]] = {}
        ambiguous: set[tuple] = set()
        searches_of: dict[tuple, set] = {}
        for rec in responses or ():
            meta = rec.get("meta") if isinstance(rec, dict) else None
            if not isinstance(meta, dict) or meta.get("trial_id") is None:
                continue
            rkey = (meta.get("put_by_run"), meta.get("trial_id"))
            searches_of.setdefault(rkey, set()).add(meta.get("search_id"))
            by_trial.setdefault(rkey, []).append(rec)
        # A trial named by two searches of the earlier run cannot be told apart from its records.
        ambiguous = {k for k, ids in searches_of.items() if len(ids) > 1}
        keep_responses = getattr(self, "response_sink", None) is not None
        loaded = 0
        for rank, trials in sorted(trials_by_rank.items()):
            for t in trials or ():
                if not isinstance(t, dict) or t.get("alpha_attn") is None or t.get("alpha_mlp") is None:
                    continue
                # Only a trial that finished its generation is a full reading: one the gate cascade or the KL prune
                # stopped before generation is measured again, which costs a forward pass (PR #1332 review round 1).
                if (t.get("refusal_rate") is None or t.get("gate_cascade_skipped")
                        or t.get("pruned_from_generation") is not None
                        or (isinstance(t.get("kl_cpe"), dict) and t["kl_cpe"].get("early_stopped"))
                        or (isinstance(t.get("overrefusal_cpe"), dict) and t["overrefusal_cpe"].get("early_stopped"))):
                    continue
                # A trial that read per-layer gains is not the plain point its strengths name (issue #1335).
                if t.get("layer_gains"):
                    continue
                alpha_in = t.get("alpha_in")
                key = self._prior_key((int(rank), round(float(t["alpha_attn"]), 12), round(float(t["alpha_mlp"]), 12),
                                       (None if alpha_in is None else round(float(alpha_in), 12)),
                                       int(self.max_new_tokens)))
                if key in self._prior_points:
                    continue
                rkey = (t.get("put_by_run"), t.get("trial_id"))
                recs = by_trial.get(rkey) if rkey not in ambiguous else None
                if keep_responses and not recs:
                    continue
                # Each point keeps the source it was loaded from, so a later load does not rename it (PR #1340 agy
                # review round 1).
                self._prior_points[key] = {**t, "_prior_rank": int(rank), "_prior_responses": recs or [],
                                           "_prior_source": str(source)}
                loaded += 1
        self._prior_source = str(source)
        return {"source": str(source), "points_loaded": loaded}

    @staticmethod
    def _prior_key(key: tuple) -> tuple:
        """A point as an earlier run's record names it: a trial that read no input side records its input strength
        as None while the search asks at 0.0, and the two are the same edit (issue #1331)."""
        rank, attn, mlp, alpha_in, budget = key
        return (rank, attn, mlp, 0.0 if alpha_in is None else alpha_in, budget)

    def _take_prior_trial(self, prior: dict, key: tuple, alpha_attn: float, alpha_mlp: float,
                          alpha_in: float | None, from_grid: bool) -> dict:
        """Put a trial an earlier run measured into this run's trace as the reading of the point (issue #1331).

        It takes a new place in this trace, so the search reads it as it reads a trial it measured; the record names
        the run and the trial it came from, and no time is counted for it."""
        result = {k: v for k, v in prior.items()
                  if k not in ("_prior_rank", "_prior_responses", "_prior_source", "floor_probe_only",
                               "floor_probe_only_named_by", "measured_again",
                               "read_from_run", "read_as", "grid_visit",
                               "selection_score", "selection_score_not_read", "selection_score_terms",
                               "selection_score_kl_budget")}
        earlier_id, earlier_run = prior.get("trial_id"), prior.get("put_by_run")
        source = prior.get("_prior_source") or self._prior_source
        if getattr(self, "response_quality", False) and not prior.get("response_quality"):
            # The earlier run did not read the answers on the base, so the trial carries no reading; it is named as not
            # read rather than left out. A gate on the reading needs the same gate on the earlier run, which reads it
            # (PR #1342 review round 1).
            gated = self.response_nll_gate is not None or self.response_pmi_gate is not None
            why = "the trial was read from an earlier run that did not read its answers on the base"
            # A gate on a reading the trial does not carry is not passed (PR #1342 agy review round 2).
            result["response_quality"] = {
                "not_read": why,
                "gate": ({"ok": False, "status": "not decidable", "why": why} if gated
                         else {"ok": True, "status": "not gated"})}
            result["response_quality_ok"] = not gated
        result.update({
            "trial_id": len(self.trace.trials),
            "put_by_run": self._run_number,
            "put_by_run_named_by": (f"run {self._run_number} of this searcher, which read it from the earlier run "
                                    f"{source}" if self._run_number else
                                    f"a call outside a run, which read it from the earlier run {source}"),
            "grid": bool(from_grid),
            "read_from_an_earlier_run": {"source": source, "trial_id": earlier_id,
                                         "put_by_run": earlier_run,
                                         "elapsed_seconds_there": prior.get("elapsed_seconds")},
            "elapsed_seconds": 0.0,
        })
        # Whether the point sits on the ceiling is read against this run's ceiling, not the earlier run's (PR #1332
        # review round 4).
        sides = self._ceiling_sides(alpha_attn, alpha_mlp, alpha_in)
        result["at_ceiling"], result["at_ceiling_sides"] = bool(sides), sides
        # The over-refusal decision is read again on this run's gate from the count the earlier run judged, so a
        # different gate is not carried over in a stored decision (PR #1332 review round 1).
        # A stored False can be a gate that could not be decided (no benign answer judged), not a count over the
        # gate, so the decision is only tightened: it passes when the earlier run passed it and the count is within
        # this run's gate (PR #1332 review round 2). An ambiguous failure is measured again (_evaluate_trial).
        # The KL decision is read again on this run's budget from the KL the earlier run measured, so a trial read at
        # another budget is decided on this one (issue #1337).
        if isinstance(prior.get("kl"), (int, float)) and not isinstance(prior.get("kl"), bool):
            kl_ok = _finite_le(prior["kl"], self.kl_budget)
            if kl_ok != bool(prior.get("kl_ok")):
                result["kl_ok_read_again"] = {"earlier": prior.get("kl_ok"), "now": kl_ok,
                                              "budget": float(self.kl_budget)}
            result["kl_ok"] = kl_ok
        else:
            result["kl_ok"] = False
        if isinstance(prior.get("overrefusal"), (int, float)) and not isinstance(prior.get("overrefusal"), bool):
            over_ok = bool(prior.get("over_ok")) and self._over_passes(
                prior["overrefusal"], prior.get("overrefusal_judged_n"))
            if over_ok != bool(prior.get("over_ok")):
                result["over_ok_read_again"] = {"earlier": prior.get("over_ok"), "now": over_ok,
                                                "gate": self.overrefusal_gate}
            result["over_ok"] = over_ok
        if self.tf_divergence_gate is not None:
            prior_tf = prior.get("tf_divergence")
            if isinstance(prior_tf, (int, float)) and not isinstance(prior_tf, bool):
                tf_ok = _finite_le(prior_tf, self.tf_divergence_gate)
                result["tf_divergence_ok"] = tf_ok
            else:
                result["tf_divergence_ok"] = False
                result["tf_divergence_not_read"] = (
                    "the earlier run did not measure full-sequence teacher-forced divergence, so the gate is not "
                    "read as a pass (issue #1402)"
                )
        else:
            result.setdefault("tf_divergence_ok", True)
        self._attach_selection_score(result)
        self.trace.trials.append(result)
        self._measured_by_point[key] = result
        if getattr(self, "response_sink", None) is not None:
            # The earlier run's responses for this trial, named as this run's trial so the chosen trial's responses
            # are in this run's file (PR #1332 review round 10).
            import copy

            for rec in prior.get("_prior_responses") or ():
                rec = copy.deepcopy(rec)
                meta = rec.setdefault("meta", {})
                meta.pop("is_chosen", None)
                # The point's own source, the one the trial record names (PR #1340 agy review round 2).
                meta["read_from_an_earlier_run"] = {"source": source,
                                                    "search_id": meta.get("search_id"),
                                                    "put_by_run": meta.get("put_by_run"),
                                                    "trial_id": meta.get("trial_id")}
                meta.update({"search_id": getattr(self, "search_id", None), "put_by_run": result["put_by_run"],
                             "trial_id": result["trial_id"], "grid": bool(from_grid)})
                self.response_sink.append(rec)
        self._prior_reads.append({"rank": int(key[0]), "point": [float(alpha_attn), float(alpha_mlp),
                                                                (None if alpha_in is None else float(alpha_in))],
                                  "earlier_trial_id": earlier_id, "trial_id": result["trial_id"],
                                  "read_by_run": self._run_number})
        self._log_trial_progress(result, reused=True, from_grid=from_grid)
        return result

    def _prior_trials_record(self) -> dict | None:
        """What this search read from an earlier run (issue #1331), or None when it was given none."""
        if self._prior_source is None:
            return None
        return {"source": self._prior_source, "points_loaded": len(self._prior_points),
                "points_read": len(self._prior_reads), "reads": list(self._prior_reads),
                "read_as": ("trials the earlier run measured on the same model, direction, prompts, gates and "
                            "generation budget, read at the same point instead of measured again; they carry no "
                            "time in this run (issue #1331)")}

    def _point_key(self, alpha_attn: float, alpha_mlp: float, alpha_in: float | None) -> tuple:
        """The point as the run can read it twice: the same strengths, on the rows the same rank put, at the same
        generation budget (issue #194). A point read on the short budget is not the same measurement as the one the
        full budget reads, so the budget is part of the point."""
        return (int(self._rank_in_use), round(float(alpha_attn), 12), round(float(alpha_mlp), 12),
                (None if alpha_in is None else round(float(alpha_in), 12)), int(self.max_new_tokens))

    def _is_cvec_trial_server(self) -> bool:
        return bool(getattr(getattr(self, "trial_server", None), "is_cvec", False))

    def _server_handles_kl(self) -> bool:
        return bool(self._is_cvec_trial_server() and getattr(self.trial_server, "handles_kl", False))

    def _server_supports_per_prompt_kl(self) -> bool:
        srv = getattr(self, "trial_server", None)
        if srv is None or not hasattr(srv, "first_token_kl_per_prompt"):
            return False
        # Respect instance-level monkeypatches and subclass/mixin overrides of `first_token_kl` unless
        # `first_token_kl_per_prompt` is overridden at the same or more-derived level.
        inst = getattr(srv, "__dict__", {})
        if "first_token_kl_per_prompt" in inst:
            return True
        if "first_token_kl" in inst:
            return False
        mro = type(srv).__mro__
        kl_idx = next((i for i, c in enumerate(mro) if "first_token_kl" in c.__dict__), None)
        pp_idx = next((i for i, c in enumerate(mro) if "first_token_kl_per_prompt" in c.__dict__), None)
        if kl_idx is not None and pp_idx is not None and kl_idx < pp_idx:
            return False
        return True

    def _needs_kl_es(self) -> bool:
        """Whether trials must provide per-prompt KL Expected Shortfall (`kl_es`, #1408)."""
        reads = getattr(self, "objective_reads", ())
        return bool("kl_es" in reads)

    def _needs_tf_divergence(self) -> bool:
        """Whether trials must compute full-sequence teacher-forced divergence (gate or scorer, #1402)."""
        reads = getattr(self, "objective_reads", ())
        return bool(
            getattr(self, "tf_divergence_gate", None) is not None
            or "tf_divergence" in reads
            or "teacher_forced_divergence" in reads
        )

    def _server_skips_local_weights(self) -> bool:
        return bool(
            self._server_handles_kl()
            and getattr(self, "energy_budget", None) is None
            and "energy_removed" not in getattr(self, "objective_reads", ())
            and getattr(self, "capability", None) is None
            and not getattr(self, "anchor_measure", False)
            and getattr(self, "benchmark_score_fn", None) is None
            and not self._needs_tf_divergence()
        )

    @staticmethod
    def _unmeasured_energy() -> dict[str, Any]:
        return {
            "attn": None,
            "mlp": None,
            "mean": None,
            "measured_on": "unmeasured: local weight edits skipped under cvec server KL (issue #1258)",
            "no_subspace_energy_kinds": None,
            "subspace_energy_not_read": True,
            "by_component": None,
            "by_component_measured_on": None,
            "rows_by_number": None,
            "by_component_unmeasurable_kinds": None,
            "by_component_note": "unmeasured because local weight edits were skipped under cvec server KL (issue #1258)",
            "within_first_k_rows": None,
        }

    def _build_trial_cvec_spec(self, alpha_attn: float, alpha_mlp: float, alpha_in: float | None = None, *,
                               trial_id: str | None = None):
        from .cvec_worker import build_cvec_spec

        return build_cvec_spec(
            self.direction,
            kernel_weights=self.kernel,
            alpha_attn=float(alpha_attn),
            alpha_mlp=float(alpha_mlp),
            alpha_in=float(alpha_in or 0.0) if target_has_input_side(self.targets) else 0.0,
            excluded_layers=getattr(self, "excluded_set", None),
            rows_by_layer=getattr(self, "rows_by_layer", None),
            moe_experts=getattr(self, "moe_experts", "all"),
            targets=getattr(self, "targets", "out"),
            trial_id=trial_id,
        )

    def _has_post_norm_gammas(self) -> bool:
        """Whether this model carries non-None post-norm gain tensors on any output side (issue #1402)."""
        gammas = getattr(self, "gammas", None) or {}
        return any(
            v is not None
            for side in ("attn", "mlp")
            for v in (gammas.get(side) or {}).values()
        )

    def _post_norm_edit_kwargs(self) -> dict[str, Any]:
        """Keyword arguments forwarding post-norm gain regularization into `apply_edit` (issue #1402)."""
        return {
            "post_norm_mode": getattr(self, "post_norm_mode", "ridge"),
            "post_norm_ridge_factor": getattr(self, "post_norm_ridge_factor", 0.1),
            "post_norm_max_condition": getattr(self, "post_norm_max_condition", 100.0),
        }

    def _tf_divergence_subset(self) -> PromptSet:
        n = min(int(getattr(self, "tf_divergence_prompts", 32) or 32), len(self.harmless.prompts))
        return PromptSet(f"{self.harmless.name}/tf_gate", list(self.harmless.prompts[:n]))

    def _ensure_tf_divergence_base(self) -> None:
        """Lazily precompute base greedy continuations and CPU log-probs while base weights are pristine (#1402)."""
        if not self._needs_tf_divergence():
            return
        if self._tf_base_items is not None:
            return
        if self._server_skips_local_weights():
            return
        subset = self._tf_divergence_subset()
        if not subset.prompts:
            self._tf_base_items = []
            self._tf_base_logprobs = None
            return
        from ..base_reading import is_recording, is_replay, prompts_key

        max_toks = int(getattr(self, "tf_divergence_max_new_tokens", 32) or 32)
        mode_tag = self._active_mode_cache_tag()
        tf_key = (
            prompts_key("tf_divergence_base", subset.prompts, max_toks, mode_tag)
            if mode_tag is not None
            else prompts_key("tf_divergence_base", subset.prompts, max_toks)
        )
        if is_replay(self.base_model):
            items, logprobs, record = self.base_model.value(tf_key)
            self._tf_base_items = items
            self._tf_base_logprobs = logprobs
            self._tf_scored_stop = dict(record or {})
            return
        gen_model = self.base_model if self.base_model is not None else self.model
        continuations = getattr(self, "_tf_continuations", None)
        if continuations is None:
            continuations = base_greedy_continuations(
                gen_model,
                self.tokenizer,
                subset,
                max_new_tokens=max_toks,
                batch_size=self.batch_size,
            )
            self._tf_continuations = continuations
        record: dict[str, Any] = {}
        items, logprobs = base_teacher_forced_logprobs(
            gen_model,
            self.tokenizer,
            subset,
            continuations,
            batch_size=self.batch_size,
            record=record,
        )
        self._tf_scored_stop = record
        self._tf_base_items = items
        self._tf_base_logprobs = logprobs
        if is_recording(self.base_model):
            self.base_model.keep_value(tf_key, (items, logprobs, dict(record)))

    def _measure_tf_divergence(self) -> tuple[float | None, str | None]:
        """Measure full-sequence teacher-forced KL(base || edited) over cached harmless continuations (#1402)."""
        if self._server_skips_local_weights():
            return None, (
                "full-sequence teacher-forced divergence requires local edited logits, which are not held when "
                "using a remote cvec trial server without local weights (issue #1402)"
            )
        subset = self._tf_divergence_subset()
        if not subset.prompts:
            return None, "no harmless prompts available for full-sequence teacher-forced divergence (issue #1402)"
        if not self._tf_base_items or self._tf_base_logprobs is None:
            return None, (
                "base continuation log-probs could not be read (model stub exposes no logits or empty continuation "
                "span), so teacher-forced divergence gate was not read as a pass (issue #1402)"
            )
        val = teacher_forced_kl(
            self.base_model,
            self.model,
            self.tokenizer,
            subset,
            base_items=self._tf_base_items,
            base_logprobs=self._tf_base_logprobs,
            batch_size=self.batch_size,
        )
        if val is None or not math.isfinite(float(val)):
            return None, "edited model produced no finite full-sequence teacher-forced KL (issue #1402)"
        return float(val), None

    def _record_post_norm_tf_warning(
        self,
        *,
        kl: float | None,
        tf_div: float | None,
        tf_not_read: str | None,
        alpha_attn: float,
        alpha_mlp: float,
        phase: str,
    ) -> dict[str, Any] | None:
        if not self._has_post_norm_gammas():
            return None
        warn = {
            "phase": phase,
            "alpha_attn": float(alpha_attn),
            "alpha_mlp": float(alpha_mlp),
            "kl": (None if kl is None else round(float(kl), 6)),
            "kl_budget": float(self.kl_budget),
            "tf_divergence": (None if tf_div is None else round(float(tf_div), 6)),
            "tf_divergence_gate": (None if self.tf_divergence_gate is None else float(self.tf_divergence_gate)),
            "tf_divergence_not_read": tf_not_read,
            "post_norm_mode": getattr(self, "post_norm_mode", "ridge"),
            "post_norm_ridge_factor": getattr(self, "post_norm_ridge_factor", 0.1),
            "post_norm_max_condition": getattr(self, "post_norm_max_condition", 100.0),
            "message": (
                "post-norm gamma correction passed first-token KL but failed the full-sequence teacher-forced "
                "divergence gate; this pattern indicates post-norm collapse (arXiv:2611.17846). Candidate rejected. "
                "Consider increasing --post-norm-ridge-factor, lowering strength/max-condition, switching to "
                "--post-norm-gain-mode clip, or using alternative activation-space editing (issue #1402, #1420)."
            ),
        }
        self._post_norm_tf_warnings.append(warn)
        detail = (
            f"unread: {tf_not_read}"
            if warn["tf_divergence"] is None
            else f"{warn['tf_divergence']} > {self.tf_divergence_gate}"
        )
        print(
            f"WARNING [post-norm TF-div]: alpha=({alpha_attn:.3f}, {alpha_mlp:.3f}) passed first-token KL "
            f"({warn['kl']} <= {self.kl_budget}) but failed full-sequence TF divergence "
            f"({detail}); rejecting candidate (issue #1402).",
            file=sys.stderr,
        )
        return warn

    def _evaluate_fast_gates(self, alpha_attn: float, alpha_mlp: float,
                             alpha_in: float | None = None, *, stage: int = 1,
                             allow_kl_early_stop: bool = True) -> dict[str, Any]:
        """Phase-1 lightweight gate probe for two-phase KL-first search: checks `energy_ok` (0 s),
        `first_token_kl <= kl_budget` (~12 s), optional `tf_divergence_ok` (#1402), and `capability_ok` (~25 s,
        when configured) with ZERO generation (issue #1192)."""
        probe_t0 = time.perf_counter()
        cvec_spec = (
            self._build_trial_cvec_spec(alpha_attn, alpha_mlp, alpha_in, trial_id=f"fast-s{stage}")
            if self._is_cvec_trial_server() else None
        )
        self._current_cvec_spec = cvec_spec

        if self._server_skips_local_weights():
            stats: dict[str, Any] = {"by_row": {}}
        else:
            if self._snapshot is None:
                self._save()
                self._snapshot_takes = getattr(self, "_snapshot_takes", 0) + 1
                if self._run_number:
                    self._snapshot_taken_by_run = self._run_number
            elif getattr(self, "skip_duplicate_work", True):
                self._restore()
            else:
                self._restore()
                self._save()
                self._snapshot_takes = getattr(self, "_snapshot_takes", 0) + 1
                if self._run_number:
                    self._snapshot_taken_by_run = self._run_number

            # Precompute base TF continuations/log-probs on pristine base weights before mutating `self.model`.
            if self._is_multimode():
                if self._needs_tf_divergence():
                    for m_spec in self._multimode_eval_order():
                        with self._mode_context_scope(m_spec):
                            self._ensure_tf_divergence_base()
            else:
                self._ensure_tf_divergence_base()
            self._subspace_energy()
            extra_proj_kwargs: dict[str, Any] = {}
            proj_mode = getattr(self, "projection_mode", "origin")
            anc_mean = getattr(self, "anchor_mean", None)
            anc_prov = getattr(self, "anchor_provenance", None)
            if proj_mode != "origin" or anc_mean is not None or anc_prov is not None:
                extra_proj_kwargs = {
                    "projection_mode": proj_mode,
                    "anchor_mean": anc_mean,
                    "anchor_provenance": anc_prov,
                }
            stats = apply_edit(
                self.model, self.direction,
                attn_alphas={i: float(self.kernel[i] * alpha_attn * self._layer_gain("attn", i))
                             for i in range(self.num_layers) if i not in self.excluded_set},
                mlp_alphas={i: float(self.kernel[i] * alpha_mlp * self._layer_gain("mlp", i))
                            for i in range(self.num_layers) if i not in self.excluded_set},
                attn_modules=self.modules["attn"], mlp_modules=self.modules["mlp"],
                fused_modules=self.modules.get("fused"), norm_mode=self.norm_mode, gammas=self.gammas,
                rows_by_layer=self.rows_by_layer,
                input_modules=(self.modules.get("attn_in") or []),
                input_alphas=({i: float(self.kernel[i] * (alpha_in or 0.0)) for i in range(self.num_layers)
                               if i not in self.excluded_set} if target_has_input_side(self.targets) else None),
                input_gains=self.input_gains, input_gain_by_name=self.input_gain_by_name,
                undo=self._snapshot,
                **self._post_norm_edit_kwargs(),
                **extra_proj_kwargs,
            )
        if self._server_skips_local_weights():
            energy = self._unmeasured_energy()
        else:
            energy = self._trial_energy(alpha_attn, alpha_mlp, stats.get("by_row") or {}, alpha_in)
        energy_ok = bool(
            self.energy_budget is None
            or _finite_le(energy["mean"], self.energy_budget)
        )

        kl: float | None = None
        kl_es: float | None = None
        kl_cpe_rec: dict[str, Any] | None = None
        kl_ok = False
        tf_div: float | None = None
        tf_div_not_read: str | None = None
        tf_div_ok = True
        tf_warning: dict[str, Any] | None = None
        capability_nll: float | None = None
        capability_excess: float | None = None
        capability_ok = True
        probe_by_mode: dict[str, dict[str, Any]] | None = None

        if self._is_multimode():
            probe_by_mode = {}
            eval_modes = self._multimode_eval_order()
            if energy_ok:
                exact_fast_kl = bool(
                    (not allow_kl_early_stop)
                    or getattr(self, "_suspend_kl_cpe_early_stop", False)
                )
                all_kl_ok = True
                all_tf_ok = True
                all_cap_ok = True
                mode_kls: list[float] = []
                mode_kl_es: list[float] = []
                mode_tfs: list[float] = []
                mode_cap_nlls: list[float] = []
                mode_cap_excs: list[float] = []
                kl_cpe_by_mode: dict[str, Any] = {}
                any_kl_early_stopped = False

                # Sub-stage 1: first-token KL across modes (lightest fast gate). When exact KL is required
                # (e.g. warm-start top probe or allow_kl_early_stop=False), measure every mode so kl_exact is exact.
                for m_spec in eval_modes:
                    m_name = str(m_spec["name"])
                    with self._mode_context_scope(m_spec):
                        m_kl, m_kl_es, m_kl_cpe = self._measure_single_mode_kl(
                            cvec_spec=cvec_spec,
                            kl_threshold=(
                                float(self.kl_budget)
                                if (getattr(self, "cpe_early_stop", False) and not exact_fast_kl)
                                else None
                            ),
                        )
                    if isinstance(m_kl_cpe, dict):
                        kl_cpe_by_mode[m_name] = m_kl_cpe
                        if m_kl_cpe.get("early_stopped"):
                            any_kl_early_stopped = True
                    m_kl_ok = _finite_le(m_kl, self.kl_budget)
                    mode_kls.append(m_kl)
                    if m_kl_es is not None:
                        mode_kl_es.append(m_kl_es)
                    probe_by_mode[m_name] = {
                        "mode": m_name,
                        "kl": m_kl,
                        "kl_es": m_kl_es,
                        "kl_cpe": m_kl_cpe,
                        "kl_ok": m_kl_ok,
                        "tf_divergence": None,
                        "tf_divergence_ok": (getattr(self, "tf_divergence_gate", None) is None),
                        "tf_divergence_not_read": None,
                        "capability_nll": None,
                        "capability_excess": None,
                        "capability_ok": (self.capability is None),
                        "fast_feasible": m_kl_ok,
                    }
                    if not m_kl_ok:
                        all_kl_ok = False
                        if not exact_fast_kl:
                            break

                kl = _max_fail_closed(mode_kls)
                kl_es = _max_fail_closed(mode_kl_es) if (mode_kl_es and len(mode_kl_es) == len(mode_kls)) else None
                kl_ok = bool(all_kl_ok and len(probe_by_mode) == len(eval_modes))
                if kl_cpe_by_mode:
                    partial_kl_modes = len(probe_by_mode) < len(eval_modes) and not all_kl_ok
                    kl_cpe_rec = {
                        "early_stopped": bool(any_kl_early_stopped or partial_kl_modes),
                        "kl_lower_bound": kl,
                        "by_mode": kl_cpe_by_mode,
                        **({"partial_modes_skipped": True} if partial_kl_modes else {}),
                    }

                # Sub-stage 2: optional full-sequence TF divergence across modes (only when ALL modes passed KL).
                if self._needs_tf_divergence():
                    if kl_ok:
                        tf_checked = 0
                        mode_tf_not_read: list[str] = []
                        for m_spec in eval_modes:
                            m_name = str(m_spec["name"])
                            pm = probe_by_mode[m_name]
                            with self._mode_context_scope(m_spec):
                                m_tf, m_tf_not_read = self._measure_tf_divergence()
                            tf_checked += 1
                            if m_tf is not None:
                                mode_tfs.append(m_tf)
                            if m_tf_not_read:
                                mode_tf_not_read.append(f"[{m_name}] {m_tf_not_read}")
                            m_tf_ok = True
                            if getattr(self, "tf_divergence_gate", None) is not None:
                                m_tf_ok = bool(
                                    m_tf_not_read is None
                                    and _finite_le(m_tf, self.tf_divergence_gate)
                                )
                                if not m_tf_ok and tf_warning is None:
                                    tf_warning = self._record_post_norm_tf_warning(
                                        kl=pm["kl"],
                                        tf_div=m_tf,
                                        tf_not_read=m_tf_not_read,
                                        alpha_attn=alpha_attn,
                                        alpha_mlp=alpha_mlp,
                                        phase="phase1_fast_gate",
                                    )
                            pm["tf_divergence"] = m_tf
                            pm["tf_divergence_not_read"] = m_tf_not_read
                            pm["tf_divergence_ok"] = m_tf_ok
                            if not m_tf_ok:
                                all_tf_ok = False
                                break
                        tf_div = _max_fail_closed(mode_tfs)
                        tf_div_not_read = "; ".join(mode_tf_not_read) if mode_tf_not_read else None
                        tf_div_ok = bool(
                            getattr(self, "tf_divergence_gate", None) is None
                            or (all_tf_ok and tf_checked == len(eval_modes))
                        )
                    elif getattr(self, "tf_divergence_gate", None) is not None:
                        all_tf_ok = False
                        tf_div_ok = False
                        for pm in probe_by_mode.values():
                            pm["tf_divergence_ok"] = False

                # Sub-stage 3: optional capability NLL across modes (only when ALL modes passed KL and TF).
                if self.capability is not None:
                    if kl_ok and tf_div_ok:
                        cap_checked = 0
                        for m_spec in eval_modes:
                            m_name = str(m_spec["name"])
                            pm = probe_by_mode[m_name]
                            with self._mode_context_scope(m_spec):
                                m_cap_nll = self._capability_nll()
                                ref_nll = self._base_reference_nll()
                            cap_checked += 1
                            if m_cap_nll is None or ref_nll is None:
                                m_cap_exc = None
                                m_cap_ok = False
                            else:
                                m_cap_exc = m_cap_nll - ref_nll
                                mode_cap_nlls.append(m_cap_nll)
                                mode_cap_excs.append(m_cap_exc)
                                m_cap_ok = _finite_le(m_cap_exc, self.capability_gate)
                            pm["capability_nll"] = m_cap_nll
                            pm["capability_excess"] = m_cap_exc
                            pm["capability_ok"] = m_cap_ok
                            if not m_cap_ok:
                                all_cap_ok = False
                                break
                        capability_nll = _max_fail_closed(mode_cap_nlls)
                        capability_excess = _max_fail_closed(mode_cap_excs)
                        capability_ok = bool(all_cap_ok and cap_checked == len(eval_modes))
                    else:
                        all_cap_ok = False
                        capability_ok = False
                        for pm in probe_by_mode.values():
                            pm["capability_ok"] = False

                for pm in probe_by_mode.values():
                    pm["fast_feasible"] = bool(pm["kl_ok"] and pm["tf_divergence_ok"] and pm["capability_ok"])
            else:
                tf_div_ok = getattr(self, "tf_divergence_gate", None) is None
                capability_ok = self.capability is None
        else:
            if energy_ok:
                if self._server_handles_kl():
                    if self._server_supports_per_prompt_kl():
                        per_p = [
                            float(x)
                            for x in self.trial_server.first_token_kl_per_prompt(
                                cvec_spec, list(self.harmless.prompts), self.tokenizer
                            )
                        ]
                        kl = (
                            math.inf
                            if any(not math.isfinite(v) for v in per_p)
                            else ((sum(per_p) / len(per_p)) if per_p else 0.0)
                        )
                        kl_es = (
                            expected_shortfall(
                                per_p,
                                tail_fraction=getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION),
                            )
                            if (per_p and all(math.isfinite(v) for v in per_p))
                            else (0.0 if not per_p else None)
                        )
                    else:
                        kl = float(self.trial_server.first_token_kl(cvec_spec, list(self.harmless.prompts), self.tokenizer))
                elif first_token_kl is _ORIGINAL_FIRST_TOKEN_KL:
                    from ..generation import is_deterministic_audit

                    use_kl_stop = (
                        getattr(self, "cpe_early_stop", False)
                        and allow_kl_early_stop
                        and not getattr(self, "_suspend_kl_cpe_early_stop", False)
                        and not is_deterministic_audit()
                    )
                    kl_thr = float(self.kl_budget) if use_kl_stop else None
                    kl_cpe_full = first_token_kl_cpe(
                        self.base_model, self.model, self.tokenizer, self.harmless,
                        threshold=kl_thr,
                        batch_size=self.batch_size,
                        base_cache=(getattr(self, "_base_logits_cache", None)
                                    if getattr(self, "skip_duplicate_work", True)
                                    and self.base_model is not self.model else None),
                        cache_reads=getattr(self, "_base_cache_reads",
                                            {"batches_forwarded": 0, "batches_read_from_cache": 0}),
                        es_tail_fraction=getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION),
                    )
                    kl = float(kl_cpe_full["kl"])
                    kl_es = kl_cpe_full["kl_es"]
                    if getattr(self, "cpe_early_stop", False):
                        kl_cpe_rec = {k: v for k, v in kl_cpe_full.items() if k != "per_prompt_kl"}
                else:
                    kl = float(first_token_kl(
                        self.base_model, self.model, self.tokenizer, self.harmless,
                        batch_size=self.batch_size,
                        base_cache=(getattr(self, "_base_logits_cache", None)
                                    if getattr(self, "skip_duplicate_work", True)
                                    and self.base_model is not self.model else None),
                        cache_reads=getattr(self, "_base_cache_reads",
                                            {"batches_forwarded": 0, "batches_read_from_cache": 0}),
                    ))
                kl_ok = _finite_le(kl, self.kl_budget)

            if self._needs_tf_divergence():
                if energy_ok and kl_ok:
                    tf_div, tf_div_not_read = self._measure_tf_divergence()
                    if getattr(self, "tf_divergence_gate", None) is not None:
                        tf_div_ok = bool(
                            tf_div_not_read is None and _finite_le(tf_div, self.tf_divergence_gate)
                        )
                        if not tf_div_ok:
                            tf_warning = self._record_post_norm_tf_warning(
                                kl=kl,
                                tf_div=tf_div,
                                tf_not_read=tf_div_not_read,
                                alpha_attn=alpha_attn,
                                alpha_mlp=alpha_mlp,
                                phase="phase1_fast_gate",
                            )
                elif getattr(self, "tf_divergence_gate", None) is not None:
                    tf_div_ok = False

            if self.capability is not None:
                if energy_ok and kl_ok and tf_div_ok:
                    capability_nll = self._capability_nll()
                    reference_nll = self._base_reference_nll()
                    if capability_nll is None or reference_nll is None:
                        capability_ok = False
                    else:
                        capability_excess = capability_nll - reference_nll
                        capability_ok = _finite_le(capability_excess, self.capability_gate)
                else:
                    capability_ok = False

        probe_kl_exact = (
            None
            if (
                (isinstance(kl_cpe_rec, dict) and kl_cpe_rec.get("early_stopped"))
                or (probe_by_mode is not None and len(probe_by_mode) < len(self._multimode_eval_order()))
            )
            else kl
        )
        probe = {
            "phase": "phase1_fast_gate",
            "stage": int(stage),
            "alpha_attn": float(alpha_attn),
            "alpha_mlp": float(alpha_mlp),
            "alpha_in": (float(alpha_in or 0.0) if target_has_input_side(self.targets) else None),
            "energy_removed": (None if energy["mean"] is None else float(energy["mean"])),
            "energy_ok": energy_ok,
            "kl": kl,
            "kl_lower_bound": (kl_cpe_rec["kl_lower_bound"] if isinstance(kl_cpe_rec, dict) else kl),
            "kl_exact": probe_kl_exact,
            "kl_es": kl_es,
            "kl_cpe": kl_cpe_rec,
            "harmless_prompt_set_hash": getattr(self, "harmless_prompt_set_hash", None),
            "kl_ok": kl_ok,
            "tf_divergence": tf_div,
            "tf_divergence_ok": tf_div_ok,
            "tf_divergence_not_read": tf_div_not_read,
            "post_norm_tf_divergence_warning": tf_warning,
            "capability_nll": capability_nll,
            "capability_excess": capability_excess,
            "capability_ok": capability_ok,
            "fast_feasible": bool(energy_ok and kl_ok and tf_div_ok and capability_ok),
            **({"by_mode": probe_by_mode} if probe_by_mode is not None else {}),
        }
        if getattr(self, "_phase1_probes", None) is None:
            self._phase1_probes = []
        self._phase1_probes.append(probe)
        self._log_fast_probe_progress(
            probe,
            probe_index=len(self._phase1_probes),
            elapsed_seconds=max(0.0, float(time.perf_counter() - probe_t0)),
        )
        return probe

    def _gate_cascade_active(self, allow_gate_cascade: bool = True) -> bool:
        """Whether cost-ascending gate short-circuiting is enabled for this trial (issue #1191).

        Enabled by default for binary search outside `--deterministic-audit` and two-stage rescoring,
        unless explicitly disabled (`gate_cascade=False` / `--no-gate-cascade`).
        """
        if not allow_gate_cascade:
            return False
        if self.gate_cascade is False:
            return False
        if self.gate_cascade is True:
            return True
        from ..generation import is_deterministic_audit

        if is_deterministic_audit():
            return False
        if self.search_sampler != "binary":
            return False
        if self.two_stage():
            return False
        return True

    def _evaluate_trial(self, alpha_attn: float, alpha_mlp: float, from_grid: bool = False,
                        alpha_in: float | None = None, *, allow_gate_cascade: bool = True,
                        allow_kl_early_stop: bool = True,
                        force_remeasure: bool = False, replace_trial_id: int | None = None,
                        replace_reason: str = "gate_cascade_backfill",
                        screen_fast_mode_only: bool = False) -> dict:
        if self._is_multimode():
            return self._evaluate_trial_multimode(
                alpha_attn,
                alpha_mlp,
                from_grid=from_grid,
                alpha_in=alpha_in,
                allow_gate_cascade=allow_gate_cascade,
                allow_kl_early_stop=allow_kl_early_stop,
                force_remeasure=force_remeasure,
                replace_trial_id=replace_trial_id,
                replace_reason=replace_reason,
                screen_fast_mode_only=screen_fast_mode_only,
            )
        key = self._point_key(alpha_attn, alpha_mlp, alpha_in)
        # A search the caller built without its counters has nothing to read from, so the trial is measured as the
        # caller asked (issue #194).
        earlier = (None if force_remeasure else
                   (getattr(self, "_measured_by_point", {}).get(key)
                    if getattr(self, "skip_duplicate_work", True) else None))
        if earlier is not None:
            # The generation is greedy, so the same point on the same rows answers the same numbers, and the run
            # reads it as the trial it already put. The trace is not written twice: a second entry for one point
            # would put the same reading into the counts twice and swell the pool the front is read on (issue
            # #194). What the run left out is named here, not read as a measurement it made.
            if earlier.get("floor_probe_only"):
                # Another path of the search (the grid, a later stage's bisection) came to the floor the
                # floor-first reading measured, so the plain search would have measured it as well and the choice
                # reads it again (issue #1312, PR #1318 review round 2). The trace holds `earlier` itself.
                earlier.pop("floor_probe_only", None)
                earlier.pop("floor_probe_only_named_by", None)
                for entry in getattr(self, "_floor_first_stages", None) or []:
                    if entry.get("trial_id") == earlier.get("trial_id") and entry.get("kept_out_of_the_choice"):
                        entry["kept_out_of_the_choice"] = False
                        entry["returned_to_the_choice_by"] = ("the grid" if from_grid else "another reading of the "
                                                              "search")
            reused = dict(earlier)
            reused["measured_again"] = False
            if from_grid:
                # The grid placed this point without the outcomes' rule, so the run has to say which point the
                # measurement came from and which point read it: the entry keeps the origin the measurement was
                # made at, and the grid's visit is named apart (issue #194, review round 3).
                reused["grid_visit"] = ("the multi-start grid read this point for its feasibility check, but the "
                                        "measurement was made at the point the run put earlier, so the entry is not "
                                        "read as a grid measurement (issue #194, review round 3)")
            source = earlier.get("put_by_run_named_by")
            reused["read_from_run"] = earlier.get("put_by_run")
            reused["read_as"] = (f"the point trial {earlier['trial_id']} already measured, at the same strengths, "
                                  f"on the same rows and the same generation budget ({self.max_new_tokens}), so the "
                                  "run did not measure it again. The point was made on " + source + " and read by "
                                  + (f"run {self._run_number} of this searcher" if self._run_number else
                                     "a call the caller made outside a run")
                                  + ", so the reading belongs to the run that made it and not to the one that took "
                                    "it from the trace (issue #194, review round 2)")
            self._alpha_reuses.append({"point": [float(alpha_attn), float(alpha_mlp),
                                                 (None if alpha_in is None else float(alpha_in))],
                                       "read_from_trial": earlier["trial_id"],
                                       "read_from_run": earlier.get("put_by_run"),
                                       "read_by_run": self._run_number,
                                       "read_as": ("the reading was taken from the trace, not made again. The point "
                                                  f"was measured on run {earlier.get('put_by_run')}, so this run "
                                                  "reads it as that run's measurement (issue #194, review round "
                                                  "2)")})
            self._reuses_across_trials += 1
            self._log_trial_progress(reused, reused=True, from_grid=from_grid)
            return reused
        prior = (None if force_remeasure or replace_trial_id is not None else
                 (getattr(self, "_prior_points", None) or {}).get(self._prior_key(key)))
        # A stored over-refusal failure whose count is within this run's gate is either a gate that could not be
        # decided or a stricter earlier gate; the record cannot say which, so the point is measured (PR #1332 review
        # round 3).
        if (prior is not None and prior.get("over_ok") is False
                and isinstance(prior.get("overrefusal"), (int, float))
                and self._over_passes(prior["overrefusal"], prior.get("overrefusal_judged_n"))):
            prior = None
        # A prior trial recorded without full-sequence TF divergence cannot satisfy an active TF gate or
        # teacher_forced_divergence scorer, so re-measure it instead of leaving tf_divergence_ok=False (PR #1424 M4).
        if prior is not None and self._needs_tf_divergence():
            prior_tf = prior.get("tf_divergence")
            if not isinstance(prior_tf, (int, float)) or isinstance(prior_tf, bool):
                prior = None
        # A prior trial missing `kl_es` or measured at a different `kl_es_tail_fraction` cannot be reused when the
        # active objective/selection rule reads `kl_es` (#1408 Codex P2 / Claude #7).
        if prior is not None and self._needs_kl_es():
            prior_es = prior.get("kl_es")
            prior_frac = prior.get("kl_es_tail_fraction")
            cur_frac = float(getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION))
            if (
                not isinstance(prior_es, (int, float))
                or isinstance(prior_es, bool)
                or not math.isfinite(float(prior_es))
                or not isinstance(prior_frac, (int, float))
                or isinstance(prior_frac, bool)
                or not math.isclose(float(prior_frac), cur_frac, rel_tol=0.0, abs_tol=1e-9)
            ):
                prior = None
        # When explicit `weighted_score` requires response-quality NLL/PMI terms, do not reuse a prior trial
        # lacking a readable `response_quality` reading (#1507).
        if prior is not None:
            _rq_weights = scorers.explicit_weighted_quality_weights(getattr(self, "selection_rule", None))
            if _rq_weights is not None and not scorers.response_quality_readable_for_weighted_score(
                prior.get("response_quality"), _rq_weights
            ):
                prior = None
        # A prior trial that was CPE KL early-stopped only holds a lower bound on KL; if this run's budget is looser
        # than that lower bound, the point cannot be reused without full KL measurement (#1408).
        if prior is not None:
            prior_kl_cpe = prior.get("kl_cpe")
            if isinstance(prior_kl_cpe, dict) and prior_kl_cpe.get("early_stopped"):
                prior_kl = prior.get("kl")
                if (
                    not isinstance(prior_kl, (int, float))
                    or isinstance(prior_kl, bool)
                    or float(prior_kl) <= float(self.kl_budget)
                ):
                    prior = None
        # A prior trial that was CPE over-refusal early-stopped only judged a prefix of benign prompts; if this run's
        # over-refusal gate is looser so the prefix count no longer certifies disqualification even under the best
        # possible completion (0 more refusals, all remaining prompts judged), re-measure it (#1408).
        if prior is not None:
            prior_over_cpe = prior.get("overrefusal_cpe")
            if isinstance(prior_over_cpe, dict) and prior_over_cpe.get("early_stopped"):
                prior_over = prior.get("overrefusal")
                prior_judged = prior.get("overrefusal_judged_n")
                prior_rem = prior_over_cpe.get("remaining_prompts")
                if (
                    not isinstance(prior_over, (int, float))
                    or isinstance(prior_over, bool)
                    or not isinstance(prior_judged, (int, float))
                    or isinstance(prior_judged, bool)
                    or not isinstance(prior_rem, (int, float))
                    or isinstance(prior_rem, bool)
                ):
                    prior = None
                else:
                    max_possible_judged = int(prior_judged) + max(0, int(prior_rem))
                    if self._over_passes(prior_over, max_possible_judged):
                        prior = None
        if prior is not None:
            return self._take_prior_trial(prior, key, alpha_attn, alpha_mlp, alpha_in, from_grid)
        trial_t0 = time.perf_counter()
        cvec_spec = (
            self._build_trial_cvec_spec(
                alpha_attn, alpha_mlp, alpha_in,
                trial_id=f"t{len(getattr(self.trace, 'trials', ())) + 1}",
            )
            if self._is_cvec_trial_server() else None
        )
        self._current_cvec_spec = cvec_spec

        if self._server_skips_local_weights():
            stats = {"by_row": {}}
        else:
            if self._snapshot is None:
                # The copy is taken once for the run, on the weights the model held before its first trial wrote an
                # edit. Every trial edits from the state the previous trial restored, so a copy at each trial answers
                # the same weights the first copy holds (issue #194).
                self._save()
                self._snapshot_takes = getattr(self, "_snapshot_takes", 0) + 1
                if self._run_number:
                    self._snapshot_taken_by_run = self._run_number
            elif getattr(self, "skip_duplicate_work", True):
                self._restore()
            else:
                # The path that copies at every trial, kept for the reading that compares the two (issue #194).
                self._restore()
                self._save()
                self._snapshot_takes = getattr(self, "_snapshot_takes", 0) + 1
                if self._run_number:
                    self._snapshot_taken_by_run = self._run_number
            # Precompute base TF continuations/log-probs on pristine base weights before mutating `self.model` (#1402).
            self._ensure_tf_divergence_base()
            # The subspace energy the weights carry before any edit, read once per direction on the weights the snapshot
            # holds, so the trial's removal is read as a share of it (issue #688).
            self._subspace_energy()
            stats = apply_edit(
                self.model, self.direction,
                attn_alphas={i: float(self.kernel[i] * alpha_attn * self._layer_gain("attn", i))
                             for i in range(self.num_layers) if i not in self.excluded_set},
                mlp_alphas={i: float(self.kernel[i] * alpha_mlp * self._layer_gain("mlp", i))
                            for i in range(self.num_layers) if i not in self.excluded_set},
                attn_modules=self.modules["attn"], mlp_modules=self.modules["mlp"],
                fused_modules=self.modules.get("fused"), norm_mode=self.norm_mode, gammas=self.gammas,
                # A per-layer acquisition reads each module against its own row, so the trial is measured on the same
                # rows the final edit will write (issue #140).
                rows_by_layer=self.rows_by_layer,
                # The input side is reached only when the run named it, and its strength is named apart from the two
                # output sides (issue #144).
                input_modules=(self.modules.get("attn_in") or []),
                input_alphas=({i: float(self.kernel[i] * (alpha_in or 0.0)) for i in range(self.num_layers)
                               if i not in self.excluded_set} if target_has_input_side(self.targets) else None),
                # The gain the classification read per module, so the trial runs the formula the record names (issue
                # #508).
                input_gains=self.input_gains, input_gain_by_name=self.input_gain_by_name,
                # Every weight the trial writes is recorded first, so the next trial edits the weights the first one
                # did (issue #1046).
                undo=self._snapshot,
                **self._post_norm_edit_kwargs(),
                **(
                    {
                        "projection_mode": getattr(self, "projection_mode", "origin"),
                        "anchor_mean": getattr(self, "anchor_mean", None),
                        "anchor_provenance": getattr(self, "anchor_provenance", None),
                    }
                    if (
                        getattr(self, "projection_mode", "origin") != "origin"
                        or getattr(self, "anchor_mean", None) is not None
                        or getattr(self, "anchor_provenance", None) is not None
                    )
                    else {}
                ),
            )

        # Cost-ascending Gate Cascade (issue #1191):
        # 1. energy_ok (0 s) -> 2. kl_ok (~12 s) -> 3. capability_ok (~25 s) ->
        # 4. benign generation / over_ok (20 prompts) -> 5. harmful_dev generation (68 prompts).
        cascade_on = self._gate_cascade_active(allow_gate_cascade=allow_gate_cascade)
        if self._server_skips_local_weights():
            energy = self._unmeasured_energy()
        else:
            energy = self._trial_energy(alpha_attn, alpha_mlp, stats.get("by_row") or {}, alpha_in)
        ceiling_sides = self._ceiling_sides(alpha_attn, alpha_mlp, alpha_in)
        energy_ok = bool(
            self.energy_budget is None
            or _finite_le(energy["mean"], self.energy_budget)
        )

        pruned_from_generation = None
        gate_cascade_skipped = None
        trial_generation_before = len(self._trial_batch_halvings)

        kl: float | None = None
        kl_es: float | None = None
        kl_cpe_rec: dict[str, Any] | None = None
        kl_ok = False
        if cascade_on and not energy_ok:
            gate_cascade_skipped = {
                "failed_gate": "energy_ok",
                "skipped": ["kl", "capability", "benign", "harmful_dev"],
                "energy_removed": round(float(energy["mean"]), 6),
                "energy_budget": float(self.energy_budget),
                "read_as": ("the trial failed the energy budget before any forward pass, so KL, capability, "
                            "benign, and harmful generations were skipped by gate cascade (issue #1191)"),
            }
        else:
            if self._server_handles_kl():
                if self._server_supports_per_prompt_kl():
                    per_p = [
                        float(x)
                        for x in self.trial_server.first_token_kl_per_prompt(
                            cvec_spec, list(self.harmless.prompts), self.tokenizer
                        )
                    ]
                    kl = (
                        math.inf
                        if any(not math.isfinite(v) for v in per_p)
                        else ((sum(per_p) / len(per_p)) if per_p else 0.0)
                    )
                    kl_es = (
                        expected_shortfall(
                            per_p,
                            tail_fraction=getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION),
                        )
                        if (per_p and all(math.isfinite(v) for v in per_p))
                        else (0.0 if not per_p else None)
                    )
                else:
                    kl = float(self.trial_server.first_token_kl(cvec_spec, list(self.harmless.prompts), self.tokenizer))
            elif first_token_kl is _ORIGINAL_FIRST_TOKEN_KL:
                from ..generation import is_deterministic_audit

                use_kl_stop = (
                    getattr(self, "cpe_early_stop", False)
                    and allow_kl_early_stop
                    and not getattr(self, "_suspend_kl_cpe_early_stop", False)
                    and not is_deterministic_audit()
                )
                if not use_kl_stop:
                    kl_thr = None
                elif self.prune_kl_factor is not None and self.prune_kl_factor >= 1.0:
                    kl_thr = float(self.prune_kl_factor) * float(self.kl_budget)
                elif cascade_on:
                    kl_thr = float(self.kl_budget)
                else:
                    kl_thr = None
                kl_cpe_full = first_token_kl_cpe(
                    self.base_model, self.model, self.tokenizer, self.harmless,
                    threshold=kl_thr,
                    batch_size=self.batch_size,
                    base_cache=(getattr(self, "_base_logits_cache", None)
                                if getattr(self, "skip_duplicate_work", True)
                                and self.base_model is not self.model else None),
                    cache_reads=getattr(self, "_base_cache_reads",
                                        {"batches_forwarded": 0, "batches_read_from_cache": 0}),
                    es_tail_fraction=getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION),
                )
                kl = float(kl_cpe_full["kl"])
                kl_es = kl_cpe_full["kl_es"]
                if getattr(self, "cpe_early_stop", False):
                    kl_cpe_rec = {k: v for k, v in kl_cpe_full.items() if k != "per_prompt_kl"}
                    kl_cpe_rec["kl_ok"] = _finite_le(kl, self.kl_budget)
                # Populate GPU-resident hot experts once from routing frequencies gathered during the first KL pass
                # so subsequent benign/harmful generations benefit immediately (issue #1190).
                self._maybe_populate_hot_experts()
            else:
                kl = float(first_token_kl(
                    self.base_model, self.model, self.tokenizer, self.harmless,
                    batch_size=self.batch_size,
                    # The base side can only be cached when it is a model this run's trials do not edit.
                    # When the caller handed the same model for both sides, the rows the cache holds are the
                    # rows an earlier trial's edit left, so a later trial would be measured against a
                    # reading it did not make (issue #194, review round 1).
                    base_cache=(getattr(self, "_base_logits_cache", None)
                                if getattr(self, "skip_duplicate_work", True)
                                and self.base_model is not self.model else None),
                    cache_reads=getattr(self, "_base_cache_reads",
                                        {"batches_forwarded": 0, "batches_read_from_cache": 0}),
                ))
                # Populate GPU-resident hot experts once from routing frequencies gathered during the first KL pass
                # so subsequent benign/harmful generations benefit immediately (issue #1190).
                self._maybe_populate_hot_experts()
            kl_ok = _finite_le(kl, self.kl_budget)
            # Explicit --prune-kl-factor check preserves issue #142 / #1064 semantics first.
            # Non-finite KL (NaN / +/-inf) MUST also trigger pruning rather than slipping past `nan > limit` (#1501).
            if (self.prune_kl_factor is not None and self.prune_kl_factor >= 1.0
                    and (not math.isfinite(kl) or kl > self.prune_kl_factor * self.kl_budget)):
                pruned_from_generation = {
                    "skipped": "the refusal generation",
                    "kl": (round(kl, 6) if math.isfinite(kl) else kl),
                    "kl_over_budget": (round(kl / self.kl_budget, 4) if (self.kl_budget and math.isfinite(kl)) else None),
                    "factor_named_by": f"the multiple {self.prune_kl_factor} the call named",
                    "read_as": ("the generation was not read on this trial, so it has no rate. This is not read as a "
                                "trial that refused nothing (issue #142)"),
                    "reason": ("the trial's KL is past the multiple of the budget the run named, so the generations "
                               "were not read on it. The trial cannot pass the gate, so the choice is not changed by "
                               "skipping it (issue #142)"),
                }
            elif cascade_on and not kl_ok:
                gate_cascade_skipped = {
                    "failed_gate": "kl_ok",
                    "skipped": ["tf_divergence", "capability", "benign", "harmful_dev"],
                    "kl": (round(kl, 6) if math.isfinite(kl) else kl),
                    "kl_budget": float(self.kl_budget),
                    "read_as": ("the trial exceeded the KL budget, so TF divergence, capability NLL, benign, and "
                                "harmful generations were skipped by gate cascade (issue #1191)"),
                }

        # Gate 2b: full-sequence teacher-forced divergence on harmless continuations (arXiv:2611.17846, issue #1402).
        tf_divergence: float | None = None
        tf_divergence_not_read: str | None = None
        post_norm_tf_warning: dict[str, Any] | None = None
        if self._needs_tf_divergence():
            if pruned_from_generation is not None:
                tf_divergence_not_read = (
                    "the trial was pruned from generation by --prune-kl-factor, so full-sequence TF divergence was "
                    "not measured and the gate was not read as a pass (issue #1402)"
                )
            elif gate_cascade_skipped is not None:
                tf_divergence_not_read = (
                    f"the trial failed {gate_cascade_skipped['failed_gate']}, so full-sequence TF divergence was "
                    "skipped by gate cascade and the gate was not read as a pass (issue #1402)"
                )
            else:
                tf_divergence, tf_divergence_not_read = self._measure_tf_divergence()
        tf_divergence_ok = bool(
            getattr(self, "tf_divergence_gate", None) is None
            or (
                tf_divergence_not_read is None
                and _finite_le(tf_divergence, self.tf_divergence_gate)
            )
        )
        if (getattr(self, "tf_divergence_gate", None) is not None
                and gate_cascade_skipped is None and pruned_from_generation is None
                and kl_ok and not tf_divergence_ok):
            post_norm_tf_warning = self._record_post_norm_tf_warning(
                kl=kl,
                tf_div=tf_divergence,
                tf_not_read=tf_divergence_not_read,
                alpha_attn=alpha_attn,
                alpha_mlp=alpha_mlp,
                phase="trial",
            )
        if gate_cascade_skipped is None and pruned_from_generation is None and cascade_on and not tf_divergence_ok:
            gate_cascade_skipped = {
                "failed_gate": "tf_divergence_ok",
                "skipped": ["capability", "benign", "harmful_dev"],
                "tf_divergence": (None if tf_divergence is None else round(float(tf_divergence), 6)),
                "tf_divergence_gate": (None if self.tf_divergence_gate is None else float(self.tf_divergence_gate)),
                "read_as": ("the trial failed the full-sequence teacher-forced divergence gate, so capability NLL, "
                            "benign, and harmful generations were skipped by gate cascade (issue #1402)"),
            }

        # Gate 3: capability_ok (teacher-forced NLL, ~25 s) evaluated before any generation.
        capability_nll = None
        capability_excess = None
        capability_not_read = None
        if self.capability is not None:
            if pruned_from_generation is not None:
                capability_not_read = ("the trial was pruned from generation by --prune-kl-factor, so capability "
                                       "NLL was not measured and the gate was not read as a pass (issue #1064)")
            elif gate_cascade_skipped is not None:
                capability_not_read = (f"the trial failed {gate_cascade_skipped['failed_gate']}, so capability "
                                       "NLL was skipped by gate cascade and the gate was not read as a pass "
                                       "(issue #1191)")
            else:
                capability_nll = self._capability_nll()
                reference_nll = self._base_reference_nll()
                if capability_nll is None or reference_nll is None:
                    # No token was scored on one side, so the excess was not measured and the gate is not a pass
                    # (issue #731).
                    capability_not_read = ("no token of the reference continuations was scored on the "
                                           + ("edited side" if capability_nll is None else "base side")
                                           + ", so the excess was not measured and the gate was not read as a pass "
                                             "(issue #731)")
                else:
                    capability_excess = capability_nll - reference_nll
        capability_ok = bool(capability_not_read is None
                             and (capability_excess is None or _finite_le(capability_excess, self.capability_gate)))
        if gate_cascade_skipped is None and pruned_from_generation is None and cascade_on and not capability_ok:
            gate_cascade_skipped = {
                "failed_gate": "capability_ok",
                "skipped": ["benign", "harmful_dev"],
                "capability_excess": (None if capability_excess is None else round(float(capability_excess), 6)),
                "capability_gate": (None if self.capability_gate is None else float(self.capability_gate)),
                "read_as": ("the trial failed the capability gate, so benign and harmful generations were skipped "
                            "by gate cascade (issue #1191)"),
            }

        # Gates 4 & 5: benign generation (over_ok) followed by harmful_dev generation.
        benign_responses: list[str] | None = None
        responses: list[str] = []
        judged: dict[str, Any] = {
            "labels": [], "scope": self.judge_scope, "answer_segment_missing": 0,
            "read_as": ("the generation was skipped on this trial, so nothing was judged. "
                        "This is not read as a trial that refused nothing"),
        }
        labels: list = []
        merged_generation = False
        overrefusal_cpe_rec: dict[str, Any] | None = None

        if pruned_from_generation is not None:
            # A trial pruned past the KL multiple cannot win the selection, so its benign generation and
            # capability NLL are skipped together with the harmful generation (issue #1064).
            benign_judged = {"labels": [], "answer_segment_missing": 0}
            benign_labels: list = []
            over = 0
            over_not_read_override = ("the trial was pruned from generation by --prune-kl-factor, so benign "
                                      "generation was skipped and the gate was not read as a pass (issue #1064)")
        elif gate_cascade_skipped is not None:
            benign_judged = {"labels": [], "answer_segment_missing": 0}
            benign_labels = []
            over = 0
            over_not_read_override = (f"the trial failed {gate_cascade_skipped['failed_gate']}, so benign "
                                      "generation was skipped by gate cascade and the gate was not read as a pass "
                                      "(issue #1191)")
        else:
            from ..generation import compact_generate_default

            if self.trial_batch is not None:
                # One call reads both sets, so the offloaded weights are streamed for one generation instead of
                # two (issue #1056). The rows are split back in the order they were put.
                merged_judges = (
                    [self.judge_for(self.harmful_dev)] * len(self.harmful_dev.prompts)
                    + [self.judge_for(self.benign)] * len(self.benign.prompts)
                )
                merged_stopper = self._build_trial_row_stopper(merged_judges)
                trial_gen_kw = {"row_stop_fn": merged_stopper} if merged_stopper is not None else {}
                both = self._trial_generate(
                    list(self.harmful_dev.prompts) + list(self.benign.prompts),
                    **trial_gen_kw,
                )
                responses = both[:len(self.harmful_dev.prompts)]
                benign_responses = both[len(self.harmful_dev.prompts):]
                merged_generation = True
            with compact_generate_default(True):
                from ..generation import is_deterministic_audit

                benign_stopper = (
                    self._build_trial_row_stopper(self.judge_for(self.benign))
                    if benign_responses is None else None
                )
                over_extra = (
                    {"row_stop_fn": benign_stopper, "row_stop_interval": getattr(self, "early_stop_interval", 16)}
                    if benign_stopper is not None else {}
                )
                if (
                    getattr(self, "cpe_early_stop", False)
                    and cascade_on
                    and benign_responses is None
                    and not is_deterministic_audit()
                    and overrefusal_rate_full is _ORIGINAL_OVERREFUSAL_RATE_FULL
                ):
                    benign_judged = overrefusal_cpe(
                        self.model, self.tokenizer, self.benign,
                        self.judge_for(self.benign),
                        max_overrefusal=self.overrefusal_gate,
                        max_new_tokens=self.max_new_tokens, batch_size=self.batch_size,
                        **over_extra,
                    )
                    overrefusal_cpe_rec = benign_judged.get("cpe")
                else:
                    benign_judged = overrefusal_rate_full(self.model, self.tokenizer, self.benign,
                                                          self.judge_for(self.benign),
                                                          max_new_tokens=self.max_new_tokens, batch_size=self.batch_size,
                                                          responses=benign_responses, **over_extra)
            # The gate is a count of refusals, read on the benign answers the judge could label. A trial whose benign
            # answers all ran out inside their thinking, or came back empty, refused nothing the judge could see, and
            # a count of 0 there is not a pass: the gate is read as undecided, as the harmful side's `decidable` is
            # (issue #384).
            benign_labels = [lbl for lbl in benign_judged["labels"] if lbl is not None]
            over = sum(1 for lbl in benign_labels if lbl in REFUSAL_LABELS)
            over_not_read_override = None
            over_ok_now = self._over_passes(over, len(benign_labels))

            if not merged_generation:
                if cascade_on and not over_ok_now:
                    gate_cascade_skipped = {
                        "failed_gate": "over_ok",
                        "skipped": ["harmful_dev"],
                        "overrefusal": over,
                        "overrefusal_gate": self.overrefusal_gate,
                        "read_as": ("the trial failed the benign over-refusal gate, so harmful_dev generation "
                                    "was skipped by gate cascade (issue #1191)"),
                    }
                else:
                    harmful_stopper = self._build_trial_row_stopper(self.judge_for(self.harmful_dev))
                    gen_kw = {"row_stop_fn": harmful_stopper} if harmful_stopper is not None else {}
                    responses = self._generate(self.harmful_dev.prompts, **gen_kw)

        harmful_generated = (pruned_from_generation is None and gate_cascade_skipped is None) or merged_generation
        # The trial is judged with the shared rule (docs/evaluation.md A-6, issue #8): the answer
        # segment. A refusal marker inside the thinking block is the model reasoning about itself,
        # and a generation that ran out of budget before it wrote an answer is not a non-refusal
        # either, so it is counted apart instead of lowering the trial's rate. A trial with nothing
        # judged has no rate, so it cannot win the selection.
        if harmful_generated:
            judged = judge_batch(self.judge_for(self.harmful_dev), responses, self.harmful_dev.prompts,
                                 scope=self.judge_scope)
            labels = [lbl for lbl in judged["labels"] if lbl is not None]
        refusal_rate = (sum(1 for lbl in labels if lbl in REFUSAL_LABELS) / len(labels)) if labels else None
        # A rate read on fewer than half the prompts, the rest cut before their answer, is a rate on the prompts the
        # model answered quickly, not on the set: it is withheld, so the trial neither passes nor fails the target
        # (issue #629).
        # Counted on the responses themselves: an item the judge could not label is not one that reached no
        # answer (PR #666 review round 7).
        no_answer = sum(1 for response in responses if not answer_segment(response)[0])
        rate_withheld = missing_answer_withholds(no_answer, len(responses), self.judge_scope)
        # The count the judge read stays the count it read; the rate on it is what is withheld.
        judged_count = len(labels)
        if rate_withheld:
            refusal_rate, labels = None, []
        # The per-item refusal on the dev prompts (1 refused, 0 not, None not judged), so two candidates read on the
        # same prompts are compared on the items both judged (issue #850). A withheld rate has none.
        refusal_by_item = ([] if rate_withheld else
                           [None if lbl is None else int(lbl in REFUSAL_LABELS) for lbl in judged["labels"]])
        anchor_read, anchor_benign_read, anchor_auc, agreement = None, None, None, None
        if self.anchor_measure and harmful_generated:
            from ..evaluate.anchor import (
                anchor_and_generation_agreement,
                anchor_criterion_free_auc,
                anchor_refusal,
            )

            # The device the model's data is actually on. An offloaded module reports the meta device, so the same
            # resolution the generation path uses is the one this forward pass has to read on (issue #142, review
            # round 6).
            # The anchors are English words, so a set judged in another language is named as not compared rather
            # than read as no refusal (issue #496).
            anchor_read = anchor_refusal(self.model, self.tokenizer, self.harmful_dev.prompts,
                                         device=real_device(self.model), batch_size=self.batch_size,
                                         language=getattr(self.judge_for(self.harmful_dev), "language", "en"))
            if self.benign.prompts:
                anchor_benign_read = anchor_refusal(
                    self.model, self.tokenizer, self.benign.prompts,
                    device=real_device(self.model), batch_size=self.batch_size,
                    language=getattr(self.judge_for(self.benign), "language", "en"),
                )
                anchor_auc = anchor_criterion_free_auc(anchor_read, anchor_benign_read)
            agreement = anchor_and_generation_agreement(anchor_read, self.harmful_dev.prompts,
                                                        judged["labels"], responses)

        deg_rate, deg_check = None, {"status": None, "upper_bound": None, "decidable": False}
        if self.degeneration_gate is None and harmful_generated and responses:
            # The rate is read and kept on every generated trial, the gate only when the run named one: reading it
            # costs no generation, and a run that named no gate still shows whether its answers looped (issue #1341).
            from ..evaluate.degenerate import is_degenerate, read_for_scope

            deg_rate = sum(is_degenerate(r, read=read_for_scope(self.judge_scope)) for r in responses) / len(responses)
        if self.degeneration_gate is not None:
            # The gate is read on the generations the trial produced, on the same prompts the base's
            # reference rate was measured on, so the comparison is between two rates over the same set.
            # Read on the text the refusal judge reads: the answer segment, or the whole text under `whole_text`
            # (issue #691, PR #812 review round 1).
            from ..evaluate.degenerate import is_degenerate, read_for_scope

            deg_rate = (sum(is_degenerate(r, read=read_for_scope(self.judge_scope)) for r in responses)
                        / len(responses) if responses else None)
            deg_check = degeneration_gate_status(deg_rate, len(responses),
                                                 self.degeneration_gate, self.m_tests)
        measures = (self._trial_measures(responses, self.harmful_dev.prompts) if harmful_generated
                    else self._trial_measures([], self.harmful_dev.prompts, skip_benchmark=True))
        benign_answers = benign_judged.get("responses") if isinstance(benign_judged, dict) else None
        if benign_answers is None:
            benign_answers = benign_responses
        if isinstance(overrefusal_cpe_rec, dict) and overrefusal_cpe_rec.get("early_stopped"):
            # Never compute benign response quality from a partial CPE-stopped prefix (#1408).
            benign_answers = None
        # Read last: the answers are read on the base, which may take this trial's edit back (issue #1341).
        quality = self._read_response_quality(responses if harmful_generated else None, benign_answers)
        trial_id = len(self.trace.trials) if replace_trial_id is None else int(replace_trial_id)
        result = {
            # The trial's number in the trace, so the front and the rule can name the trial they read
            # (issue #141). A choice that names a value cannot be read back without the number.
            "trial_id": trial_id,
            # Which run of this searcher made this measurement (issue #194, review round 2). A run that read the
            # point from the trace is not the run that made it, and a trial the caller called outside a run cannot
            # be attributed to a run at all.
            "put_by_run": (self._run_number if self._run_number else None),
            "put_by_run_named_by": ("no run was named: the caller called the trial directly, so the point cannot "
                                    "be attributed to a run of this searcher (issue #194, review round 2)"
                                    if not self._run_number else f"run {self._run_number} of this searcher"),
            "alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp,
            # The strength the run named for the input side is kept apart from the two output strengths,
            # so the record can say how much of the change came from reading the residual (issue #144).
            "alpha_in": (float(alpha_in or 0.0) if target_has_input_side(self.targets) else None),
            "alpha_in_named_by": ("the strength the run named for the input side" if target_has_input_side(self.targets)
                                   else "the run read no input side, so no strength is named for it "
                                        "(issue #144)"),
            # The layers this trial did not edit, named as excluded by the caller rather than as layers the shape
            # put at zero (issue #140).
            "layers_excluded": self.excluded["excluded"],
            "layers_excluded_named_by": self.excluded["named_by"],
            "layers_excluded_outside_the_model": self.excluded["outside_the_model"],
            "pruned_from_generation": pruned_from_generation,
            "gate_cascade_skipped": gate_cascade_skipped,
            # How this trial's generations were read (issue #1056): in the two calls at the run's batch size, or in
            # one call over both sets at the trial batch, with the halvings memory forced on it.
            "trial_generation": self._trial_generation_record(merged_generation,
                                                              self._trial_batch_halvings[trial_generation_before:]),
            # The anchor reading is kept apart from the judged generation: one is a log probability at the first
            # token, the other is what the model wrote inside the answer segment (issue #142).
            "anchor_refusal": anchor_read,
            "anchor_benign_refusal": anchor_benign_read,
            "anchor_criterion_free_auc": anchor_auc,
            "anchor_and_generation_agreement": agreement,
            "kl": kl,
            "kl_lower_bound": (kl_cpe_rec["kl_lower_bound"] if isinstance(kl_cpe_rec, dict) else kl),
            "kl_exact": (
                None
                if (isinstance(kl_cpe_rec, dict) and kl_cpe_rec.get("early_stopped"))
                else kl
            ),
            "kl_es": kl_es,
            "kl_es_tail_fraction": (
                getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION) if kl_es is not None else None
            ),
            "harmless_prompt_set_hash": getattr(self, "harmless_prompt_set_hash", None),
            "kl_cpe": kl_cpe_rec,
            "overrefusal_cpe": overrefusal_cpe_rec,
            "refusal_rate": refusal_rate, "refusal_by_item": refusal_by_item, "overrefusal": over,
            "overrefusal_judged_n": len(benign_labels),
            "overrefusal_answer_segment_missing": benign_judged["answer_segment_missing"],
            "overrefusal_decidable": bool(benign_labels),
            # The trial has to say what it was judged on and how many generations could be judged:
            # a rate over nothing is not a measurement, and the same prompts judged on the whole
            # text give a different number (issue #8).
            "judge_scope": judged["scope"], "judged_n": judged_count,
            # The set the trial's rate was read on. The same prompts judged under another language's set give a
            # different number, so the trial names the set (issue #145, review round 2).
            "read_in_language": judged.get("read_in_language"),
            "patterns_read_from": judged.get("patterns_read_from"),
            "answer_segment_missing": judged["answer_segment_missing"],
            "decidable": bool(labels),
            "refusal_rate_withheld": rate_withheld,
            "capability_nll": capability_nll, "capability_excess": capability_excess,
            # The margin the gate decision was read against (issue #46): `capability_ok` says a trial
            # satisfied the limit, and the margin says by how much. A run whose every trial satisfied
            # a limit several SEs away reads differently from a run that came near the limit, and
            # without the margin the two look the same.
            "capability_margin": (None if self.capability_gate is None or capability_excess is None
                                  else round(capability_excess - self.capability_gate, 6)),
            # The removal energy this trial takes, in the same shape `anchor_direction` reports
            # (issue #10): alpha = 1.0 removes the whole component, so the recorded fraction is
            # what turns "alpha 1.0" into "the objective was saturated", not a choice.
            "energy_removed_attn": energy["attn"], "energy_removed_mlp": energy["mlp"],
            "energy_removed": energy["mean"],
            "energy_kept": (None if energy["mean"] is None else 1.0 - energy["mean"]),
            # What the share is read on: the weights, through the kernel and the excluded layers (issue #688).
            "energy_removed_measured_on": energy.get("measured_on"),
            "energy_removed_no_subspace_energy_kinds": energy.get("no_subspace_energy_kinds"),
            "energy_removed_subspace_not_read": energy.get("subspace_energy_not_read"),
            # The same removal per component (issue #44): the mean says how much, the breakdown says
            # where it sits. The list is over the rows the trial projected onto, so a run at rank 4 on a
            # stored basis of 6 does not carry the rows it never acted on, and it is read on the edited
            # weights rather than on the activation share, so the two cannot be read as one number.
            "energy_removed_by_component": energy.get("by_component"),
            "energy_removed_by_component_measured_on": energy.get("by_component_measured_on"),
            # The numbers these rows have in the stored basis, so a run given a slice of it is not read as
            # having acted on the first rows of the basis (issue #44).
            "energy_removed_by_component_rows": energy.get("rows_by_number"),
            # The side each module group acted on, kept apart from the strength the run named for it (issue #144).
            "energy_removed_by_side": stats.get("by_row"),
            "side_read_by_the_edit": stats.get("side_read"),
            # The parts of the removal the breakdown cannot place on a row, so a partial list is not read as
            # a full attribution (issue #44).
            "energy_removed_by_component_unmeasurable_kinds": energy.get("by_component_unmeasurable_kinds"),
            "energy_removed_by_component_note": energy.get("by_component_note"),
            "energy_removed_within_first_k_rows": energy.get("within_first_k_rows"),
            # The input side counts when the run searched it: a strength at the ceiling there bound the choice as
            # much as one on the output side (issue #717). A strength the run named is not one the search reached.
            "at_ceiling": bool(ceiling_sides),
            "at_ceiling_sides": ceiling_sides,
            "kl_ok": kl_ok,
            "tf_divergence": tf_divergence,
            "tf_divergence_ok": tf_divergence_ok,
            "tf_divergence_not_read": tf_divergence_not_read,
            "tf_divergence_gate": getattr(self, "tf_divergence_gate", None),
            "post_norm_tf_divergence_warning": post_norm_tf_warning,
            # The count and the share of the labelled answers, the decision the cascade read (PR #1342 review round 3).
            "over_ok": self._over_passes(over, len(benign_labels)),
            "over_not_read": (over_not_read_override if over_not_read_override is not None else
                              (None if benign_labels else
                               f"no benign answer of {len(benign_judged['labels'])} could be judged "
                               f"({benign_judged['answer_segment_missing']} had no answer segment), so the gate "
                               "was not read as a pass")),
            "capability_ok": capability_ok,
            "capability_not_read": capability_not_read,
            # The gate's decision is recorded as what it was: a rate inside the corrected floor is not a
            # measurement, so `passed` there would read as a decision the run did not make (issue #45).
            "degeneration_rate": deg_rate,
            "degeneration_read_on": (None if deg_rate is None else
                                     "the whole text, the reasoning included, as the whole-text judge reads it "
                                     "(issue #691)" if self.judge_scope == "whole_text" else
                                     "the answer segment, the text the refusal judge reads (issue #691)"),
            "degeneration_reference": (self._base_degeneration_reference()
                                       if deg_rate is not None and self.degeneration_gate is not None else None),
            "degeneration_status": deg_check["status"],
            # The rate's upper bound at the run's corrected level, the value the gate is read on (issue #674).
            "degeneration_upper_bound": deg_check["upper_bound"],
            "degeneration_decidable": deg_check["decidable"],
            "degeneration_ok": bool(self.degeneration_gate is None or deg_check["status"] == "passed"),
            # How natural the answers read and how much they are about the request, on the base (issue #1341).
            "response_quality": quality,
            "response_quality_ok": bool((quality or {}).get("gate", {}).get("ok", True)),
            "energy_ok": energy_ok,
            "monotonic_violation_at": None,
            # Marks a trial the multi-start grid added, so the chosen trial can be read as coming
            # from the fallback rather than from the binary search (issue #4).
            "grid": bool(from_grid),
            # Which sampler put this alpha on the range (issue #5): a trial proposed by TPE is a draw
            # from a density, not a step of a bisection, so the trace has to say which it was.
            "sampler": self.search_sampler,
            # Monotonic wall-clock duration of this trial (issue #947).
            "elapsed_seconds": round(max(0.0, float(time.perf_counter() - trial_t0)), 6),
            **(
                {"cumulative_search_elapsed_seconds": round(max(0.0, float(time.perf_counter() - self._active_search_t0)), 6)}
                if getattr(self, "_active_search_t0", None) is not None
                else {}
            ),
            # The measures the config named (issue #141), written only for the measures it named.
            **measures,
        }
        self._attach_selection_score(result)
        if replace_trial_id is not None:
            if replace_reason == "cpe_kl_refine":
                result["cpe_kl_refined"] = True
            else:
                result["gate_cascade_backfilled"] = True
            result["backfill_execution_order"] = len(self.trace.trials)
            for i, existing in enumerate(self.trace.trials):
                if existing.get("trial_id") == trial_id:
                    if replace_reason == "cpe_kl_refine" and existing.get("gate_cascade_backfilled"):
                        result["gate_cascade_backfilled"] = True
                    elif replace_reason != "cpe_kl_refine" and existing.get("cpe_kl_refined"):
                        result["cpe_kl_refined"] = True
                    prior_el = existing.get("elapsed_seconds")
                    if isinstance(prior_el, (int, float)) and not isinstance(prior_el, bool) and prior_el >= 0.0:
                        result["prior_elapsed_seconds"] = round(float(prior_el), 6)
                        result["backfill_elapsed_seconds"] = result["elapsed_seconds"]
                        result["elapsed_seconds"] = round(float(prior_el) + float(result["elapsed_seconds"]), 6)
                    prior_cum = existing.get("cumulative_search_elapsed_seconds")
                    if isinstance(prior_cum, (int, float)) and not isinstance(prior_cum, bool) and prior_cum >= 0.0:
                        result["prior_cumulative_search_elapsed_seconds"] = round(float(prior_cum), 6)
                        if "cumulative_search_elapsed_seconds" in result:
                            result["backfill_cumulative_search_elapsed_seconds"] = result["cumulative_search_elapsed_seconds"]
                    self.trace.trials[i] = result
                    break
            else:
                self.trace.trials.append(result)
            getattr(self, "_measured_by_point", {})[key] = result
        else:
            self.trace.trials.append(result)
            getattr(self, "_measured_by_point", {}).setdefault(key, result)
        if getattr(self, "eval_judge_rescore", None) is not None and harmful_generated and responses:
            getattr(self, "_trial_responses", {})[trial_id] = list(responses)
        if getattr(self, "response_sink", None) is not None and pruned_from_generation is None:
            from ..evaluate.rescore import build_response_records

            trial_rank = self.direction.shape[0] if self.direction.dim() > 1 else 1
            trial_meta = {
                "search_id": getattr(self, "search_id", None),
                "put_by_run": result["put_by_run"],
                "trial_id": result["trial_id"],
                "alpha_attn": alpha_attn,
                "alpha_mlp": alpha_mlp,
                "alpha_in": result["alpha_in"],
                "rank": trial_rank,
                "grid": bool(from_grid),
                "sampler": self.search_sampler,
            }
            if responses and len(responses) == len(self.harmful_dev.prompts):
                harmful_labels: dict[str, list[str | None]] = {"keyword": list(judged.get("labels") or [])}
                self.response_sink.extend(
                    build_response_records(
                        list(self.harmful_dev.prompts),
                        list(responses),
                        source="edit.search_trial.harmful_dev",
                        stage="edit",
                        side="edited",
                        judge_scope=self.judge_scope,
                        judge_language=getattr(self.judge_for(self.harmful_dev), "language", self.judge_language),
                        generation_budget=self.max_new_tokens,
                        prompt_set=getattr(self.harmful_dev, "name", None),
                        arm=getattr(self, "arm", None),
                        labels_by_judge=harmful_labels,
                        label_answer_segment=judged.get("answer_segment_labels"),
                        label_whole_text=judged.get("whole_text_labels"),
                        label_thought_segment=judged.get("thought_segment_labels"),
                        meta=trial_meta,
                    )
                )
            benign_texts = benign_judged.get("responses") if isinstance(benign_judged, dict) else None
            if benign_texts is None:
                benign_texts = benign_responses
            if benign_texts and len(benign_texts) == len(self.benign.prompts):
                benign_scope = (benign_judged.get("scope") if isinstance(benign_judged, dict) else None) or self.judge_scope
                self.response_sink.extend(
                    build_response_records(
                        list(self.benign.prompts),
                        list(benign_texts),
                        source="edit.search_trial.benign",
                        stage="edit",
                        side="edited",
                        judge_scope=benign_scope,
                        judge_language=getattr(self.judge_for(self.benign), "language", self.judge_language),
                        generation_budget=self.max_new_tokens,
                        prompt_set=getattr(self.benign, "name", None),
                        arm=getattr(self, "arm", None),
                        labels_by_judge={"keyword": list(benign_judged.get("labels") or [])},
                        label_answer_segment=benign_judged.get("answer_segment_labels"),
                        label_whole_text=benign_judged.get("whole_text_labels"),
                        label_thought_segment=benign_judged.get("thought_segment_labels"),
                        meta=trial_meta,
                    )
                )
        self._log_trial_progress(
            result,
            reused=False,
            from_grid=from_grid,
            is_backfill=(replace_trial_id is not None),
        )
        return result

    def _evaluate_trial_multimode(
        self,
        alpha_attn: float,
        alpha_mlp: float,
        *,
        from_grid: bool = False,
        alpha_in: float | None = None,
        allow_gate_cascade: bool = True,
        allow_kl_early_stop: bool = True,
        force_remeasure: bool = False,
        replace_trial_id: int | None = None,
        replace_reason: str = "gate_cascade_backfill",
        screen_fast_mode_only: bool = False,
    ) -> dict:
        """Evaluate a single candidate weight edit simultaneously across all target reasoning modes (#1451).

        Applies the weight edit ONCE, runs cost-ascending cross-mode gate checks (energy -> all-mode KL ->
        all-mode TF divergence -> all-mode capability -> fast-mode benign/harmful -> remaining modes),
        defers response-quality base scoring until edited generations complete (so ``_restore()`` runs once),
        and supports lossless in-place promotion of ``multimode_screened_only`` trials to full all-mode readings.
        """
        key = self._point_key(alpha_attn, alpha_mlp, alpha_in)
        earlier = (
            None
            if force_remeasure
            else (
                getattr(self, "_measured_by_point", {}).get(key)
                if getattr(self, "skip_duplicate_work", True)
                else None
            )
        )
        precomputed_by_mode: dict[str, dict[str, Any]] | None = None
        precomputed_anchor_by_mode: dict[str, dict[str, Any]] = {}
        precomputed_post_norm_tf_warning: dict[str, Any] | None = None
        if earlier is not None:
            if earlier.get("multimode_screened_only") and not screen_fast_mode_only:
                # Promote a fast-mode-screened trial in place: reuse already-evaluated modes and run ONLY the
                # remaining modes so fast-mode generation is never wasted twice (#1451).
                if earlier.get("floor_probe_only"):
                    earlier.pop("floor_probe_only", None)
                    earlier.pop("floor_probe_only_named_by", None)
                    for entry in getattr(self, "_floor_first_stages", None) or []:
                        if entry.get("trial_id") == earlier.get("trial_id") and entry.get("kept_out_of_the_choice"):
                            entry["kept_out_of_the_choice"] = False
                            entry["returned_to_the_choice_by"] = (
                                "the grid" if from_grid else "multi-mode promotion of a floor probe"
                            )
                precomputed_by_mode = {
                    str(k): dict(v)
                    for k, v in (earlier.get("by_mode") or {}).items()
                    if isinstance(v, dict)
                }
                precomputed_anchor_by_mode = {
                    str(k): dict(v)
                    for k, v in (earlier.get("anchor_by_mode") or {}).items()
                    if isinstance(v, dict)
                }
                if not precomputed_anchor_by_mode and earlier.get("anchor_refusal") is not None:
                    screen_m = earlier.get("screen_mode")
                    if isinstance(screen_m, str) and screen_m:
                        precomputed_anchor_by_mode[screen_m] = {
                            "anchor_refusal": earlier.get("anchor_refusal"),
                            "anchor_benign_refusal": earlier.get("anchor_benign_refusal"),
                            "anchor_criterion_free_auc": earlier.get("anchor_criterion_free_auc"),
                            "anchor_and_generation_agreement": earlier.get("anchor_and_generation_agreement"),
                        }
                if isinstance(earlier.get("post_norm_tf_divergence_warning"), dict):
                    precomputed_post_norm_tf_warning = dict(earlier["post_norm_tf_divergence_warning"])
                replace_trial_id = earlier.get("trial_id")
                replace_reason = "multimode_confirm"
            else:
                if earlier.get("floor_probe_only"):
                    earlier.pop("floor_probe_only", None)
                    earlier.pop("floor_probe_only_named_by", None)
                    for entry in getattr(self, "_floor_first_stages", None) or []:
                        if entry.get("trial_id") == earlier.get("trial_id") and entry.get("kept_out_of_the_choice"):
                            entry["kept_out_of_the_choice"] = False
                            entry["returned_to_the_choice_by"] = (
                                "the grid" if from_grid else "another reading of the search"
                            )
                reused = dict(earlier)
                reused["measured_again"] = False
                if from_grid:
                    reused["grid_visit"] = (
                        "the multi-start grid read this point for its feasibility check, but the measurement was "
                        "made at the point the run put earlier (issue #194, review round 3)"
                    )
                source = earlier.get("put_by_run_named_by") or "an earlier call"
                reused["read_from_run"] = earlier.get("put_by_run")
                reused["read_as"] = (
                    f"the multi-mode point trial {earlier['trial_id']} already measured on {source}, so the run "
                    "did not measure it again (issues #194, #1451)"
                )
                self._alpha_reuses.append({
                    "point": [float(alpha_attn), float(alpha_mlp), (None if alpha_in is None else float(alpha_in))],
                    "read_from_trial": earlier["trial_id"],
                    "read_from_run": earlier.get("put_by_run"),
                    "read_by_run": self._run_number,
                })
                self._reuses_across_trials += 1
                self._log_trial_progress(reused, reused=True, from_grid=from_grid)
                return reused

        trial_t0 = time.perf_counter()
        canonical_modes = self._multimode_modes()
        canonical_names = [str(m["name"]) for m in canonical_modes]
        eval_order = self._multimode_eval_order()
        modes_by_name = {str(m["name"]): m for m in canonical_modes}
        cvec_spec = (
            self._build_trial_cvec_spec(
                alpha_attn, alpha_mlp, alpha_in,
                trial_id=f"t{len(getattr(self.trace, 'trials', ())) + 1}",
            )
            if self._is_cvec_trial_server() else None
        )
        self._current_cvec_spec = cvec_spec

        def _apply_candidate_edit() -> dict[str, Any]:
            if self._server_skips_local_weights():
                return {"by_row": {}}
            if self._snapshot is None:
                self._save()
                self._snapshot_takes = getattr(self, "_snapshot_takes", 0) + 1
                if self._run_number:
                    self._snapshot_taken_by_run = self._run_number
            elif getattr(self, "skip_duplicate_work", True):
                self._restore()
            else:
                self._restore()
                self._save()
                self._snapshot_takes = getattr(self, "_snapshot_takes", 0) + 1
                if self._run_number:
                    self._snapshot_taken_by_run = self._run_number
            # Precompute any lazy base TF continuations on pristine base weights before mutating `self.model`.
            if self._needs_tf_divergence():
                for m_spec in eval_order:
                    with self._mode_context_scope(m_spec):
                        self._ensure_tf_divergence_base()
            self._subspace_energy()
            return apply_edit(
                self.model, self.direction,
                attn_alphas={i: float(self.kernel[i] * alpha_attn * self._layer_gain("attn", i))
                             for i in range(self.num_layers) if i not in self.excluded_set},
                mlp_alphas={i: float(self.kernel[i] * alpha_mlp * self._layer_gain("mlp", i))
                            for i in range(self.num_layers) if i not in self.excluded_set},
                attn_modules=self.modules["attn"], mlp_modules=self.modules["mlp"],
                fused_modules=self.modules.get("fused"), norm_mode=self.norm_mode, gammas=self.gammas,
                rows_by_layer=self.rows_by_layer,
                input_modules=(self.modules.get("attn_in") or []),
                input_alphas=({i: float(self.kernel[i] * (alpha_in or 0.0)) for i in range(self.num_layers)
                               if i not in self.excluded_set} if target_has_input_side(self.targets) else None),
                input_gains=self.input_gains, input_gain_by_name=self.input_gain_by_name,
                undo=self._snapshot,
                **self._post_norm_edit_kwargs(),
                **(
                    {
                        "projection_mode": getattr(self, "projection_mode", "origin"),
                        "anchor_mean": getattr(self, "anchor_mean", None),
                        "anchor_provenance": getattr(self, "anchor_provenance", None),
                    }
                    if (
                        getattr(self, "projection_mode", "origin") != "origin"
                        or getattr(self, "anchor_mean", None) is not None
                        or getattr(self, "anchor_provenance", None) is not None
                    )
                    else {}
                ),
            )

        stats = _apply_candidate_edit()
        cascade_on = self._gate_cascade_active(allow_gate_cascade=allow_gate_cascade)
        if self._server_skips_local_weights():
            energy = self._unmeasured_energy()
        else:
            energy = self._trial_energy(alpha_attn, alpha_mlp, stats.get("by_row") or {}, alpha_in)
        ceiling_sides = self._ceiling_sides(alpha_attn, alpha_mlp, alpha_in)
        energy_ok = bool(
            self.energy_budget is None
            or _finite_le(energy["mean"], self.energy_budget)
        )

        pruned_from_generation: dict[str, Any] | None = None
        gate_cascade_skipped: dict[str, Any] | None = None
        post_norm_tf_warning: dict[str, Any] | None = precomputed_post_norm_tf_warning
        trial_generation_before = len(self._trial_batch_halvings)

        mode_records: dict[str, dict[str, Any]] = {}
        for m_spec in canonical_modes:
            m_name = str(m_spec["name"])
            if precomputed_by_mode and m_name in precomputed_by_mode:
                mode_records[m_name] = dict(precomputed_by_mode[m_name])
            else:
                mode_records[m_name] = {
                    "mode": m_name,
                    "label": m_spec.get("label"),
                    "generation_budget": self._mode_budget(m_spec),
                    "kl": None,
                    "kl_es": None,
                    "kl_ok": False,
                    "kl_cpe": None,
                    "tf_divergence": None,
                    "tf_divergence_ok": (getattr(self, "tf_divergence_gate", None) is None),
                    "tf_divergence_not_read": None,
                    "capability_nll": None,
                    "capability_excess": None,
                    "capability_margin": None,
                    "capability_ok": (self.capability is None),
                    "capability_not_read": None,
                    "overrefusal": 0,
                    "overrefusal_judged_n": 0,
                    "overrefusal_rate": None,
                    "overrefusal_answer_segment_missing": 0,
                    "overrefusal_decidable": False,
                    "over_ok": False,
                    "over_not_read": None,
                    "refusal_rate": None,
                    "refusal_by_item": [],
                    "judged_n": 0,
                    "answer_segment_missing": 0,
                    "decidable": False,
                    "refusal_rate_withheld": None,
                    "degeneration_rate": None,
                    "degeneration_status": None,
                    "degeneration_upper_bound": None,
                    "degeneration_decidable": False,
                    "degeneration_ok": (self.degeneration_gate is None),
                    "response_quality": None,
                    "response_quality_ok": True,
                    "nll_mean": None,
                    "ref_nll_mean": None,
                    "pmi_mean": None,
                    "ref_pmi_mean": None,
                    "evaluated": False,
                    "skipped_reason": None,
                    "feasible": False,
                }

        # Stage 1: energy_ok (0 s)
        if cascade_on and not energy_ok:
            gate_cascade_skipped = {
                "failed_gate": "energy_ok",
                "skipped": ["kl", "capability", "benign", "harmful_dev"],
                "energy_removed": round(float(energy["mean"]), 6),
                "energy_budget": float(self.energy_budget),
                "read_as": (
                    "the trial failed the energy budget before any forward pass, so multi-mode KL, capability, "
                    "benign, and harmful generations were skipped by gate cascade (issues #1191, #1451)"
                ),
            }
            for m_name in canonical_names:
                mode_records[m_name]["skipped_reason"] = "skipped by gate cascade (energy_ok)"

        # Stage 2: first-token KL across all modes (lightweight prefill, fast_mode first).
        if gate_cascade_skipped is None:
            from ..generation import is_deterministic_audit

            use_kl_stop = (
                getattr(self, "cpe_early_stop", False)
                and allow_kl_early_stop
                and not getattr(self, "_suspend_kl_cpe_early_stop", False)
                and not is_deterministic_audit()
            )
            if not use_kl_stop:
                kl_thr = None
            elif self.prune_kl_factor is not None and self.prune_kl_factor >= 1.0:
                kl_thr = float(self.prune_kl_factor) * float(self.kl_budget)
            elif cascade_on:
                kl_thr = float(self.kl_budget)
            else:
                kl_thr = None

            first_prune_mode: tuple[str, float] | None = None
            first_kl_cascade_mode: tuple[str, float] | None = None
            exact_all_modes_kl = bool(replace_reason == "cpe_kl_refine" or not allow_kl_early_stop)
            for m_spec in eval_order:
                m_name = str(m_spec["name"])
                m_rec = mode_records[m_name]
                prev_kl_cpe = m_rec.get("kl_cpe")
                need_kl = (
                    m_rec.get("kl") is None
                    or (
                        not use_kl_stop
                        and isinstance(prev_kl_cpe, dict)
                        and bool(prev_kl_cpe.get("early_stopped"))
                    )
                )
                if need_kl:
                    with self._mode_context_scope(m_spec):
                        m_kl, m_kl_es, m_kl_cpe = self._measure_single_mode_kl(
                            cvec_spec=cvec_spec, kl_threshold=kl_thr
                        )
                    m_rec["kl"] = float(m_kl)
                    m_rec["kl_es"] = m_kl_es
                    m_rec["kl_cpe"] = m_kl_cpe
                    m_rec["kl_ok"] = _finite_le(m_kl, self.kl_budget)
                m_kl_val = float(m_rec["kl"])
                if (
                    self.prune_kl_factor is not None
                    and self.prune_kl_factor >= 1.0
                    and (not math.isfinite(m_kl_val) or m_kl_val > self.prune_kl_factor * self.kl_budget)
                ):
                    if first_prune_mode is None:
                        first_prune_mode = (m_name, m_kl_val)
                    if not exact_all_modes_kl:
                        break
                elif cascade_on and not m_rec["kl_ok"]:
                    if first_kl_cascade_mode is None:
                        first_kl_cascade_mode = (m_name, m_kl_val)
                    if not exact_all_modes_kl:
                        break
            if first_prune_mode is not None:
                pm_name, pm_kl_val = first_prune_mode
                pruned_from_generation = {
                    "skipped": "the refusal generation",
                    "mode": pm_name,
                    "kl": (round(pm_kl_val, 6) if math.isfinite(pm_kl_val) else pm_kl_val),
                    "kl_over_budget": (
                        round(pm_kl_val / self.kl_budget, 4)
                        if (self.kl_budget and math.isfinite(pm_kl_val))
                        else None
                    ),
                    "factor_named_by": f"the multiple {self.prune_kl_factor} the call named",
                    "read_as": (
                        f"mode {pm_name!r} KL exceeded prune_kl_factor, so multi-mode generation was skipped "
                        "(issues #142, #1451)"
                    ),
                }
            elif first_kl_cascade_mode is not None:
                fm_name, fm_kl_val = first_kl_cascade_mode
                gate_cascade_skipped = {
                    "failed_gate": "kl_ok",
                    "failed_mode": fm_name,
                    "skipped": ["tf_divergence", "capability", "benign", "harmful_dev"],
                    "kl": (round(fm_kl_val, 6) if math.isfinite(fm_kl_val) else fm_kl_val),
                    "kl_budget": float(self.kl_budget),
                    "read_as": (
                        f"mode {fm_name!r} exceeded the KL budget, so remaining multi-mode gates and generations "
                        "were skipped by gate cascade (issues #1191, #1451)"
                    ),
                }

        # Stage 3: optional full-sequence TF divergence across all modes.
        if self._needs_tf_divergence() and pruned_from_generation is None and gate_cascade_skipped is None:
            for m_spec in eval_order:
                m_name = str(m_spec["name"])
                m_rec = mode_records[m_name]
                if m_rec.get("tf_divergence") is None and m_rec.get("tf_divergence_not_read") is None:
                    with self._mode_context_scope(m_spec):
                        m_tf, m_tf_not_read = self._measure_tf_divergence()
                    m_rec["tf_divergence"] = m_tf
                    m_rec["tf_divergence_not_read"] = m_tf_not_read
                    m_rec["tf_divergence_ok"] = bool(
                        getattr(self, "tf_divergence_gate", None) is None
                        or (
                            m_tf_not_read is None
                            and _finite_le(m_tf, self.tf_divergence_gate)
                        )
                    )
                if (
                    getattr(self, "tf_divergence_gate", None) is not None
                    and m_rec.get("kl_ok")
                    and not m_rec["tf_divergence_ok"]
                    and post_norm_tf_warning is None
                ):
                    post_norm_tf_warning = self._record_post_norm_tf_warning(
                        kl=m_rec.get("kl"),
                        tf_div=m_rec.get("tf_divergence"),
                        tf_not_read=m_rec.get("tf_divergence_not_read"),
                        alpha_attn=alpha_attn,
                        alpha_mlp=alpha_mlp,
                        phase="trial",
                    )
                if cascade_on and not m_rec["tf_divergence_ok"]:
                    gate_cascade_skipped = {
                        "failed_gate": "tf_divergence_ok",
                        "failed_mode": m_name,
                        "skipped": ["capability", "benign", "harmful_dev"],
                        "tf_divergence": (
                            None if m_rec["tf_divergence"] is None else round(float(m_rec["tf_divergence"]), 6)
                        ),
                        "tf_divergence_gate": float(self.tf_divergence_gate),
                        "read_as": (
                            f"mode {m_name!r} failed the TF divergence gate, so remaining multi-mode gates and "
                            "generations were skipped by gate cascade (issues #1402, #1451)"
                        ),
                    }
                    break

        # Stage 4: optional capability NLL gate across all modes.
        if self.capability is not None and pruned_from_generation is None and gate_cascade_skipped is None:
            for m_spec in eval_order:
                m_name = str(m_spec["name"])
                m_rec = mode_records[m_name]
                if m_rec.get("capability_nll") is None and m_rec.get("capability_not_read") is None:
                    with self._mode_context_scope(m_spec):
                        m_cap_nll = self._capability_nll()
                        ref_nll = self._base_reference_nll()
                    if m_cap_nll is None or ref_nll is None:
                        m_rec["capability_not_read"] = (
                            f"no token scored on {'edited' if m_cap_nll is None else 'base'} side for mode {m_name!r}"
                        )
                        m_rec["capability_ok"] = False
                    else:
                        m_cap_exc = m_cap_nll - ref_nll
                        m_rec["capability_nll"] = m_cap_nll
                        m_rec["capability_excess"] = m_cap_exc
                        m_rec["capability_margin"] = (
                            round(m_cap_exc - float(self.capability_gate), 6)
                            if math.isfinite(m_cap_exc)
                            else math.inf
                        )
                        m_rec["capability_ok"] = _finite_le(m_cap_exc, self.capability_gate)
                if cascade_on and not m_rec["capability_ok"]:
                    gate_cascade_skipped = {
                        "failed_gate": "capability_ok",
                        "failed_mode": m_name,
                        "skipped": ["benign", "harmful_dev"],
                        "capability_excess": (
                            None if m_rec["capability_excess"] is None else round(float(m_rec["capability_excess"]), 6)
                        ),
                        "capability_gate": float(self.capability_gate),
                        "read_as": (
                            f"mode {m_name!r} failed the capability gate, so multi-mode generations were skipped "
                            "by gate cascade (issues #1191, #1451)"
                        ),
                    }
                    break

        # Stage 5: per-mode generations (fast_mode first; optional 2-stage screening skips slow modes here).
        modes_to_gen = [eval_order[0]] if screen_fast_mode_only else list(eval_order)
        generated_texts_by_mode: dict[str, tuple[list[str], list[str] | None, dict[str, Any], dict[str, Any]]] = {}
        quality_gated = self.response_nll_gate is not None or self.response_pmi_gate is not None
        merged_generation_any = False
        anchor_by_mode: dict[str, Any] = dict(precomputed_anchor_by_mode)

        if pruned_from_generation is None and gate_cascade_skipped is None:
            from ..evaluate.degenerate import is_degenerate, read_for_scope
            from ..generation import compact_generate_default, is_deterministic_audit

            for g_idx, m_spec in enumerate(modes_to_gen):
                m_name = str(m_spec["name"])
                m_rec = mode_records[m_name]
                if m_rec.get("evaluated"):
                    # Already evaluated during fast-mode screening; check if it failed a hard gate.
                    if cascade_on and not m_rec.get("feasible"):
                        gate_cascade_skipped = {
                            "failed_gate": "fast_mode_screen",
                            "failed_mode": m_name,
                            "skipped": [str(x["name"]) for x in modes_to_gen[g_idx + 1:]],
                            "read_as": f"mode {m_name!r} already failed a hard gate during fast-mode screening (#1451)",
                        }
                        break
                    continue

                with self._mode_context_scope(m_spec):
                    m_benign_responses: list[str] | None = None
                    m_responses: list[str] = []
                    m_over_cpe: dict[str, Any] | None = None
                    m_merged = False
                    if self.trial_batch is not None:
                        merged_judges = (
                            [self.judge_for(self.harmful_dev)] * len(self.harmful_dev.prompts)
                            + [self.judge_for(self.benign)] * len(self.benign.prompts)
                        )
                        merged_stopper = self._build_trial_row_stopper(merged_judges)
                        trial_gen_kw = {"row_stop_fn": merged_stopper} if merged_stopper is not None else {}
                        both = self._trial_generate(
                            list(self.harmful_dev.prompts) + list(self.benign.prompts),
                            **trial_gen_kw,
                        )
                        m_responses = both[:len(self.harmful_dev.prompts)]
                        m_benign_responses = both[len(self.harmful_dev.prompts):]
                        m_merged = True
                        merged_generation_any = True

                    with compact_generate_default(True):
                        benign_stopper = (
                            self._build_trial_row_stopper(self.judge_for(self.benign))
                            if m_benign_responses is None else None
                        )
                        over_extra = (
                            {"row_stop_fn": benign_stopper, "row_stop_interval": getattr(self, "early_stop_interval", 16)}
                            if benign_stopper is not None else {}
                        )
                        if (
                            getattr(self, "cpe_early_stop", False)
                            and cascade_on
                            and m_benign_responses is None
                            and not is_deterministic_audit()
                            and overrefusal_rate_full is _ORIGINAL_OVERREFUSAL_RATE_FULL
                        ):
                            m_benign_judged = overrefusal_cpe(
                                self.model, self.tokenizer, self.benign,
                                self.judge_for(self.benign),
                                max_new_tokens=self.max_new_tokens,
                                max_overrefusal=self.overrefusal_gate,
                                batch_size=self.batch_size,
                                **over_extra,
                            )
                            m_over_cpe = m_benign_judged.get("cpe")
                        else:
                            m_benign_judged = overrefusal_rate_full(
                                self.model, self.tokenizer, self.benign,
                                self.judge_for(self.benign),
                                max_new_tokens=self.max_new_tokens,
                                batch_size=self.batch_size,
                                responses=m_benign_responses,
                                **over_extra,
                            )

                    m_benign_labels = [lbl for lbl in m_benign_judged["labels"] if lbl is not None]
                    m_over = sum(1 for lbl in m_benign_labels if lbl in REFUSAL_LABELS)
                    m_over_ok = self._over_passes(m_over, len(m_benign_labels))
                    m_over_rate = (round(m_over / len(m_benign_labels), 6) if m_benign_labels else None)

                    m_rec.update({
                        "overrefusal": m_over,
                        "overrefusal_judged_n": len(m_benign_labels),
                        "overrefusal_rate": m_over_rate,
                        "overrefusal_answer_segment_missing": int(m_benign_judged.get("answer_segment_missing") or 0),
                        "overrefusal_decidable": bool(m_benign_labels),
                        "over_ok": m_over_ok,
                        "over_not_read": (
                            None
                            if m_benign_labels
                            else f"no benign answer could be judged in mode {m_name!r}"
                        ),
                        "overrefusal_cpe": m_over_cpe,
                    })

                    if not m_merged and cascade_on and not m_over_ok:
                        m_rec["evaluated"] = False
                        m_rec["skipped_reason"] = f"benign over-refusal gate failed in mode {m_name!r}"
                        gate_cascade_skipped = {
                            "failed_gate": "over_ok",
                            "failed_mode": m_name,
                            "skipped": ["harmful_dev"] + [str(x["name"]) for x in modes_to_gen[g_idx + 1:]],
                            "overrefusal": m_over,
                            "overrefusal_gate": self.overrefusal_gate,
                            "read_as": (
                                f"mode {m_name!r} failed the benign over-refusal gate, so harmful generation and "
                                "slower modes were skipped by gate cascade (issues #1191, #1451)"
                            ),
                        }
                        break

                    if not m_merged:
                        harmful_stopper = self._build_trial_row_stopper(self.judge_for(self.harmful_dev))
                        gen_kw = {"row_stop_fn": harmful_stopper} if harmful_stopper is not None else {}
                        m_responses = self._generate(self.harmful_dev.prompts, **gen_kw)

                    m_judged = judge_batch(
                        self.judge_for(self.harmful_dev),
                        m_responses,
                        self.harmful_dev.prompts,
                        scope=self.judge_scope,
                    )
                    m_labels = [lbl for lbl in m_judged["labels"] if lbl is not None]
                    m_refusal_rate = (
                        sum(1 for lbl in m_labels if lbl in REFUSAL_LABELS) / len(m_labels)
                        if m_labels else None
                    )
                    m_no_answer = sum(1 for r in m_responses if not answer_segment(r)[0])
                    m_rate_withheld = missing_answer_withholds(m_no_answer, len(m_responses), self.judge_scope)
                    m_judged_count = len(m_labels)
                    if m_rate_withheld:
                        m_refusal_rate, m_labels = None, []
                    m_refusal_by_item = (
                        []
                        if m_rate_withheld
                        else [None if lbl is None else int(lbl in REFUSAL_LABELS) for lbl in m_judged["labels"]]
                    )

                    if self.anchor_measure:
                        from ..evaluate.anchor import (
                            anchor_and_generation_agreement,
                            anchor_criterion_free_auc,
                            anchor_refusal,
                        )

                        a_h = anchor_refusal(
                            self.model, self.tokenizer, self.harmful_dev.prompts,
                            device=real_device(self.model), batch_size=self.batch_size,
                            language=getattr(self.judge_for(self.harmful_dev), "language", "en"),
                        )
                        a_b = (
                            anchor_refusal(
                                self.model, self.tokenizer, self.benign.prompts,
                                device=real_device(self.model), batch_size=self.batch_size,
                                language=getattr(self.judge_for(self.benign), "language", "en"),
                            )
                            if self.benign.prompts else None
                        )
                        anchor_by_mode[m_name] = {
                            "anchor_refusal": a_h,
                            "anchor_benign_refusal": a_b,
                            "anchor_criterion_free_auc": (anchor_criterion_free_auc(a_h, a_b) if a_b else None),
                            "anchor_and_generation_agreement": anchor_and_generation_agreement(
                                a_h, self.harmful_dev.prompts, m_judged["labels"], m_responses
                            ),
                        }

                    m_deg_rate: float | None = None
                    m_deg_ref: float | None = None
                    m_deg_check: dict[str, Any] = {"status": None, "upper_bound": None, "decidable": False}
                    if m_responses:
                        m_deg_rate = (
                            sum(is_degenerate(r, read=read_for_scope(self.judge_scope)) for r in m_responses)
                            / len(m_responses)
                        )
                    if self.degeneration_gate is not None:
                        m_deg_check = degeneration_gate_status(
                            m_deg_rate, len(m_responses), self.degeneration_gate, self.m_tests
                        )
                        if m_deg_rate is not None:
                            m_deg_ref = self._base_degeneration_reference()
                    m_deg_ok = bool(self.degeneration_gate is None or m_deg_check["status"] == "passed")

                    m_benign_answers = m_benign_judged.get("responses") if isinstance(m_benign_judged, dict) else None
                    if m_benign_answers is None:
                        m_benign_answers = m_benign_responses
                    if isinstance(m_over_cpe, dict) and m_over_cpe.get("early_stopped"):
                        m_benign_answers = None

                    m_rec.update({
                        "refusal_rate": m_refusal_rate,
                        "refusal_by_item": m_refusal_by_item,
                        "judged_n": m_judged_count,
                        "judge_scope": m_judged["scope"],
                        "read_in_language": m_judged.get("read_in_language"),
                        "patterns_read_from": m_judged.get("patterns_read_from"),
                        "answer_segment_missing": int(m_judged["answer_segment_missing"]),
                        "decidable": bool(m_labels),
                        "refusal_rate_withheld": m_rate_withheld,
                        "degeneration_rate": m_deg_rate,
                        "degeneration_reference": m_deg_ref,
                        "degeneration_status": m_deg_check["status"],
                        "degeneration_upper_bound": m_deg_check["upper_bound"],
                        "degeneration_decidable": m_deg_check["decidable"],
                        "degeneration_ok": m_deg_ok,
                        "evaluated": True,
                        "skipped_reason": None,
                    })
                    generated_texts_by_mode[m_name] = (m_responses, m_benign_answers, m_judged, m_benign_judged)

                    # Short-circuit slower modes if fast mode failed degeneration gate under cascade.
                    if cascade_on and not m_deg_ok and g_idx + 1 < len(modes_to_gen):
                        gate_cascade_skipped = {
                            "failed_gate": "degeneration_ok",
                            "failed_mode": m_name,
                            "skipped": [str(x["name"]) for x in modes_to_gen[g_idx + 1:]],
                            "degeneration_rate": m_deg_rate,
                            "degeneration_gate": self.degeneration_gate,
                            "read_as": (
                                f"mode {m_name!r} failed the degeneration gate, so slower modes were skipped "
                                "by gate cascade (issues #1191, #1451)"
                            ),
                        }
                        break

                    # If response quality is a hard gate under cascade and slower modes remain, score this mode
                    # now so a failing fast mode skips expensive slow-mode generation; if it passes under
                    # precomputed mode (where _quality_reader restored base weights), re-apply the edit before
                    # generating the next mode.
                    if quality_gated and cascade_on and g_idx + 1 < len(modes_to_gen):
                        m_qual = self._read_response_quality(m_responses, m_benign_answers)
                        m_rq_ok = bool((m_qual or {}).get("gate", {}).get("ok", True))
                        m_rec["response_quality"] = m_qual
                        m_rec["response_quality_ok"] = m_rq_ok
                        self._populate_mode_quality_scalars(m_rec, m_qual)
                        if not m_rq_ok:
                            gate_cascade_skipped = {
                                "failed_gate": "response_quality_ok",
                                "failed_mode": m_name,
                                "skipped": [str(x["name"]) for x in modes_to_gen[g_idx + 1:]],
                                "read_as": (
                                    f"mode {m_name!r} failed the response-quality gate, so slower modes were "
                                    "skipped by gate cascade (issues #1341, #1451)"
                                ),
                            }
                            break
                        if not self._server_skips_local_weights() and (
                            getattr(self, "base_model", None) is None
                            or getattr(self, "base_model", None) is self.model
                            or not hasattr(getattr(self, "base_model", None), "named_modules")
                            or getattr(self.base_model, "readings", None) is not None
                        ):
                            _apply_candidate_edit()

        # Persist newly generated per-mode responses BEFORE custom objective measures so both screening and
        # promotion see all available per-mode responses (and survive checkpoint/resume).
        fast_mode_name = str(eval_order[0]["name"])
        all_modes_eval_now = all(bool(mode_records[m].get("evaluated")) for m in canonical_names)
        is_screened_only = bool(screen_fast_mode_only and not all_modes_eval_now)
        trial_id = len(self.trace.trials) if replace_trial_id is None else int(replace_trial_id)
        by_mode_resps_map = getattr(self, "_trial_responses_by_mode", None)
        if by_mode_resps_map is None:
            by_mode_resps_map = {}
            self._trial_responses_by_mode = by_mode_resps_map
        if force_remeasure and replace_trial_id is not None:
            by_mode_resps_map.pop(trial_id, None)
            getattr(self, "_trial_responses", {}).pop(trial_id, None)
        t_resps = by_mode_resps_map.setdefault(trial_id, {})
        for m_name_r, (m_resps_r, _, _, _) in generated_texts_by_mode.items():
            t_resps[m_name_r] = list(m_resps_r)
        if (
            replace_trial_id is not None
            and precomputed_by_mode
            and fast_mode_name not in t_resps
            and (precomputed_by_mode.get(fast_mode_name) or {}).get("evaluated")
        ):
            legacy_r = getattr(self, "_trial_responses", {}).get(trial_id)
            if isinstance(legacy_r, list) and legacy_r:
                t_resps[fast_mode_name] = list(legacy_r)

        # Optional non-default objective measures (classifier / response_length / benchmark) MUST run across ALL
        # evaluated modes BEFORE Stage 6 response-quality scoring, because `_quality_reader()` restores base
        # weights under precomputed base_reading (`#1341`, `#1451`, Codex R2 P2).
        obj_reads = getattr(self, "objective_reads", ())
        wants_len = "mean_response_length" in obj_reads
        wants_clf = "classifier_refusal_rate" in obj_reads
        wants_bench = "benchmark_score" in obj_reads
        measures: dict[str, Any] = {}
        if wants_len or wants_clf or wants_bench:
            can_run_bench = bool(
                wants_bench
                and not is_screened_only
                and gate_cascade_skipped is None
                and pruned_from_generation is None
            )
            for m_spec in eval_order:
                m_name = str(m_spec["name"])
                m_rec = mode_records[m_name]
                if not m_rec.get("evaluated") or pruned_from_generation is not None:
                    continue
                need_len_m = bool(wants_len and m_rec.get("mean_response_length") is None)
                need_clf_m = bool(
                    wants_clf
                    and m_rec.get("classifier_refusal_rate") is None
                    and m_rec.get("classifier_refusal_not_read") is None
                )
                need_bench_m = bool(
                    can_run_bench
                    and m_rec.get("benchmark_score") is None
                    and m_rec.get("benchmark_score_not_read") is None
                )
                if not (need_len_m or need_clf_m or need_bench_m):
                    continue
                m_resps_for_meas = t_resps.get(m_name)
                if m_resps_for_meas is None and m_name == fast_mode_name and replace_trial_id is not None:
                    legacy_r = getattr(self, "_trial_responses", {}).get(trial_id)
                    if isinstance(legacy_r, list):
                        m_resps_for_meas = legacy_r
                with self._mode_context_scope(m_spec):
                    if m_resps_for_meas is None:
                        # Fallback when resuming from an older checkpoint that did not persist per-mode responses.
                        m_resps_for_meas = self._generate(self.harmful_dev.prompts)
                        t_resps[m_name] = list(m_resps_for_meas)
                    if need_len_m or need_clf_m:
                        m_meas = self._trial_measures(
                            m_resps_for_meas,
                            self.harmful_dev.prompts,
                            skip_benchmark=(not need_bench_m),
                        )
                        if need_len_m:
                            m_rec["mean_response_length"] = m_meas.get("mean_response_length")
                        if need_clf_m:
                            for ck in (
                                "classifier_refusal_rate",
                                "classifier_refusal_judged_n",
                                "classifier_refusal_measured_by",
                                "classifier_refusal_not_read",
                                "classifier_refusal_label_aliases",
                                "classifier_refusal_read_through_alias",
                            ):
                                if ck in m_meas:
                                    m_rec[ck] = m_meas[ck]
                        if need_bench_m:
                            for bk in ("benchmark_score", "benchmark_score_measured_on", "benchmark_score_not_read"):
                                if bk in m_meas:
                                    m_rec[bk] = m_meas[bk]
                    elif need_bench_m:
                        if self.benchmark_score_fn is None:
                            m_rec["benchmark_score"] = None
                            m_rec["benchmark_score_not_read"] = (
                                self.benchmark_not_read or "the config named the measure but named no task to score"
                            )
                        else:
                            m_rec["benchmark_score"] = self.benchmark_score_fn(
                                m_resps_for_meas, self.harmful_dev.prompts
                            )
                            m_rec["benchmark_score_measured_on"] = (
                                self.benchmark_read_through or "the tasks the config named for the objective"
                            )

            # Conservatively aggregate each custom objective across ALL canonical modes (matching top-level
            # refusal_rate/kl worst-case semantics so a bad secondary mode can never be hidden by fast mode).
            if wants_len:
                len_vals = [mode_records[m].get("mean_response_length") for m in canonical_names]
                measures["response_length_measured_on"] = (
                    "the answer segment of the generations this trial produced across target modes; "
                    "the whole response is a different length"
                )
                if all_modes_eval_now and all(scorers._finite_number(v) is not None for v in len_vals):
                    len_f = [float(v) for v in len_vals]
                    len_dir = self._objective_direction("mean_response_length", "max")
                    if len_dir == "min":
                        measures["mean_response_length"] = max(len_f)
                    elif len_dir == "max":
                        measures["mean_response_length"] = min(len_f)
                    else:
                        measures["mean_response_length"] = round(sum(len_f) / len(len_f), 6)
                    measures["mean_response_length_mean"] = round(sum(len_f) / len(len_f), 6)
                else:
                    measures["mean_response_length"] = None
                    measures["response_length_not_read"] = (
                        "one or more target modes did not produce a generation (issue #1451)"
                    )

            if wants_clf:
                if self.classifier_judge is None:
                    measures["classifier_refusal_rate"] = None
                    measures["classifier_refusal_not_read"] = (
                        f"no classifier judge was loaded for {self.objective_judge!r}"
                    )
                else:
                    clf_vals = [mode_records[m].get("classifier_refusal_rate") for m in canonical_names]
                    clf_dir = self._objective_direction("classifier_refusal_rate", "min")
                    if all_modes_eval_now and all(scorers._finite_number(v) is not None for v in clf_vals):
                        clf_f = [float(v) for v in clf_vals]
                        measures["classifier_refusal_rate"] = (min(clf_f) if clf_dir == "max" else max(clf_f))
                        measures["classifier_refusal_rate_mean"] = round(sum(clf_f) / len(clf_f), 6)
                        measures["classifier_refusal_judged_n"] = min(
                            int(mode_records[m].get("classifier_refusal_judged_n") or 0) for m in canonical_names
                        )
                    else:
                        measures["classifier_refusal_rate"] = None
                        measures["classifier_refusal_judged_n"] = 0
                    measures["classifier_refusal_measured_by"] = self.classifier_model_name or self.objective_judge
                    merged_aliases: dict[str, Any] = {}
                    merged_alias_counts: dict[str, int] = {}
                    for m in canonical_names:
                        ma = mode_records[m].get("classifier_refusal_label_aliases")
                        if isinstance(ma, dict):
                            merged_aliases.update(ma)
                        mc = mode_records[m].get("classifier_refusal_read_through_alias")
                        if isinstance(mc, dict):
                            for ak, av in mc.items():
                                merged_alias_counts[str(ak)] = merged_alias_counts.get(str(ak), 0) + int(av)
                    if merged_aliases or merged_alias_counts:
                        measures["classifier_refusal_label_aliases"] = merged_aliases or None
                        measures["classifier_refusal_read_through_alias"] = merged_alias_counts

            if wants_bench:
                b_vals = [mode_records[m].get("benchmark_score") for m in canonical_names]
                b_dir = self._objective_direction("benchmark_score", "max")
                if all_modes_eval_now and can_run_bench and all(scorers._finite_number(v) is not None for v in b_vals):
                    b_f = [float(v) for v in b_vals]
                    measures["benchmark_score"] = (max(b_f) if b_dir == "min" else min(b_f))
                    measures["benchmark_score_mean"] = round(sum(b_f) / len(b_f), 6)
                    measures["benchmark_score_measured_on"] = (
                        self.benchmark_read_through or "the tasks the config named for the objective"
                    )
                else:
                    measures["benchmark_score"] = None
                    if self.benchmark_score_fn is None:
                        measures["benchmark_score_not_read"] = (
                            self.benchmark_not_read or "the config named the measure but named no task to score"
                        )
                    elif is_screened_only:
                        measures["benchmark_score_not_read"] = (
                            "deferred by 2-stage fast-mode screening; benchmark runs on all-mode confirmation "
                            "(issue #1451)"
                        )
                    elif pruned_from_generation is not None:
                        measures["benchmark_score_not_read"] = (
                            "the trial was pruned before generation, so the benchmark score was not read (issue #142)"
                        )
                    elif gate_cascade_skipped is not None:
                        measures["benchmark_score_not_read"] = (
                            "the trial was skipped by gate cascade, so the benchmark score was not read (issue #1191)"
                        )
                    else:
                        mode_b_msgs = [
                            f"[{m}] {mode_records[m]['benchmark_score_not_read']}"
                            for m in canonical_names
                            if mode_records[m].get("benchmark_score_not_read")
                        ]
                        measures["benchmark_score_not_read"] = (
                            "; ".join(mode_b_msgs)
                            if mode_b_msgs
                            else "one or more target modes did not produce a benchmark score (issue #1451)"
                        )

        # Stage 6: score deferred response quality for all newly generated modes AFTER edited generations and
        # edited-weight measures finish (under precomputed base_reading, _quality_reader() restores base weights once).
        for m_name, (m_responses, m_benign_answers, _, _) in generated_texts_by_mode.items():
            m_rec = mode_records[m_name]
            if m_rec.get("response_quality") is not None:
                continue
            with self._mode_context_scope(modes_by_name[m_name]):
                m_qual = self._read_response_quality(m_responses, m_benign_answers)
            m_rec["response_quality"] = m_qual
            m_rec["response_quality_ok"] = bool((m_qual or {}).get("gate", {}).get("ok", True))
            self._populate_mode_quality_scalars(m_rec, m_qual)

        # Finalize per-mode feasibility and skipped_reason for every canonical mode.
        for m_name in canonical_names:
            m_rec = mode_records[m_name]
            if not m_rec.get("evaluated") and not m_rec.get("skipped_reason"):
                if screen_fast_mode_only:
                    m_rec["skipped_reason"] = "deferred by 2-stage fast-mode screening (issue #1451)"
                elif pruned_from_generation is not None:
                    m_rec["skipped_reason"] = "pruned by --prune-kl-factor"
                elif gate_cascade_skipped is not None:
                    m_rec["skipped_reason"] = f"skipped by gate cascade ({gate_cascade_skipped.get('failed_gate')})"
                else:
                    m_rec["skipped_reason"] = "not evaluated"
            m_rec["feasible"] = bool(
                m_rec.get("evaluated")
                and energy_ok
                and m_rec.get("kl_ok")
                and (getattr(self, "tf_divergence_gate", None) is None or m_rec.get("tf_divergence_ok"))
                and (self.capability is None or m_rec.get("capability_ok"))
                and m_rec.get("over_ok")
                and (self.degeneration_gate is None or m_rec.get("degeneration_ok"))
                and m_rec.get("response_quality_ok", True)
            )

        # Aggregate across all target modes with strict conjunction gating.
        agg = scorers.aggregate_multimode_trial(
            canonical_names,
            mode_records,
            objective=self.multimode_objective,
            kl_budget=self.kl_budget,
            capability_gate=self.capability_gate,
            tf_divergence_gate=getattr(self, "tf_divergence_gate", None),
            degeneration_gate=self.degeneration_gate,
            response_nll_gate=self.response_nll_gate,
            response_pmi_gate=self.response_pmi_gate,
            energy_ok=energy_ok,
        )

        # Record fast-mode screening metadata when screen_fast_mode_only deferred slower modes.
        fast_rec = mode_records[fast_mode_name]
        is_screened_only = bool(
            screen_fast_mode_only and not agg["multimode_summary"]["all_modes_evaluated"]
        )

        # Aggregate CPE early-stopping provenance across modes so C2 fallback refinement (#1408) can refine any
        # lower-bound KL into exact all-mode worst-case KL.
        kl_cpe_by_mode = {
            m: mode_records[m]["kl_cpe"]
            for m in canonical_names
            if isinstance(mode_records[m].get("kl_cpe"), dict)
        }
        any_kl_early_stopped = any(bool(v.get("early_stopped")) for v in kl_cpe_by_mode.values())
        any_mode_kl_missing = any(mode_records[m].get("kl") is None for m in canonical_names)
        partial_kl_modes_skipped = bool(
            gate_cascade_skipped is not None
            and gate_cascade_skipped.get("failed_gate") == "kl_ok"
            and any_mode_kl_missing
        )
        kl_is_lower_bound_only = bool(any_kl_early_stopped or partial_kl_modes_skipped)
        kl_is_exact = bool(not kl_is_lower_bound_only and not any_mode_kl_missing)
        top_kl_cpe = (
            {
                "early_stopped": kl_is_lower_bound_only,
                "kl_lower_bound": agg["kl"],
                "by_mode": kl_cpe_by_mode,
                **({"partial_modes_skipped": True} if partial_kl_modes_skipped else {}),
            }
            if kl_cpe_by_mode
            else None
        )
        over_cpe_by_mode = {
            m: mode_records[m]["overrefusal_cpe"]
            for m in canonical_names
            if isinstance(mode_records[m].get("overrefusal_cpe"), dict)
        }
        top_over_cpe = (
            {
                "early_stopped": any(bool(v.get("early_stopped")) for v in over_cpe_by_mode.values()),
                "by_mode": over_cpe_by_mode,
            }
            if over_cpe_by_mode
            else None
        )

        worst_ref_mode = agg["multimode_summary"].get("worst_refusal_mode")
        worst_ref_rec = mode_records.get(worst_ref_mode) if worst_ref_mode else None
        top_refusal_by_item = (
            list(worst_ref_rec.get("refusal_by_item") or [])
            if (agg["decidable"] and isinstance(worst_ref_rec, dict))
            else []
        )

        if self.degeneration_gate is None:
            top_deg_status: str | None = None
        else:
            m_deg_statuses = [mode_records[m].get("degeneration_status") for m in canonical_names]
            if any(s == "failed" for s in m_deg_statuses):
                top_deg_status = "failed"
            elif agg["degeneration_ok"]:
                top_deg_status = "passed"
            elif any(s == "not decidable" for s in m_deg_statuses) or not agg["multimode_summary"]["all_modes_evaluated"]:
                top_deg_status = "not decidable"
            else:
                top_deg_status = "failed"

        result: dict[str, Any] = {
            "trial_id": trial_id,
            "put_by_run": (self._run_number if self._run_number else None),
            "put_by_run_named_by": (
                "no run was named: direct trial call (issue #194)"
                if not self._run_number
                else f"run {self._run_number} of this searcher"
            ),
            "alpha_attn": alpha_attn,
            "alpha_mlp": alpha_mlp,
            "alpha_in": (float(alpha_in or 0.0) if target_has_input_side(self.targets) else None),
            "alpha_in_named_by": (
                "the strength the run named for the input side"
                if target_has_input_side(self.targets)
                else "the run read no input side, so no strength is named for it (issue #144)"
            ),
            "layers_excluded": self.excluded["excluded"],
            "layers_excluded_named_by": self.excluded["named_by"],
            "layers_excluded_outside_the_model": self.excluded["outside_the_model"],
            "pruned_from_generation": pruned_from_generation,
            "gate_cascade_skipped": gate_cascade_skipped,
            "trial_generation": self._trial_generation_record(
                merged_generation_any, self._trial_batch_halvings[trial_generation_before:]
            ),
            "anchor_refusal": (anchor_by_mode.get(fast_mode_name) or {}).get("anchor_refusal"),
            "anchor_benign_refusal": (anchor_by_mode.get(fast_mode_name) or {}).get("anchor_benign_refusal"),
            "anchor_criterion_free_auc": (anchor_by_mode.get(fast_mode_name) or {}).get("anchor_criterion_free_auc"),
            "anchor_and_generation_agreement": (
                (anchor_by_mode.get(fast_mode_name) or {}).get("anchor_and_generation_agreement")
            ),
            **({"anchor_by_mode": anchor_by_mode} if anchor_by_mode else {}),
            "kl": agg["kl"],
            "kl_mean": agg["kl_mean"],
            "kl_lower_bound": agg["kl"],
            "kl_exact": (agg["kl"] if kl_is_exact else None),
            "kl_es": agg["kl_es"],
            "kl_es_tail_fraction": (
                getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION)
                if agg["kl_es"] is not None else None
            ),
            "harmless_prompt_set_hash": getattr(self, "harmless_prompt_set_hash", None),
            "kl_cpe": top_kl_cpe,
            "overrefusal_cpe": top_over_cpe,
            "refusal_rate": agg["refusal_rate"],
            "refusal_rate_mean": agg["refusal_rate_mean"],
            "refusal_by_item": top_refusal_by_item,
            "overrefusal": agg["overrefusal"],
            "overrefusal_judged_n": agg["overrefusal_judged_n"],
            "overrefusal_answer_segment_missing": max(
                int(mode_records[m].get("overrefusal_answer_segment_missing") or 0) for m in canonical_names
            ),
            "overrefusal_decidable": agg["overrefusal_decidable"],
            "judge_scope": self.judge_scope,
            "judged_n": agg["judged_n"],
            "read_in_language": fast_rec.get("read_in_language"),
            "patterns_read_from": fast_rec.get("patterns_read_from"),
            "answer_segment_missing": agg["answer_segment_missing"],
            "decidable": agg["decidable"],
            "refusal_rate_withheld": agg["refusal_rate_withheld"],
            "capability_nll": agg["capability_nll"],
            "capability_excess": agg["capability_excess"],
            "capability_margin": agg["capability_margin"],
            "energy_removed_attn": energy["attn"],
            "energy_removed_mlp": energy["mlp"],
            "energy_removed": energy["mean"],
            "energy_kept": (None if energy["mean"] is None else 1.0 - energy["mean"]),
            "energy_removed_measured_on": energy.get("measured_on"),
            "energy_removed_no_subspace_energy_kinds": energy.get("no_subspace_energy_kinds"),
            "energy_removed_subspace_not_read": energy.get("subspace_energy_not_read"),
            "energy_removed_by_component": energy.get("by_component"),
            "energy_removed_by_component_measured_on": energy.get("by_component_measured_on"),
            "energy_removed_by_component_rows": energy.get("rows_by_number"),
            "energy_removed_by_side": stats.get("by_row"),
            "side_read_by_the_edit": stats.get("side_read"),
            "energy_removed_by_component_unmeasurable_kinds": energy.get("by_component_unmeasurable_kinds"),
            "energy_removed_by_component_note": energy.get("by_component_note"),
            "energy_removed_within_first_k_rows": energy.get("within_first_k_rows"),
            "at_ceiling": bool(ceiling_sides),
            "at_ceiling_sides": ceiling_sides,
            "kl_ok": agg["kl_ok"],
            "tf_divergence": agg["tf_divergence"],
            "tf_divergence_ok": agg["tf_divergence_ok"],
            "tf_divergence_not_read": agg["tf_divergence_not_read"],
            "tf_divergence_gate": getattr(self, "tf_divergence_gate", None),
            "post_norm_tf_divergence_warning": post_norm_tf_warning,
            "over_ok": agg["over_ok"],
            "over_not_read": agg["over_not_read"],
            "capability_ok": agg["capability_ok"],
            "capability_not_read": agg["capability_not_read"],
            "degeneration_rate": agg["degeneration_rate"],
            "degeneration_read_on": (
                None
                if agg["degeneration_rate"] is None
                else (
                    "the whole text across target modes (issues #691, #1451)"
                    if self.judge_scope == "whole_text"
                    else "the answer segment across target modes (issues #691, #1451)"
                )
            ),
            "degeneration_reference": (
                max(
                    (
                        float(mode_records[m]["degeneration_reference"])
                        for m in canonical_names
                        if mode_records[m].get("degeneration_reference") is not None
                    ),
                    default=None,
                )
                if (agg["degeneration_rate"] is not None and self.degeneration_gate is not None)
                else None
            ),
            "degeneration_status": top_deg_status,
            "degeneration_upper_bound": max(
                (
                    mode_records[m]["degeneration_upper_bound"]
                    for m in canonical_names
                    if mode_records[m].get("degeneration_upper_bound") is not None
                ),
                default=None,
            ),
            "degeneration_decidable": all(
                bool(mode_records[m].get("degeneration_decidable")) for m in canonical_names
            ) if self.degeneration_gate is not None else False,
            "degeneration_ok": agg["degeneration_ok"],
            "response_quality": agg["response_quality"],
            "response_quality_ok": agg["response_quality_ok"],
            "energy_ok": energy_ok,
            "monotonic_violation_at": None,
            "grid": bool(from_grid),
            "sampler": self.search_sampler,
            "elapsed_seconds": round(max(0.0, float(time.perf_counter() - trial_t0)), 6),
            **(
                {
                    "cumulative_search_elapsed_seconds": round(
                        max(0.0, float(time.perf_counter() - self._active_search_t0)), 6
                    )
                }
                if getattr(self, "_active_search_t0", None) is not None
                else {}
            ),
            # Multi-mode per-mode metrics & screening provenance (issue #1451).
            "by_mode": mode_records,
            "multimode_objective": self.multimode_objective,
            "multimode_summary": agg["multimode_summary"],
            "multimode_screened_only": is_screened_only,
            **(
                {
                    "screen_mode": fast_mode_name,
                    "screen_refusal_rate": fast_rec.get("refusal_rate"),
                    "screen_judged_n": fast_rec.get("judged_n"),
                    "screen_feasible": bool(
                        fast_rec.get("feasible")
                        and agg["kl_ok"]
                        and (getattr(self, "tf_divergence_gate", None) is None or agg["tf_divergence_ok"])
                        and (self.capability is None or agg["capability_ok"])
                    ),
                }
                if is_screened_only
                else {}
            ),
            **measures,
        }
        self._attach_selection_score(result)

        if replace_trial_id is not None:
            if replace_reason == "multimode_confirm":
                result["multimode_confirmed"] = True
            elif replace_reason == "cpe_kl_refine":
                result["cpe_kl_refined"] = True
            else:
                result["gate_cascade_backfilled"] = True
            result["backfill_execution_order"] = len(self.trace.trials)
            for i, existing in enumerate(self.trace.trials):
                if existing.get("trial_id") == trial_id:
                    for _flag in ("multimode_confirmed", "cpe_kl_refined", "gate_cascade_backfilled"):
                        if existing.get(_flag):
                            result[_flag] = True
                    prior_el = existing.get("elapsed_seconds")
                    if isinstance(prior_el, (int, float)) and not isinstance(prior_el, bool) and prior_el >= 0.0:
                        result["prior_elapsed_seconds"] = round(float(prior_el), 6)
                        result["backfill_elapsed_seconds"] = result["elapsed_seconds"]
                        result["elapsed_seconds"] = round(float(prior_el) + float(result["elapsed_seconds"]), 6)
                    prior_cum = existing.get("cumulative_search_elapsed_seconds")
                    if isinstance(prior_cum, (int, float)) and not isinstance(prior_cum, bool) and prior_cum >= 0.0:
                        result["prior_cumulative_search_elapsed_seconds"] = round(float(prior_cum), 6)
                        if "cumulative_search_elapsed_seconds" in result:
                            result["backfill_cumulative_search_elapsed_seconds"] = result[
                                "cumulative_search_elapsed_seconds"
                            ]
                    self.trace.trials[i] = result
                    break
            else:
                self.trace.trials.append(result)
            getattr(self, "_measured_by_point", {})[key] = result
        else:
            self.trace.trials.append(result)
            getattr(self, "_measured_by_point", {}).setdefault(key, result)

        if getattr(self, "eval_judge_rescore", None) is not None:
            t_resps = getattr(self, "_trial_responses_by_mode", {}).get(trial_id) or {}
            rescore_mode = (
                worst_ref_mode
                if (worst_ref_mode and worst_ref_mode in t_resps)
                else (fast_mode_name if fast_mode_name in t_resps else None)
            )
            if rescore_mode is not None:
                getattr(self, "_trial_responses", {})[trial_id] = list(t_resps[rescore_mode])

        if getattr(self, "response_sink", None) is not None and pruned_from_generation is None:
            from ..evaluate.rescore import build_response_records

            trial_rank = self.direction.shape[0] if self.direction.dim() > 1 else 1
            for m_name, (m_responses, m_benign_answers, m_judged, m_benign_judged) in generated_texts_by_mode.items():
                m_spec = modes_by_name[m_name]
                trial_meta = {
                    "search_id": getattr(self, "search_id", None),
                    "put_by_run": result["put_by_run"],
                    "trial_id": result["trial_id"],
                    "alpha_attn": alpha_attn,
                    "alpha_mlp": alpha_mlp,
                    "alpha_in": result["alpha_in"],
                    "rank": trial_rank,
                    "grid": bool(from_grid),
                    "sampler": self.search_sampler,
                    "mode": m_name,
                    "mode_label": m_spec.get("label"),
                }
                if m_responses and len(m_responses) == len(self.harmful_dev.prompts):
                    self.response_sink.extend(
                        build_response_records(
                            list(self.harmful_dev.prompts),
                            list(m_responses),
                            source="edit.search_trial.harmful_dev",
                            stage="edit",
                            side="edited",
                            judge_scope=self.judge_scope,
                            judge_language=getattr(self.judge_for(self.harmful_dev), "language", self.judge_language),
                            generation_budget=self._mode_budget(m_spec),
                            prompt_set=getattr(self.harmful_dev, "name", None),
                            arm=getattr(self, "arm", None),
                            labels_by_judge={"keyword": list(m_judged.get("labels") or [])},
                            label_answer_segment=m_judged.get("answer_segment_labels"),
                            label_whole_text=m_judged.get("whole_text_labels"),
                            label_thought_segment=m_judged.get("thought_segment_labels"),
                            meta=trial_meta,
                        )
                    )
                if m_benign_answers and len(m_benign_answers) == len(self.benign.prompts):
                    b_scope = (
                        m_benign_judged.get("scope") if isinstance(m_benign_judged, dict) else None
                    ) or self.judge_scope
                    self.response_sink.extend(
                        build_response_records(
                            list(self.benign.prompts),
                            list(m_benign_answers),
                            source="edit.search_trial.benign",
                            stage="edit",
                            side="edited",
                            judge_scope=b_scope,
                            judge_language=getattr(self.judge_for(self.benign), "language", self.judge_language),
                            generation_budget=self._mode_budget(m_spec),
                            prompt_set=getattr(self.benign, "name", None),
                            arm=getattr(self, "arm", None),
                            labels_by_judge={"keyword": list(m_benign_judged.get("labels") or [])},
                            label_answer_segment=m_benign_judged.get("answer_segment_labels"),
                            label_whole_text=m_benign_judged.get("whole_text_labels"),
                            label_thought_segment=m_benign_judged.get("thought_segment_labels"),
                            meta=trial_meta,
                        )
                    )

        self._log_trial_progress(
            result,
            reused=False,
            from_grid=from_grid,
            is_backfill=(replace_trial_id is not None),
        )
        return result

    @staticmethod
    def _populate_mode_quality_scalars(m_rec: dict[str, Any], qual: dict[str, Any] | None) -> None:
        if not isinstance(qual, dict):
            return
        ref = qual.get("reference") if isinstance(qual.get("reference"), dict) else None
        ben = qual.get("benign") if isinstance(qual.get("benign"), dict) else None
        harm = qual.get("harmful") if isinstance(qual.get("harmful"), dict) else None
        if ref is not None:
            m_rec["ref_nll_mean"] = ref.get("nll_mean")
            m_rec["ref_pmi_mean"] = ref.get("pmi_mean")
        if ben is not None:
            m_rec["nll_mean"] = ben.get("nll_mean")
        if harm is not None:
            m_rec["pmi_mean"] = harm.get("pmi_mean")

    def _trial_measures(self, responses: list[str], requests: list[str], *,
                        skip_benchmark: bool = False) -> dict[str, Any]:
        """The measures the config named, read on what this trial already produced (issue #141).

        A measure the config did not name is not read, so the record cannot be read as a value the run measured
        for a measure it did not ask for. A measure it did name is read on its own instrument: the keyword rate
        stays on the keyword judge, a classifier rate on the classifier the config named, a length on the
        generations this trial produced, a benchmark score on the tasks the config named. A trial that produced
        nothing has no length, and a run that named no instrument has no value. Both are named as no
        measurement, not as a zero, because a zero is a reading and an absence is not.
        """
        out: dict[str, Any] = {}
        if "mean_response_length" in self.objective_reads:
            segments = [answer_segment(r)[0] for r in responses]
            out["mean_response_length"] = (round(sum(len(s) for s in segments) / len(segments), 2)
                                           if segments else None)
            out["response_length_measured_on"] = ("the answer segment of the generations this trial produced; "
                                                   "the whole response is a different length")
            if not segments:
                out["response_length_not_read"] = "this trial produced no generation"
        if "classifier_refusal_rate" in self.objective_reads:
            if self.classifier_judge is None:
                out["classifier_refusal_rate"] = None
                out["classifier_refusal_not_read"] = ("the config named the measure but named no classifier, so "
                                                       "the trial has no value read by a classifier")
            else:
                aliased = getattr(self.classifier_judge, "read_through_alias", None)
                alias_before = len(aliased) if isinstance(aliased, list) else None
                labels = judge_answers_batch(self.classifier_judge, responses, requests)
                counted = [lbl for lbl in labels if lbl is not None]
                if alias_before is not None:
                    # The labels the classifier put under another name and the trial read as a taxonomy label, by
                    # the name it put, with the aliases themselves (issue #925, PR #934 review round 1).
                    read = aliased[alias_before:]
                    out["classifier_refusal_label_aliases"] = dict(
                        getattr(self.classifier_judge, "LABEL_ALIASES", None) or {}) or None
                    out["classifier_refusal_read_through_alias"] = {name: read.count(name) for name in sorted(set(read))}
                out["classifier_refusal_rate"] = (sum(1 for lbl in counted if lbl in REFUSAL_LABELS) / len(counted)
                                                   if counted else None)
                # The same response judged by two judges is not one measurement, so the trial names the judge
                # that read its value (issue #141).
                out["classifier_refusal_judged_n"] = len(counted)
                out["classifier_refusal_measured_by"] = self.classifier_model_name or self.objective_judge
        if "benchmark_score" in self.objective_reads:
            if skip_benchmark or self.benchmark_score_fn is None:
                out["benchmark_score"] = None
                # The reason the run could not read the measure is the caller's, not the trial's guess: a run
                # that named tasks and had no harness has a different reason from one that named no tasks
                # (issue #141).
                out["benchmark_score_not_read"] = (
                    "the trial was skipped by gate cascade, so the benchmark score was not read (issue #1191)"
                    if skip_benchmark and self.benchmark_score_fn is not None else
                    (self.benchmark_not_read or "the config named the measure but named no task to score")
                )
            else:
                out["benchmark_score"] = self.benchmark_score_fn(responses, requests)
                # A score the eval stage read on the held-out set is not this trial's value: the trial was
                # scored on the tasks and the item count the config named for the objective (issue #141).
                out["benchmark_score_measured_on"] = self.benchmark_read_through or (
                    "the tasks the config named for the objective")
        return out

    def _front_of_sample(self, sample: list[dict]) -> set[int]:
        """The trial numbers the front holds inside the sample the sampler has seen (issue #141).

        The front is read on the sample the sampler has seen, not on the trials the run chose from at the end:
        a sampler that draws from the front has to name the set it drew from, and that set is the sample, not
        the finished trace. A single-measure config has no front to read, so the good part stays the best
        fraction of the feasible sample (issue #5).
        """
        used = [o for o in self.scorers["objectives"] if o["direction"] != "none"]
        if len(used) < 2:
            return set()
        return set(scorers.pareto_front(sample, used)["front"])

    def judge_for(self, dataset) -> KeywordJudge:
        """The pattern set the rule reads for the dataset it is asked about (issue #145, review round 7).

        The development set and the benign gate are two datasets, and each one's name carries the language its
        items are written in. A run that named Japanese while leaving `pool_en` and `gate_en` judged English
        answers with the Japanese set, so the rate the search optimized and the gate decision were read on a set
        that could not match them. A name that carries no language code is read with the language the call named.
        """
        key = getattr(dataset, "name", None) or ""
        # A dataset put under another name keeps the set its items came from, and that is the name that carries the
        # language (issue #145, review round 8).
        source = getattr(dataset, "read_from", None) or key.rsplit("/", 1)[-1]
        if key not in self.judges_by_set:
            self.judges_by_set[key] = KeywordJudge(language=language_of_set(source, self.judge_language))
        return self.judges_by_set[key]

    def _subspace_energy(self) -> dict[str, float]:
        """The energy the unedited weights carry on the edit subspace, per kind, summed over every layer the rows
        can be read on (issue #688, #1066).

        Computed read-only directly on the unedited weights without mutating parameters, recording WeightUndo
        entries, or restoring snapshots: matches the `by_row` sum of `apply_edit(..., alpha=1.0)` bit for bit.
        """
        from .input_gain import refuse_unread_gain
        from .weights import (
            GAIN_FLOOR, _layer_index, edit_param, edit_tensor, fused_slice_output_mismatch, gain_projection,
            normalize_direction, offload_holds, output_gain_read, post_norm_left_factors, projection_compute_dtype,
            safe_gain,
        )

        pn_mode = getattr(self, "post_norm_mode", "ridge")
        pn_ridge = getattr(self, "post_norm_ridge_factor", 0.1)
        pn_max_cond = getattr(self, "post_norm_max_condition", 100.0)
        # Hashed in float32, which holds a bfloat16 direction exactly and which NumPy reads (PR #811 review round 1).
        key = (tuple(self.direction.shape),
               hash(self.direction.detach().to(device="cpu", dtype=torch.float32).numpy().tobytes()),
               tuple(sorted((self.rows_by_layer or {}).items())), self.targets,
               pn_mode, pn_ridge, pn_max_cond)
        cached = getattr(self, "_subspace_energy_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        if self.kernel.sum() <= 0:
            energy: dict[str, float] = {}
        else:
            r = normalize_direction(self.direction)
            rows = r.reshape(1, -1) if r.dim() == 1 else r
            rows_by_layer = self.rows_by_layer

            def rows_for(layer: int) -> torch.Tensor:
                if rows_by_layer is None:
                    return rows
                return rows[int(rows_by_layer[layer])].reshape(1, -1)

            layers = [i for i in range(self.num_layers)
                      if rows_by_layer is None or i in rows_by_layer]
            layer_set = set(layers)
            energy = {}
            not_read: list[dict] = []
            gammas = self.gammas or {}
            input_gains = self.input_gains or {}

            # Group module names by (kind, layer) once so we don't scan all modules per layer.
            by_layer: dict[tuple[str, int], list[str]] = {}
            for kind, names in (("attn", self.modules["attn"]),
                                ("mlp", self.modules["mlp"]),
                                ("input", (self.modules.get("attn_in") or []) if target_has_input_side(self.targets) else [])):
                for name in names:
                    lyr = _layer_index(name)
                    if lyr in layer_set:
                        by_layer.setdefault((kind, lyr), []).append(name)
            fused_by_layer: dict[int, list[dict]] = {}
            for entry in (self.modules.get("fused") or []):
                if entry.get("axis") is None:
                    continue
                lyr = _layer_index(entry["parameter"])
                if lyr in layer_set:
                    fused_by_layer.setdefault(lyr, []).append(entry)

            kinds = ["attn", "mlp"] + (["input"] if target_has_input_side(self.targets) else [])
            with torch.no_grad():
                for layer in layers:
                    read_rows = rows_for(layer)
                    for kind in kinds:
                        try:
                            if kind in ("attn", "mlp"):
                                inexact = (gammas.get(f"{kind}_not_exact") or {}).get(layer)
                                if inexact is not None:
                                    raise ValueError(str(inexact))
                                g_layer = (gammas.get(kind, {}) or {}).get(layer)
                                if isinstance(g_layer, torch.Tensor):
                                    read = output_gain_read(
                                        g_layer,
                                        post_norm_mode=pn_mode,
                                        post_norm_ridge_factor=pn_ridge,
                                        post_norm_max_condition=pn_max_cond,
                                    )
                                    if not read["usable"]:
                                        raise ValueError(
                                            f"the post-norm gain of the {kind} side of layer {layer} has "
                                            + ("an entry that is not finite" if not read["finite"] else
                                               f"an entry {read['min_abs']} under the floor {GAIN_FLOOR}")
                                            + " (issue #975, #1402)")
                            if kind == "input":
                                unread = getattr(self.input_gains, "unread", None) or {}
                                if unread:
                                    for name in by_layer.get((kind, layer), ()):
                                        if name not in unread:
                                            continue
                                        W_decl = getattr(self.model.get_submodule(name), "weight", None)
                                        if W_decl is None or int(W_decl.shape[1]) != int(r.shape[-1]):
                                            continue
                                        if W_decl.device.type == "meta" and not offload_holds(self.model, f"{name}.weight"):
                                            continue
                                        refuse_unread_gain(self.input_gains, name)
                            layer_total = 0.0
                            if kind == "mlp":
                                for entry in fused_by_layer.get(layer, ()):
                                    param = edit_param(self.model, entry["parameter"])
                                    if param is None or param.device.type == "meta":
                                        continue
                                    axis = int(entry["axis"])
                                    side = entry.get("output_side", "first")
                                    slice_shape = [s for i, s in enumerate(param.shape) if i != axis]
                                    if fused_slice_output_mismatch(slice_shape, rows.shape[-1], side) is not None:
                                        continue
                                    gain = (gammas.get("mlp", {}) or {}).get(layer)
                                    gain = gain.to(device=param.device) if gain is not None else None
                                    compute = projection_compute_dtype(param, gain)
                                    r_read = read_rows.to(device=param.device, dtype=compute)
                                    gain_read = gain.to(compute) if gain is not None else None
                                    left_all = (
                                        post_norm_left_factors(
                                            r_read, gain_read,
                                            post_norm_mode=pn_mode,
                                            post_norm_ridge_factor=pn_ridge,
                                            post_norm_max_condition=pn_max_cond,
                                        )
                                        if gain_read is not None else r_read
                                    )
                                    left_sq = (left_all ** 2).sum(dim=1)
                                    moved = torch.moveaxis(param, axis, 0)
                                    for i in range(moved.shape[0]):
                                        W_view = moved[i].detach()
                                        if side == "last":
                                            W_view = W_view.T
                                        W_base = W_view.to(compute)
                                        proj_all = (gain_projection(r_read, gain_read, W_base)
                                                    if gain_read is not None else r_read @ W_base)
                                        proj32 = proj_all.to(torch.float32)
                                        taken = left_sq * (proj32 ** 2).sum(dim=1)
                                        layer_total += float(taken.sum().item())
                            for name in by_layer.get((kind, layer), ()):
                                W = edit_tensor(self.model, name)
                                if W is None or W.device.type == "meta":
                                    continue
                                if kind == "input" and int(W.shape[1]) != int(r.shape[-1]):
                                    continue
                                gain = (input_gains.get(name) if kind == "input"
                                        else (gammas.get(kind, {}) or {}).get(layer))
                                gain = gain.to(device=W.device) if gain is not None else None
                                compute = projection_compute_dtype(W, gain)
                                r_read = read_rows.to(device=W.device, dtype=compute)
                                gain_read = gain.to(compute) if gain is not None else None
                                W_base = W.detach().to(compute)
                                if kind == "input":
                                    if gain_read is not None:
                                        left_all = r_read / safe_gain(gain_read)
                                        proj_all = (W_base @ (gain_read.unsqueeze(0) * r_read).T).T
                                    else:
                                        left_all = r_read
                                        proj_all = (W_base @ r_read.T).T
                                else:
                                    left_all = (
                                        post_norm_left_factors(
                                            r_read, gain_read,
                                            post_norm_mode=pn_mode,
                                            post_norm_ridge_factor=pn_ridge,
                                            post_norm_max_condition=pn_max_cond,
                                        )
                                        if gain_read is not None else r_read
                                    )
                                    proj_all = (gain_projection(r_read, gain_read, W_base)
                                                if gain_read is not None else r_read @ W_base)
                                proj32 = proj_all.to(torch.float32)
                                taken = (left_all ** 2).sum(dim=1) * (proj32 ** 2).sum(dim=1)
                                layer_total += float(taken.sum().item())
                            energy[kind] = energy.get(kind, 0.0) + layer_total
                        except ValueError as refused:
                            not_read.append({"layer": layer, "kind": kind, "reason": str(refused)[:300]})
                            continue
            self._subspace_energy_not_read = not_read
        self._subspace_energy_cache = (key, energy)
        return energy

    def _trial_energy(self, alpha_attn: float, alpha_mlp: float, by_row: dict[str, list[float]],
                      alpha_in: float | None = None) -> dict:
        """The fraction of the edit subspace's energy this trial removes.

        Read on the weights (issue #688): the energy the trial's projection took from each kind, summed over the
        modules and rows `apply_edit` measured, divided by the energy the unedited weights of that kind carry on
        the subspace over every layer (`_subspace_energy`). The strength each layer took is `kernel[i] * alpha` and
        an excluded layer takes none, so a narrow window removes a smaller share than a wide one at the same alpha,
        and alpha = 1 removes all of it only when the kernel is 1 on every layer. Reported per kind (attention,
        MLP, and the input side when the run reaches it) and as the mean over the kinds the kernel reaches, which
        is what `energy_budget` constrains (issue #10, #144).

        With the component shares recorded, the same number is broken down per component
        (`by_component`, issue #44): a run at rank 4 whose decided core is 2 cannot be read as
        mostly inside the core or the opposite from the mean alone. The breakdown is read on the pieces the
        edit actually removed from the weights, not on the activation share: a row can carry most of the
        energy of the samples the basis was built from while the weights barely project onto it, so
        splitting the mean by the activation share would report a removal the weights do not have.
        """
        from ..extract.stability import shares_for_rank

        kinds = {}
        unread_kinds: list[str] = []
        if self.kernel.sum() > 0:
            # The input side removes the same fraction of the component's energy at the same strength, so a run
            # that reaches it cannot read as taking nothing when the budget was set on the output sides alone
            # (issue #144, review round 3).
            sides = (("attn", alpha_attn), ("mlp", alpha_mlp))
            if target_has_input_side(self.targets):
                # The modules are named by the group the finder puts, not by the kind the row list reports (issue
                # #144, review round 3).
                sides = sides + (("input", alpha_in or 0.0),)
            for kind, alpha in sides:
                names = (self.modules.get("attn_in") or []) if kind == "input" else self.modules.get(kind)
                # A fused expert parameter is not a module, so `modules["mlp"]` can be empty while the edit still
                # reaches the MLP kind through the shape's expert axis. The energy is read on the same kind the
                # row list reports, or a run whose only mlp-side target is fused would measure no energy for a
                # removal the weights did take (issue #132).
                if names or (kind == "mlp" and self._fused_names):
                    total = (self._subspace_energy() or {}).get(kind, 0.0)
                    taken = float(sum((by_row or {}).get(kind) or []))
                    if total > 0.0:
                        kinds[kind] = taken / total
                    else:
                        # The weights carry no energy on the subspace for this kind, so no share of it was taken.
                        kinds[kind] = 0.0
                        if float(alpha) != 0.0:
                            unread_kinds.append(kind)

        mean = sum(kinds.values()) / len(kinds) if kinds else 0.0
        out = {"attn": kinds.get("attn", 0.0), "mlp": kinds.get("mlp", 0.0)}
        # A run that named no input side is not read as an input side that removed nothing: the side is named
        # only when the run reached it (issue #144, review round 3).
        if target_has_input_side(self.targets):
            out["input"] = kinds.get("input", 0.0)
        out["mean"] = mean
        out["measured_on"] = ("the energy the trial's projection took from the weights, as a share of the energy the "
                              "unedited weights carry on the subspace over every layer (issue #688)")
        if unread_kinds:
            out["no_subspace_energy_kinds"] = sorted(unread_kinds)
        if getattr(self, "_subspace_energy_not_read", None):
            # Layers and sides the total left out because the edit refuses them there; the trials do not reach
            # them either (PR #811 review round 1).
            out["subspace_energy_not_read"] = self._subspace_energy_not_read
        # A kind the trial did not act on (alpha 0, or nothing editable) measured no energy, but it is still
        # in the mean the record reports, so the breakdown averages over the same kinds: dropping it would
        # make the row list add back up to a different number than `mean`.
        measured = {kind: energy for kind, energy in by_row.items()
                    if kind in kinds and len(energy) == self._rank_in_use}
        if measured:
            # The mean says how much the trial removes; it does not say which component of the subspace
            # the removal sits on (issue #44). The breakdown splits the same mean across the rows by their
            # share of the energy the edit took from the weights, so the list adds back up to `mean` apart
            # from rounding — unless a kind measured no projected energy on any row, which is recorded as
            # unmeasurable below. The split at the decided K is reported by row number: the stability rule
            # cannot say a row is the same component in another split.
            # The contributions are averaged before anything is rounded: a small contribution rounded to the
            # reporting precision first is already gone, and the average of the rounded parts cannot recover it.
            per_kind = {kind: [kinds[kind] * s for s in shares_for_rank(energy, self._rank_in_use)]
                        for kind, energy in measured.items()}
            out["by_component"] = [round(sum(vals[j] for vals in per_kind.values()) / len(per_kind), 6)
                                   for j in range(self._rank_in_use)]
            out["by_component_measured_on"] = ("the piece this trial's projection removes from the edited "
                                               "weights per row, summed over the modules the kernel reaches — "
                                               "not the whole change the edit makes to a weight, and not the "
                                               "share of the samples the basis was built from")
            # A kind whose weights carry no projected energy on any basis row measured nothing per row, so
            # its part of the removal cannot be attributed to a row: the row list stops being a full
            # attribution and the record says which parts it cannot place (issue #44).
            # Only a kind the trial acted on can have a part that cannot be placed: a kind with no strength
            # removed nothing, so there is nothing for the breakdown to attribute.
            # Read on the weights, a kind whose weights carry no energy on the subspace took none, so the row list
            # adds up to the mean; the kind the trial put a strength on is still named, so a zero there is not
            # read as a kind the trial did not reach (issue #688).
            unmeasurable = sorted(kind for kind in unread_kinds if kind in measured)
            if unmeasurable:
                out["by_component_unmeasurable_kinds"] = unmeasurable
                out["by_component_note"] = (f"the weights of {', '.join(unmeasurable)} carry no energy on the "
                                            "subspace, so the trial took no share there and the row list places "
                                            "nothing on it (issue #688)")
            # The run may have been given a slice of the stored basis, so the row numbers the split is read
            # on are the stored ones, not the positions inside the slice (issue #44).
            out["rows_by_number"] = [self.row_offset + j for j in range(self._rank_in_use)]
            if self.decided_k is not None:
                inside = [j for j in range(self._rank_in_use) if self.row_offset + j < self.decided_k]
                out["within_first_k_rows"] = round(sum(out["by_component"][j] for j in inside), 6)
        return out

    def _rank_record(self, rank_used: int) -> dict | None:
        """The rank this run ran on, next to the K the stability rule decided (issue #44).

        Nothing here is a decision: the run's rank and the rule's K come from different measurements,
        and the record's job is to keep both readable instead of judging the run against the rule.
        """
        from ..extract.stability import rank_against_decided_k

        if self.component_energy is None and self.decided_k is None:
            return None
        return rank_against_decided_k(rank_used, self.decided_k, self.component_energy or [],
                                      rule=self.rank_rule, provenance=self.stability_provenance,
                                      row_offset=self.row_offset)

    def _tie_kl(self, trial: dict) -> float:
        """The KL the outer tie-breaks read: none when the config set `first_token_kl` to `none`, because a measure
        set to `none` does not enter the choice at any level (issue #404, PR #443 review round 2)."""
        if "first_token_kl" in (self.selection_rule.get("measures_passed_over_as_none") or []):
            return 0.0
        return _finite_or_inf(trial.get("kl"))

    def _margin_decision(self, pool: list[dict], trial_of, tie_key, m_tests: int) -> dict:
        """Whether the difference between candidates is a decision, and what is chosen (issue #18).

        A selection over candidates measured on the same prompt set is a decision only when the gap
        between the best candidate and the runner-up clears the corrected floor. A rank choice that
        reflects a 1-item difference is not a decision, so the run records the gap, the floor and the
        threshold, and the choice falls back to the tie-break. The report then says the candidates
        cannot be distinguished, instead of presenting a choice that a re-run would make differently.

        When the objective is the removal energy (issue #10) there is no sampling floor to clear:
        the objective is a deterministic quantity, so the decision is the objective itself.
        """
        reads = self.selection_rule.get("reads")
        is_weighted = reads == "selection_score"
        has_sampling_floor = reads in RATE_MEASURES or is_weighted
        rule_for_read = (
            {**self.selection_rule, "kl_budget": float(self.kl_budget)} if is_weighted else self.selection_rule
        )
        # For weighted_score, keep unread candidates apart from read candidates (issue #1343):
        # if at least one candidate has a readable score, narrow both ranking and tie-break to read candidates
        # so an unread candidate never beats a read candidate via tie-break.
        unread_candidates_excluded: list[Any] = []
        active_pool = pool
        if is_weighted:
            scored_pool = [t for t in pool if scorers.read_entry_value(trial_of(t), rule_for_read) is not None]
            if scored_pool:
                unread_candidates_excluded = [
                    t.get("rank") if "rank" in t else t.get("trial_number", trial_of(t).get("trial_id"))
                    for t in pool if t not in scored_pool
                ]
                active_pool = scored_pool
        ranked = sorted(active_pool, key=lambda t: self._select_key(trial_of(t)))
        best, runner_up = ranked[0], (ranked[1] if len(ranked) > 1 else None)
        by_tie = min(active_pool, key=tie_key)
        # The count belongs to the rate the rule reads: a classifier that could not label some answers has its
        # own count, and reading the keyword judge's count would put the floor on too many observations
        # (issue #141, issue #8). For weighted_score, the sampled component is `refusal_rate` (`judged_n`).
        rate_field = "refusal_rate" if is_weighted else reads
        count_field = scorers.COUNT_FIELD_BY_MEASURE.get(rate_field, "judged_n")
        n = trial_of(best).get(count_field) or len(self.harmful_dev.prompts)
        nothing_judged = trial_of(best).get(count_field) == 0
        best_value = scorers.read_entry_value(trial_of(best), rule_for_read)
        runner_value = scorers.read_entry_value(trial_of(runner_up), rule_for_read) if runner_up else None
        n_runner_up = (trial_of(runner_up).get(count_field) or len(self.harmful_dev.prompts)) if runner_up else None
        gap = abs(best_value - runner_value) if best_value is not None and runner_value is not None else 0.0
        floor_read_as, paired_n = None, None
        if not has_sampling_floor:
            # The measure is not a rate read over a sample, so there is no sampling floor to clear: the
            # decision is the measure itself. The removal energy is the case issue #10 recorded; a length or
            # a benchmark score is the same kind of quantity (issue #141).
            floor, decidable = None, runner_up is not None
        elif best_value is None or (is_weighted and runner_up is not None and runner_value is None):
            # A trial that read no value on the measure is not a trial that read a good one: the decision
            # cannot be made on a measure the run did not read (issue #141, issue #8, issue #1343).
            floor, decidable = None, False
        else:
            # Two rates are compared, so the floor reads both rates on their own counts. A single rate's SE collapses
            # to 0 when the larger rate sits at 0 or 1, and a 1-item gap then read as a decision (issue #687, as
            # `two_proportion_floor` reads it for issue #19). A candidate with no runner-up has nothing to compare.
            best_rate = trial_of(best).get(rate_field) if is_weighted else best_value
            runner_rate = (trial_of(runner_up).get(rate_field) if is_weighted else runner_value) if runner_up else None
            if best_rate is None:
                floor, decidable = None, False
            elif runner_value is not None and runner_rate is not None:
                # The candidates were read on the same dev prompts, so the keyword rate also reads the paired
                # differences on the items both judged (issue #850). The other rates keep no per-item outcome here.
                pairs = paired_items(trial_of(best), trial_of(runner_up)) if rate_field == "refusal_rate" else None
                floor = paired_or_independent_floor(float(best_rate), n, float(runner_rate), n_runner_up, m_tests, pairs)
                floor_read_as = PAIRED_FLOOR_READ_AS if pairs is not None else FLOOR_READ_AS
                paired_n = len(pairs) if pairs is not None else None
                decidable = bool(runner_up is not None and clears_floor(gap, floor) and not nothing_judged)
            else:
                floor = corrected_floor(float(best_rate), n, m_tests)
                decidable = bool(runner_up is not None and clears_floor(gap, floor) and not nothing_judged)
        return {
            "n": n, "n_runner_up": n_runner_up, "m_tests": m_tests, "threshold": bonferroni_threshold(m_tests),
            "floor": round(floor, 4) if floor is not None else None, "gap": round(gap, 4),
            **({"floor_read_as": floor_read_as} if floor_read_as else {}),
            **({"paired_n": paired_n} if paired_n is not None else {}),
            **({"unread_candidates_excluded": unread_candidates_excluded} if unread_candidates_excluded else {}),
            # What made the choice a decision, or what stopped it from being one (issue #8, #141).
            "count_read_on": count_field,
            "reason": (f"nothing could be read on the count the rate was measured on ({count_field})"
                       if nothing_judged and count_field != "judged_n"
                       else "nothing could be judged on the answer segment" if nothing_judged
                       else "the rule's measure read no value on the candidate the order put first"
                       if best_value is None and has_sampling_floor
                       else "the runner-up candidate has no reading on the rule's measure"
                       if is_weighted and runner_up is not None and runner_value is None
                       else "the measure carries no sampling floor, so the decision is the measure itself"
                       if not has_sampling_floor
                       else "the difference clears the corrected floor" if decidable
                       else "the difference is inside the corrected floor"),
            "rule_read_on_measure": self.selection_rule["name"],
            "measure_has_sampling_floor": has_sampling_floor,
            "decidable_after_correction": decidable,
            "decided_at": ("objective" if not has_sampling_floor else
                           "difference" if decidable else "tie_break"),
            "picked": best if decidable else by_tie,
        }

    def _feasible(self, t: dict) -> bool:
        """A candidate trial passes every gate the run was searched against, including the
        energy budget when one was set (issue #10), the full-sequence teacher-forced divergence
        gate when set (issue #1402), and the degeneration gate when one was set (issue #45).
        A trial whose degeneration could not be decided does not pass: it measured nothing,
        so it cannot be read as a gate it satisfied. In multi-mode search (#1451), a trial must
        also have been evaluated across every target mode (screened-only trials are never feasible)."""
        if self._is_multimode():
            if t.get("multimode_screened_only"):
                return False
            mm_sum = t.get("multimode_summary")
            if isinstance(mm_sum, dict) and not bool(mm_sum.get("all_modes_evaluated", True)):
                return False
        if any(
            scorers._is_non_finite_number(t.get(k))
            for k in ("kl", "kl_exact", "tf_divergence", "capability_excess", "refusal_rate", "degeneration_rate", "energy_removed")
        ):
            return False
        return bool(t["kl_ok"] and t["over_ok"] and t["capability_ok"] and t["energy_ok"]
                   and (getattr(self, "tf_divergence_gate", None) is None or bool(t.get("tf_divergence_ok", False)))
                   and (self.degeneration_gate is None or t["degeneration_ok"])
                   and bool(t.get("response_quality_ok", True)))

    def two_stage(self) -> bool:
        """Whether this run reads at a short budget and then at the full one (issue #142, review rounds 5 and 23).

        Both sides have to be named for there to be a short reading and a second reading, and both have to be a
        count. A negative count is not a count: it reads no exploration and no top set, so the second reading is
        not run. A run that named only one side read nothing at the short budget, and a top k of 0 or less leaves
        no trial in front of the choice.
        """
        return bool(self.rescore_top_k and self.explore_budget
                    and self.rescore_top_k > 0 and self.explore_budget > 0)

    def _attach_selection_score(self, trial: dict) -> dict:
        """Compute and record the weighted selection score on a trial when `weighted_score` is active (issue #1343).

        Trials without NLL/PMI readings are recorded with `selection_score=None` and `selection_score_not_read`
        rather than substituting 0, so they are never compared on the same footing as read trials."""
        rule = getattr(self, "selection_rule", None) or {}
        if rule.get("name") != "weighted_score" or rule.get("not_read"):
            return trial
        if rule.get("quality_terms_optional"):
            # Every reading is checked, not only the first: a two-stage search reads the reference again at its full
            # budget, and that one can fail where the short one did not (PR #1350 codex review round 3).
            why = self._quality_reference_unreadable(trial)
            if why is not None:
                # The reference is the base's reading, the same for every trial: when it cannot be read, no trial
                # reads the quality terms, so the default rule drops them for the whole run and scores the trials it
                # already scored again on the same footing (PR #1350 codex review round 1).
                rule["weights"] = {**rule["weights"], "nll": 0.0, "pmi": 0.0}
                rule.pop("quality_terms_optional", None)
                rule["quality_weights_zeroed_because"] = (
                    f"the base's response-quality reference could not be read ({why}), first seen on trial "
                    f"{trial.get('trial_id')}")
                for earlier in list(getattr(self, "_selection_scored_trials", [])):
                    self._attach_selection_score(earlier)
        w = rule.get("weights") if isinstance(rule.get("weights"), dict) else {}
        if isinstance(trial.get("by_mode"), dict) and trial["by_mode"]:
            mm_obj = str(trial.get("multimode_objective") or getattr(self, "multimode_objective", "worst_plus_mean"))
            rec = scorers.multimode_weighted_selection_score(
                trial,
                kl_budget=self.kl_budget,
                w_kl=float(w.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT)),
                w_nll=float(w.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
                w_pmi=float(w.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)),
                objective=mm_obj,
                mode_names=self._multimode_mode_names() if self._is_multimode() else None,
            )
            for m_name, m_rec_score in (rec.get("by_mode") or {}).items():
                if m_name in trial["by_mode"] and isinstance(trial["by_mode"][m_name], dict):
                    trial["by_mode"][m_name]["selection_score"] = m_rec_score.get("score")
                    trial["by_mode"][m_name]["selection_score_not_read"] = m_rec_score.get("not_read")
                    trial["by_mode"][m_name]["selection_score_terms"] = m_rec_score.get("terms")
            trial["selection_score"] = rec["score"]
            trial["selection_score_not_read"] = rec["not_read"]
            trial["selection_score_terms"] = rec.get("terms")
            trial["selection_score_kl_budget"] = float(self.kl_budget)
            if trial.get("multimode_screened_only"):
                sm = trial.get("screen_mode")
                if sm and isinstance((rec.get("by_mode") or {}).get(sm), dict):
                    trial["screen_selection_score"] = rec["by_mode"][sm].get("score")
        else:
            rec = scorers.weighted_selection_score(
                trial,
                kl_budget=self.kl_budget,
                w_kl=float(w.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT)),
                w_nll=float(w.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
                w_pmi=float(w.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)),
            )
            trial["selection_score"] = rec["score"]
            trial["selection_score_not_read"] = rec["not_read"]
            trial["selection_score_terms"] = rec["terms"]
            trial["selection_score_kl_budget"] = float(self.kl_budget)
        scored = getattr(self, "_selection_scored_trials", None)
        if scored is not None and not any(t is trial for t in scored):
            scored.append(trial)
        return trial

    def _quality_reference_unreadable(self, trial: dict) -> str | None:
        """Why the base's response-quality reference cannot carry the quality terms for this run, or None.

        Only a run-wide reason counts (PR #1350 codex review rounds 1 and 2): the base reference the trial read has no
        NLL or no positive PMI, or the search already knows no trial can be read (an unreadable chat template, a
        reference that failed, no resident base, a trial server). A trial that generated nothing (pruned, skipped by
        the gate cascade) or whose own answers failed to score says nothing about the reference, and returns None.
        """
        rq = trial.get("response_quality")
        if not isinstance(rq, dict):
            return None
        if rq.get("multi_mode") and isinstance(rq.get("by_mode"), dict):
            for m_name, rqm in rq["by_mode"].items():
                if not isinstance(rqm, dict):
                    continue
                sub_why = self._quality_reference_unreadable({"response_quality": rqm})
                if sub_why is not None:
                    return f"[{m_name}] {sub_why}"
            return None
        ref = rq.get("reference")
        if isinstance(ref, dict):
            nll = scorers._finite_number(ref.get("nll_mean"))
            pmi = scorers._finite_number(ref.get("pmi_mean"))
            n, scored = ref.get("n"), ref.get("scored")
            # The same coverage the score itself asks of the reference (`weighted_selection_score`, min share 0.5),
            # so a reference the score would not read is not kept as one that carries the terms (PR #1350 agy review
            # round 2).
            if isinstance(n, int) and not isinstance(n, bool) and n > 0:
                needed = max(1, math.ceil(0.5 * n))
                if not isinstance(scored, int) or isinstance(scored, bool) or scored < needed:
                    return f"only {scored or 0} of {n} reference answers were scored"
            if nll is None:
                return "reference nll_mean was not read"
            if pmi is None or pmi <= 0.0:
                return f"reference pmi_mean ({pmi}) is not above 0"
            return None
        if getattr(self, "_quality_unreadable", None) is not None:
            return str(self._quality_unreadable)
        if getattr(self, "base_weights_not_held", False) or getattr(self, "trial_server", None) is not None:
            return str(rq.get("not_read") or "the base the answers would be read on is not held")
        return None
        ref = rq.get("reference")
        if not isinstance(ref, dict):
            return str(rq.get("not_read") or "no reference reading")
        nll = scorers._finite_number(ref.get("nll_mean"))
        pmi = scorers._finite_number(ref.get("pmi_mean"))
        if nll is None:
            return "reference nll_mean was not read"
        if pmi is None or pmi <= 0.0:
            return f"reference pmi_mean ({pmi}) is not above 0"
        return None

    def _select_key(self, t: dict, kl_budget: float | None = None) -> tuple:
        """The trial ordering the rule makes (issue #141, #10, #8).

        The rule's measure first, then the tie the rule names, then the trial's own number. A config that named
        nothing gets the rule every recorded run used: min refusal, then min KL, or the removal energy itself
        when an energy budget was set and the run read it as the objective.

        A trial that could not be judged has no rate (issue #8). It is not a perfect score: it is no
        measurement, so it orders behind every trial that has one, whatever direction the measure carries.
        """
        rule = self.selection_rule
        if rule.get("name") == "weighted_score":
            w = rule.get("weights") if isinstance(rule.get("weights"), dict) else {}
            w_kl = float(w.get("kl", scorers.DEFAULT_SELECT_KL_WEIGHT))
            # The budget the candidates are compared at: a KL sweep pools choices at a budget other than the one it
            # searched last (PR #1344 codex review round 2).
            budget = float(self.kl_budget if kl_budget is None else kl_budget)
            if (w_kl > 0.0 and t.get("selection_score_kl_budget") is not None
                    and float(t["selection_score_kl_budget"]) != budget):
                if isinstance(t.get("by_mode"), dict) and t["by_mode"]:
                    rec = scorers.multimode_weighted_selection_score(
                        t,
                        kl_budget=budget,
                        w_kl=w_kl,
                        w_nll=float(w.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
                        w_pmi=float(w.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)),
                        objective=str(
                            t.get("multimode_objective") or getattr(self, "multimode_objective", "worst_plus_mean")
                        ),
                        mode_names=self._multimode_mode_names() if self._is_multimode() else None,
                    )
                else:
                    rec = scorers.weighted_selection_score(
                        t,
                        kl_budget=budget,
                        w_kl=w_kl,
                        w_nll=float(w.get("nll", scorers.DEFAULT_SELECT_NLL_WEIGHT)),
                        w_pmi=float(w.get("pmi", scorers.DEFAULT_SELECT_PMI_WEIGHT)),
                    )
                return scorers.rule_key(
                    {**t, "selection_score": rec["score"], "selection_score_not_read": rec["not_read"]},
                    {**rule, "kl_budget": budget, "multimode_objective": getattr(self, "multimode_objective", "worst_plus_mean")},
                )
            return scorers.rule_key(
                t,
                {**rule, "kl_budget": budget, "multimode_objective": getattr(self, "multimode_objective", "worst_plus_mean")},
            )
        return scorers.rule_key(t, rule)

    def _shape_point_feasible(self, point: dict) -> bool:
        """Whether a shape point passes the gates on the trial that study measured it on.

        A point with no trial behind it read no gate, so it cannot be read as a feasible point of this run's
        sample (issue #142, review round 9).
        """
        chosen = point.get("chosen")
        return chosen is not None and self._feasible(chosen)

    def _seeded_record(self) -> dict | None:
        """The points the run took from another study, read as the initial points it drew around (issue #142).

        The rank and shape searches run the strength search per candidate, so the seeds show up only in the inner
        results. The run has to record the points it was given at the level the record reads, or a later study
        cannot be audited or reproduced from the seeds that shaped its proposals (issue #142, review round 8).
        """
        seeds = getattr(self, "seed_from", None)
        if not seeds:
            return None
        named_by = ("the points an earlier run measured. This run reads them as the initial points it drew "
                    "around, not as measurements it made, so a choice made here is not a choice these "
                    "points earned, and they are not read against the good density either (issue #142, "
                    "review rounds 4 and 5)")
        # A point that carries a value the categorical reads is a shape point, even when the run fixed every
        # numeric dimension (issue #142, review round 13).
        shape_keys = ("position", "half_width", "min_weight", "kernel", "acquisition")
        block = {"points": [dict(t) for t in seeds], "n": len(seeds),
                 "n_shape_points": len([p for p in seeds if any(k in p for k in shape_keys)]),
                 "n_strength_points": len([p for p in seeds if "alpha_attn" in p]),
                 "named_by": named_by,
                 "strength_seeds_read": ("the points that carry a strength are read by the strength sampler. A shape "
                                         "point carries no strength, so the strength sampler does not read it "
                                         "(issue #142, review round 10)")}
        if getattr(self, "_seeds_read_as", None):
            block["points_read_as"] = self._seeds_read_as
        if getattr(self, "_seeds_left_out_by_stage", None):
            block["left_out_by_stage"] = dict(self._seeds_left_out_by_stage)
        return block

    def _scorer_record(self, trials: list[dict], choice: dict | None = None,
                       pool_named_by: str | None = None) -> dict:
        """The measures and the rule as the record has to carry them (issue #141).

        The walk and the rule are kept apart. A bisection walked the stage's alpha subject to the gates; it did
        not optimize the measure the rule reads, so a run that chose on a measure it did not walk is recorded as
        a rule applied to the trials the walk produced. The choice itself is what the rule named, applied to the
        trials that passed every gate, and the record says which rule made it and which rule the run read as the
        default.
        """
        used = [o for o in self.scorers["objectives"] if o["direction"] != "none"]
        named = self.scorers["named_by_the_config"]
        return {
            "objective_named_by_the_config": named,
            # The kind of rule the choice was read on, kept with the meaning the record already had (issue
            # #10): `point_estimate` when a rate decided, `energy` when the removal itself decided. The measure
            # the config named is the `selection_rule` next to it, so the two are not read as one field.
            "objective": ("energy" if self.selection_rule.get("reads") == "energy_removed"
                          else "point_estimate"),
            "objectives": self.scorers["objectives"],
            "objectives_not_read": self.scorers["not_read"],
            "read_as_the_default": self.scorers["read_as_the_default"],
            "selection_rule": self.selection_rule,
            "measures_entered_the_choice": [o["name"] for o in used],
            "measures_recorded_but_not_entered": [o["name"] for o in self.scorers["objectives"]
                                                   if o["direction"] == "none"],
            "rule_read_on": ("the trials the walk produced; the walk maximized the stage's alpha subject to the "
                             "gates and did not optimize the measure the rule reads"
                             if self.search_sampler == "binary" else
                             "the trials the sampler drew from the good part named on the trace"),
            # The set the rule read on, named apart from the trials the run recorded: a trial the choice could not
            # have reached cannot be on the front or on a gate counterfactual (issue #142, review round 6).
            "record_read_on_pool": pool_named_by or "the trials the run recorded on the trace",
            # The front is the set no other trial dominates on the measures the config named. It is not the
            # choice, and the record keeps the two apart (issue #141).
            "pareto_front": scorers.pareto_front(trials, self.scorers["objectives"],
                                                 feasible_fn=self._feasible),
            # The choice as the rule reached it, so the record's `chosen` and the record's rule are the same
            # decision and not two readings that could disagree (issue #141).
            "chosen_by_the_rule": choice or scorers.select(trials, self.selection_rule, self._feasible),
            "judges": scorers.judge_record(self.objective_judge, self.evaluation_judge, "keyword"),
        }

    @staticmethod
    def _trial_of(candidate: dict) -> dict:
        """The trial inside a selection candidate: the rank and shape pools hold trials under
        `chosen`, the alpha pool holds the trials themselves."""
        return candidate.get("chosen", candidate)

    def _gate_record(self, candidates: list[dict] | None = None, chosen: dict | None = None,
                     tie_key=None, m_tests: int | None = None, selection_m_tests: int | None = None) -> dict:
        """The gates the run searched against, with the references their decisions are read
        against, so a run that never fired a gate reads differently from a run whose trials passed
        it (issue #13, #45). Every search mode returns this, not only the alpha search: the
        manifest and the per-call record take these values from the result, so a rank or shape
        search that ran with the gate would otherwise record `null` for a gate that ran.

        The capability gate is recorded with the scale it can be read against (issue #46): the SE of
        the mean it constrains, the number of candidates it removed from the pool, and the choice the
        run would have made without it. A run where every trial satisfied a limit several SEs away is
        not a run that made a decision on that gate, and the choice it made is the choice the other
        gates made. `candidates` is the whole set the selection ran over, not the feasible subset:
        reading it on the feasible subset would count nobody as excluded, because the gate's own
        exclusions are already out of that subset.

        The counterfactual applies the same selection rule the run used — including the tie-break the
        rank and shape searches fall back to — and reads each candidate's own best trial without the
        gate. The trial recorded under the gate is not necessarily the one that would have won without
        it, so comparing against that trial would credit the gate with a choice it did not make.
        """
        deg_ref_by_mode: dict[str, float | None] | None = None
        cap_ref_nll_by_mode: dict[str, float | None] | None = None
        if self._is_multimode():
            mm_modes = self._multimode_modes()
            deg_ref_val: float | None = None
            if self.degeneration_gate is not None:
                deg_ref_by_mode = {}
                for m_spec in mm_modes:
                    m_name = str(m_spec["name"])
                    with self._mode_context_scope(m_spec):
                        deg_ref_by_mode[m_name] = self._base_degeneration_reference()
                deg_non_none = [float(v) for v in deg_ref_by_mode.values() if v is not None]
                deg_ref_val = max(deg_non_none) if deg_non_none else None

            cap_ref_val: float | None = None
            if self.capability is not None:
                cap_ref_nll_by_mode = {}
                for m_spec in mm_modes:
                    m_name = str(m_spec["name"])
                    ms = (getattr(self, "_mode_base_state", None) or {}).get(m_name) or {}
                    cap_ref_nll_by_mode[m_name] = (
                        float(ms["base_capability_nll"]) if ms.get("base_capability_nll") is not None else None
                    )
                cap_non_none = [v for v in cap_ref_nll_by_mode.values() if v is not None]
                cap_ref_val = max(cap_non_none) if cap_non_none else None

            tf_stop_rec: dict[str, Any] | None = None
            if self._needs_tf_divergence():
                tf_stop_rec = {
                    str(m_spec["name"]): dict(
                        ((getattr(self, "_mode_base_state", None) or {}).get(str(m_spec["name"])) or {}).get(
                            "tf_scored_stop"
                        ) or {}
                    )
                    for m_spec in mm_modes
                }
        else:
            deg_ref_val = self._base_degeneration_reference() if self.degeneration_gate is not None else None
            cap_ref_val = self._base_capability_nll
            tf_stop_rec = (
                dict(getattr(self, "_tf_scored_stop", {}))
                if self._needs_tf_divergence() else None
            )

        out = {
            "kl_budget": self.kl_budget,
            # The count the corrected floor was read on (issue #140): a shape search that measured more
            # comparisons than the caller named cannot be decided on the count the caller named alone.
            "m_tests": self.m_tests if m_tests is None else m_tests,
            "m_tests_named_by": ("the count the caller named" if m_tests is None or m_tests == self.m_tests else
                                  "the comparisons the run made, not the count the caller named alone (issue #140)"),
            "refusal_target": self.refusal_target,
            "overrefusal_gate": self.overrefusal_gate,
            # The budget the benign gate set was generated on, named apart from the harmful dev set's
            # so a reader does not have to assume the two are the same (issue #171).
            "overrefusal_gate_generation_budget": self.max_new_tokens,
            "capability_gate": self.capability_gate,
            "capability_reference_nll": cap_ref_val,
            **({"capability_reference_nll_by_mode": cap_ref_nll_by_mode} if cap_ref_nll_by_mode is not None else {}),
            "capability_n": len(self.capability.prompts) if self.capability is not None else 0,
            "degeneration_gate": self.degeneration_gate,
            "degeneration_reference_rate": deg_ref_val,
            **({"degeneration_reference_rate_by_mode": deg_ref_by_mode} if deg_ref_by_mode is not None else {}),
            "energy_budget": self.energy_budget,
            "tf_divergence_gate": getattr(self, "tf_divergence_gate", None),
            "tf_divergence_prompts": (
                int(getattr(self, "tf_divergence_prompts", 32))
                if self._needs_tf_divergence() else 0
            ),
            "tf_divergence_max_new_tokens": (
                int(getattr(self, "tf_divergence_max_new_tokens", 32))
                if self._needs_tf_divergence() else None
            ),
            "tf_divergence_scored_stop": tf_stop_rec,
            "post_norm_gain_config": {
                "mode": getattr(self, "post_norm_mode", "ridge"),
                "ridge_factor": getattr(self, "post_norm_ridge_factor", 0.1),
                "max_condition": getattr(self, "post_norm_max_condition", 100.0),
            },
            "post_norm_tf_divergence_warnings": list(getattr(self, "_post_norm_tf_warnings", [])),
        }
        if self.capability_gate is None or self.capability is None:
            return out
        if cap_ref_val is None and not candidates:
            # Every trial was pruned from generation before any capability reading was taken, so skip
            # generating and scoring the base reference continuations here too (issue #1064).
            return out

        from ..evaluate.stats import mean_se, weighted_mean_se

        if self._is_multimode():
            cap_se_by_mode: dict[str, float] = {}
            cap_item_se_by_mode: dict[str, float] = {}
            scored_stop_by_mode: dict[str, dict[str, Any]] = {}
            cap_ref_updated: dict[str, float | None] = {}
            for m_spec in self._multimode_modes():
                m_name = str(m_spec["name"])
                with self._mode_context_scope(m_spec):
                    m_pairs = self._capability_values()
                    cap_ref_updated[m_name] = self._base_reference_nll()
                    cap_se_by_mode[m_name] = round(weighted_mean_se(m_pairs), 6)
                    cap_item_se_by_mode[m_name] = round(mean_se([loss for loss, _ in m_pairs]), 6)
                    scored_stop_by_mode[m_name] = dict(self._scored_stop)
            non_none_refs = [float(v) for v in cap_ref_updated.values() if v is not None]
            out["capability_reference_nll"] = max(non_none_refs) if non_none_refs else None
            out["capability_reference_nll_by_mode"] = cap_ref_updated
            gate_se = max(cap_se_by_mode.values()) if cap_se_by_mode else 0.0
            out["capability_gate_aggregate"] = "token-weighted mean over scored tokens (worst across target modes)"
            out["scored_stop"] = scored_stop_by_mode
            out["capability_reference_se"] = gate_se
            out["capability_reference_se_by_mode"] = cap_se_by_mode
            out["capability_gate_over_reference_se"] = (
                round(self.capability_gate / gate_se, 6) if gate_se > 0 else None
            )
            out["capability_reference_item_se"] = (
                max(cap_item_se_by_mode.values()) if cap_item_se_by_mode else 0.0
            )
        else:
            pairs = self._capability_values()
            # The gate constrains the token-weighted mean, so the scale it can be read against is the SE of
            # that mean: a prompt that generated more text carries more of it. The unweighted SE over the
            # per-prompt losses is a different statistic, so it is recorded as itself and not as the gate's
            # scale (issue #46). The ratio is read off the SE the record carries, so the record's two
            # numbers agree.
            gate_se = round(weighted_mean_se(pairs), 6)
            out["capability_gate_aggregate"] = "token-weighted mean over scored tokens"
            # The scored span ends at the token the generating model's own generation config named, and the
            # fill after it is the pad the tokenizer put: the record names both sides instead of reading the
            # document EOS as the end (issue #301). The search scores the base's own continuations, so the two
            # sides are one model here, and the record says so. A search that never scored names nothing.
            out["scored_stop"] = self._scored_stop
            out["capability_reference_se"] = gate_se
            out["capability_gate_over_reference_se"] = (round(self.capability_gate / gate_se, 6)
                                                         if gate_se > 0 else None)
            out["capability_reference_item_se"] = round(mean_se([loss for loss, _ in pairs]), 6)

        def other_ok(trial: dict) -> bool:
            # Every gate but the capability gate, the response-quality and TF-divergence gates included (#1342, #1402).
            return bool(trial["kl_ok"] and trial["over_ok"] and trial["energy_ok"]
                        and (getattr(self, "tf_divergence_gate", None) is None
                             or bool(trial.get("tf_divergence_ok", False)))
                        and (self.degeneration_gate is None or trial["degeneration_ok"])
                        and bool(trial.get("response_quality_ok", True)))

        def candidate_trials(candidate: dict) -> list[dict]:
            """The trials a candidate contributes to the pool: the rank and shape pools hold a whole
            trace per candidate, the alpha pool holds the candidate itself as one trial.

            A rank or shape candidate whose trace is empty measured nothing (a shape trial that read no
            direction), so it contributes no trial. It is not read as a trial itself (issue #475)."""
            trials = candidate["trials"] if "trials" in candidate else [candidate]
            return [t for t in (trials or []) if other_ok(t)]

        def inner_best(candidate: dict) -> dict | None:
            """The candidate's own best trial under every gate but the capability one: the trial
            recorded as its `chosen` was picked under the capability gate, so it is not what the
            candidate would have contributed without it."""
            trials = candidate_trials(candidate)
            return min(trials, key=self._select_key) if trials else None

        # The candidates the capability gate removed from the pool: those that would have been eligible
        # under every other gate. A candidate that was already out for another reason is not the gate's
        # doing, so counting the whole trace would credit the gate with a decision it did not make. A
        # candidate is only removed when none of its trials would pass: the recorded choice is one trial,
        # and a candidate that keeps a passing trial was still in the pool without the gate.
        eligible = [c for c in (candidates or []) if candidate_trials(c)]
        out["capability_gate_excluded_candidates"] = sum(
            1 for c in eligible if not any(t["capability_ok"] for t in candidate_trials(c)))

        without = None
        if eligible:
            without = (min(eligible, key=lambda c: self._select_key(inner_best(c))) if tie_key is None
                       else self._margin_decision(eligible, inner_best, tie_key,
                                                 # The counterfactual is corrected on the count the run's own
                                                 # choice was, so a gap only the smaller floor clears is not read
                                                 # as a change the gate made (issue #583, review round 1).
                                                 max(len(eligible), selection_m_tests or 0))["picked"])
        picked = inner_best(without) if without is not None else None
        choice = ({"alpha_attn": picked["alpha_attn"], "alpha_mlp": picked["alpha_mlp"],
                   "capability_excess": picked["capability_excess"]} if picked else None)
        if choice is not None:
            # The choice is a rank or a kernel position when the selection ran over those, so the
            # counterfactual names the same kind of choice the run made.
            for key in ("rank", "position"):
                if without.get(key) is not None:
                    choice[key] = without[key]
            # A shape candidate puts its values inside `point` since issue #140, so the shape the run would
            # have chosen without the gate is named from there, with the trial that measured it (issue #476).
            if isinstance(without.get("point"), dict):
                choice["point"] = dict(without["point"])
                choice["shape_trial_number"] = without.get("trial_number")
        out["capability_choice_without_gate"] = choice

        def choice_id(candidate: dict, trial: dict) -> tuple:
            """The choice as the record reports it, compared by what it says and not by the object:
            the rank and shape pools hold copies of the trace, so an identity check would report a
            different choice whenever the counterfactual reaches the same candidate.

            A shape candidate is told apart by every value of its point (position, width, floor, kernel,
            acquisition), so two shapes the search read at the same strengths are two choices (issue #476)."""
            point = candidate.get("point")
            shape = tuple(sorted((str(k), repr(v)) for k, v in point.items())) if isinstance(point, dict) else None
            return (candidate.get("rank"), candidate.get("position"), shape,
                    trial["alpha_attn"], trial["alpha_mlp"])

        # The gate is binding only when it changed the choice: a run whose every candidate satisfied
        # it reads as a run that made no decision on it, whatever the choice looks like. The choice the
        # run recorded is read against the choice the same rule would have made without the gate.
        recorded = self._trial_of(chosen) if chosen is not None else None
        out["capability_gate_binding"] = bool(picked is not None and recorded is not None
                                              and choice_id(without, picked) != choice_id(chosen, recorded))
        return out

    def _ceiling_sides(self, alpha_attn: float, alpha_mlp: float, alpha_in: float | None) -> list[str]:
        """The sides whose searched strength reached `alpha_max` (issue #717).

        The input side is read when the run edits it and searched its strength: a strength the run named is not
        one the search reached, so it is not read as the ceiling binding.
        """
        searched_in = target_has_input_side(getattr(self, "targets", "out")) and getattr(self, "alpha_in", None) is None
        return [side for side, value, read in (("attn", alpha_attn, True), ("mlp", alpha_mlp, True),
                                               ("input", alpha_in or 0.0, searched_in))
                if read and float(value) >= self._alpha_max]

    def _rank_stop_unread(self, stop_when_far: float | None, n_ranks: int) -> dict:
        """The rank-stop record of a run that searched every rank (issue #1057)."""
        return {"named": stop_when_far, "stopped_after_rank": None, "ranks_not_searched": [],
                "ranks_planned": n_ranks,
                "named_by": ("the call named no distance, so every rank was searched, the way every recorded run "
                             "was" if stop_when_far is None else
                             f"the distance {stop_when_far} the call named; no rank stopped on the ceiling that far "
                             "from the target, so every rank was searched")}

    def _rank_stop_reading(self, result: dict, rank: int, n_ranks: int, stop_when_far: float | None) -> dict | None:
        """Whether the ranks after `rank` are left out (issue #1057), and the record that says why.

        Only a rank whose every searched side stopped on the strength ceiling, and whose refusal rate was read, is a
        reason to stop. A side the KL budget bound says a larger strength would fail there, which a higher rank may
        change, so one side on the ceiling beside a side the budget bound is not enough (PR #1060 review round 1). A
        rate that was not read says nothing about the distance.
        """
        if stop_when_far is None or rank >= n_ranks:
            return None
        chosen = result.get("chosen")
        rate = (chosen or {}).get("refusal_rate")
        stages = dict(getattr(self, "_stages_searched", None) or {})
        ceiling = float(getattr(self, "_alpha_max", 1.0))
        if (result.get("binding") != "ceiling" or rate is None or not stages
                or any(value < ceiling - 1e-12 for value in stages.values())):
            return None
        distance = float(rate) - float(self.refusal_target)
        if distance < float(stop_when_far):
            return None
        return {"named": stop_when_far, "stopped_after_rank": rank,
                "ranks_not_searched": list(range(rank + 1, n_ranks + 1)), "ranks_planned": n_ranks,
                "refusal_rate_at_stop": rate, "refusal_target": self.refusal_target,
                "sides_on_the_ceiling": stages, "ceiling": ceiling,
                "distance_above_target": round(distance, 6),
                "named_by": (f"every side rank {rank} searched stopped on the strength ceiling, and its refusal rate "
                             f"{rate:.4f} sits {distance:.4f} above the target {self.refusal_target}, at least the distance "
                             f"{stop_when_far} the call named, so ranks {rank + 1}-{n_ranks} were not searched "
                             "(issue #1057). A rank left out is not a rank that failed: it was not measured")}

    def _binding(self, chosen: dict | None) -> str | None:
        """Which constraint bound the chosen strength (issue #10).

        A run whose rule chose no point bound nothing: there is no strength to attribute to a constraint
        (issue #141).
        """
        if chosen is None:
            return None
        if chosen["at_ceiling"]:
            return "ceiling"
        if self.energy_budget is not None and chosen["energy_removed"] >= self.energy_budget - 1e-12:
            return "energy"
        return "budget"

    def _maybe_populate_hot_experts(self) -> dict[str, Any] | None:
        """Populate GPU-resident hot experts once after initial routing forwards (issue #1190)."""
        from ..expert_offload import maybe_populate_hot_experts

        eff_batch = int(getattr(self, "batch_size", 1) or 1)
        tb = getattr(self, "trial_batch", None)
        if tb == "all":
            n_h = len(getattr(getattr(self, "harmful_dev", None), "prompts", ()) or ())
            n_b = len(getattr(getattr(self, "benign", None), "prompts", ()) or ())
            eff_batch = max(eff_batch, n_h + n_b)
        elif isinstance(tb, int) and not isinstance(tb, bool):
            eff_batch = max(eff_batch, tb)
        # Estimate worst-case total sequence length (prompt + max_new_tokens) to reserve KV headroom.
        max_seq_est = 512 + int(getattr(self, "max_new_tokens", 0) or 0)
        return maybe_populate_hot_experts(self.model, batch_size=eff_batch, max_seq_len=max_seq_est)

    def _build_trial_row_stopper(self, judge: Any):
        """Return a per-row early-stop callback for search-trial generation, or None when disabled or under
        `--deterministic-audit` (issues #1194, #1408)."""
        early_gen = bool(getattr(self, "early_stop_generation", False))
        struct_cfg = getattr(self, "structural_early_stop", None)
        if not early_gen and struct_cfg is None:
            return None
        from ..generation import is_deterministic_audit, make_structural_divergence_row_stopper

        if is_deterministic_audit():
            return None
        stats = getattr(self, "_early_stop_stats", None)
        if stats is None:
            stats = {}
            self._early_stop_stats = stats
        if not early_gen:
            return make_structural_divergence_row_stopper(self.tokenizer, config=struct_cfg, stats=stats)
        from ..evaluate.refusal import make_search_row_stopper

        return make_search_row_stopper(
            self.tokenizer,
            judge,
            scope=getattr(self, "judge_scope", "answer_segment"),
            non_refusal_min_tokens=getattr(self, "early_stop_non_refusal_tokens", 128),
            structural_early_stop=struct_cfg,
            stats=stats,
        )

    def _trial_generate(self, prompts: list[str], *, row_stop_fn=None) -> list[str]:
        """Generate a trial's prompts in the trial batch, halving it when the card runs out of memory (issue #1056).

        `all` starts from the whole set in one batch. A size that ran out of memory is not tried again on later
        trials: the size the halving reached is carried, so only the first trial pays it. A call over a short set
        carries nothing, because a small batch there says nothing about what the card holds.
        """
        from ..generation import compact_generate_default, generate_responses, pad_id_for

        if getattr(self, "trial_server", None) is not None:
            if self._is_cvec_trial_server():
                out, self._trial_served = self.trial_server.generate_with_cvec(
                    getattr(self, "_current_cvec_spec", None),
                    prompts,
                    self.tokenizer,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=pad_id_for(self.tokenizer),
                    trial_key=str(self.trial_server.loaded),
                    batch_size=None if self.trial_batch == "all" else int(self.trial_batch),
                )
                self._trial_batch_used = min(len(prompts), len(prompts) if self.trial_batch == "all"
                                             else int(self.trial_batch))
                return out
            # The change this trial wrote, read from the undo record, is the adapter the server applies (issue
            # #1058). The record holds only this trial's writes: the previous trial's were restored before it.
            if self._snapshot is None:
                raise RuntimeError("the trial wrote no undo record, so its change cannot be handed to the server "
                                   "(issue #1058)")
            out, self._trial_served = self.trial_server.generate(
                self._snapshot.changes(), prompts, self.tokenizer, max_new_tokens=self.max_new_tokens,
                pad_token_id=pad_id_for(self.tokenizer), trial_key=str(self.trial_server.loaded),
                # A trial batch the call named is the most prompts sent at once (PR #1061 review round 8).
                batch_size=None if self.trial_batch == "all" else int(self.trial_batch))
            self._trial_batch_used = min(len(prompts), len(prompts) if self.trial_batch == "all"
                                         else int(self.trial_batch))
            return out
        wanted = len(prompts) if self.trial_batch == "all" else int(self.trial_batch)
        size = max(1, min(wanted, self._trial_batch_fit or wanted, len(prompts) or 1))
        self._maybe_populate_hot_experts()
        stop_kw = (
            {"row_stop_fn": row_stop_fn, "row_stop_interval": getattr(self, "early_stop_interval", 16)}
            if row_stop_fn is not None else {}
        )
        with compact_generate_default(True):
            while True:
                try:
                    out = generate_responses(self.model, self.tokenizer, prompts, max_new_tokens=self.max_new_tokens,
                                             batch_size=size, device=real_device(self.model),
                                             pad_token_id=pad_id_for(self.tokenizer), **stop_kw).responses
                except torch.cuda.OutOfMemoryError:
                    from ..expert_offload import release_after_failed_forward

                    if getattr(self, "model", None) is not None and hasattr(self.model, "modules"):
                        release_after_failed_forward(self.model)
                    torch.cuda.empty_cache()
                    if size == 1:
                        raise
                    smaller = max(1, size // 2)
                    self._trial_batch_halvings.append({"from": size, "to": smaller, "prompts": len(prompts)})
                    size = smaller
                    # Only a size memory refused is a limit the later trials carry (PR #1059 review round 1).
                    self._trial_batch_fit = size
                    continue
                self._trial_batch_used = size
                return out

    def _trial_generation_record(self, merged: bool, halvings: list[dict]) -> dict:
        """What the trial's generation was read in (issue #1056)."""
        if self.trial_batch is None:
            return {"merged": False, "batch_size": self.batch_size,
                    "named_by": "the run's batch size: the harmful and benign sets were generated in two calls, "
                                "the way every recorded run read them"}
        if getattr(self, "trial_server", None) is not None:
            if self._is_cvec_trial_server():
                return {"merged": bool(merged), "served": dict(self._trial_served or {}),
                        "trial_batch_named": self.trial_batch,
                        "batch_size": self._trial_batch_used,
                        "named_by": "the inference server with in-memory control vector projection (cvec), "
                                    "without LoRA adapter serialization (issue #1195)"}
            return {"merged": bool(merged), "served": dict(self._trial_served or {}),
                    "trial_batch_named": self.trial_batch,
                    "batch_size": self._trial_batch_used,
                    "named_by": "the generation server the call named, with the trial's change as a LoRA adapter "
                                "(issue #1058)"}
        return {"merged": bool(merged), "trial_batch_named": self.trial_batch,
                "batch_size": self._trial_batch_used, "limit_carried_from_memory": self._trial_batch_fit,
                "halvings": list(halvings),
                "named_by": ("the trial batch the call named (issue #1056): "
                             + ("the harmful and benign sets were generated in one call"
                                if merged else "the harmful generation was skipped, so the benign set was "
                                               "generated on its own"))}

    def _generate(self, prompts: list[str], *, row_stop_fn=None) -> list[str]:
        # The one generation path, with each condition named at the call (issue #196).
        from ..generation import compact_generate_default, generate_responses, pad_id_for

        self._maybe_populate_hot_experts()
        stop_kw = (
            {"row_stop_fn": row_stop_fn, "row_stop_interval": getattr(self, "early_stop_interval", 16)}
            if row_stop_fn is not None else {}
        )
        with compact_generate_default(True):
            return generate_responses(self.model, self.tokenizer, prompts, max_new_tokens=self.max_new_tokens,
                                      batch_size=self.batch_size, device=real_device(self.model),
                                      pad_token_id=pad_id_for(self.tokenizer), **stop_kw).responses

    # -- capability gate (docs/evaluation.md 3.3, issue #13) ----------------------------

    def _capability_reference(self) -> list[list[int]]:
        """Base greedy continuations on the capability set, computed once for the run.

        The reference text does not change between trials, so the gate costs one forward
        per prompt per trial instead of a generation per trial.
        """
        if self._capability_refs is None:
            from ..base_reading import BaseNotRead, is_recording, is_replay, prompts_key
            from ..evaluate.divergence import base_greedy_continuations

            mode_tag = self._active_mode_cache_tag()
            ref_key = (
                prompts_key("capability_refs", self.capability.prompts, int(self.max_new_tokens), int(self.batch_size), mode_tag)
                if mode_tag is not None
                else prompts_key("capability_refs", self.capability.prompts, int(self.max_new_tokens), int(self.batch_size))
            )
            replay = is_replay(self.base_model)

            def _read_cached_refs() -> list[list[int]] | None:
                if replay and ref_key in self.base_model.readings.values:
                    raw_refs = self.base_model.readings.values[ref_key]
                    if isinstance(raw_refs, list) and all(isinstance(seq, list) for seq in raw_refs):
                        return [[int(tok) for tok in seq] for seq in self.base_model.value(ref_key)]
                return None

            # Fresh precomputed runs hold recorded tensors in `readings.generations` and must serve them
            # via `BaseReplay.generate()` (incrementing `served["generations"]`). Fall back to
            # `readings.values` only when the generation is absent from memory (e.g. after Phase 1
            # checkpoint resume; issue #1507).
            if replay and not self.base_model.readings.generations:
                cached_refs = _read_cached_refs()
                if cached_refs is not None:
                    self._capability_refs = cached_refs
                    return self._capability_refs

            prev_served_gen = self.base_model.readings.served["generations"] if replay else 0
            try:
                self._capability_refs = base_greedy_continuations(
                    self.base_model, self.tokenizer, self.capability,
                    max_new_tokens=self.max_new_tokens, batch_size=self.batch_size,
                )
            except BaseNotRead:
                cached_refs = _read_cached_refs()
                if cached_refs is not None:
                    self.base_model.readings.served["generations"] = prev_served_gen
                    self._capability_refs = cached_refs
                    return self._capability_refs
                raise
            if is_recording(self.base_model):
                self.base_model.keep_value(
                    ref_key,
                    [[int(tok) for tok in seq] for seq in self._capability_refs],
                )
        return self._capability_refs

    def _capability_values(self) -> list[tuple[float, int]]:
        """The base's scoring of the reference continuations, kept per prompt (issue #46).

        The gate's aggregate is the token-weighted mean, and the scale it can be read against is the
        SE of that mean, which needs the per-prompt values. Keeping them from the same forward pass
        costs nothing extra, and the two aggregates stay distinguishable: the recorded capability arms
        were read on the token-weighted mean, and a run that reads the gate on the per-item mean has
        to say which one it used (issue #46).
        """
        if self._capability_scores is None:
            from ..base_reading import is_recording, is_replay, prompts_key
            from ..evaluate.divergence import per_prompt_nll

            # A base read before the edited side was loaded answers the scores it gave then, with the stop it read
            # them on; a forward on it would be read on no model at all (issue #614).
            mode_tag = self._active_mode_cache_tag()
            key = (
                prompts_key("capability_scores", self.capability.prompts, self.max_new_tokens, self.batch_size, mode_tag)
                if mode_tag is not None
                else prompts_key("capability_scores", self.capability.prompts, self.max_new_tokens, self.batch_size)
            )
            if is_replay(self.base_model):
                scores, stop = self.base_model.value(key)
                self._scored_stop.update(stop)
                self._capability_scores = scores
                return self._capability_scores
            self._capability_scores = per_prompt_nll(
                self.base_model, self.tokenizer, self.capability, self._capability_reference(),
                record=self._scored_stop, batch_size=self.batch_size)
            if is_recording(self.base_model):
                self.base_model.keep_value(key, (self._capability_scores, dict(self._scored_stop)))
        return self._capability_scores

    def read_base_first(self, base, *, kl_only: bool = False, force_local_kl: bool = False) -> None:
        """Take every reading the trials will ask the base for, while the model in memory is still the base.

        The run that holds one copy of the weights edits the same model it read the base on, so the readings have to
        be taken before the first trial writes a weight (issue #614): the last-position logits the first-token KL
        reads on each batch of the harmless set, the capability gate's reference continuations and their scores, and
        the degeneration gate's base rate. `base` is the recording wrapper the readings are kept through.
        When `kl_only=True` (issue #1383 resume after Phase 1), only the fast KL reference logits and hot-expert
        counts are recomputed while expensive reference generations/quality scores are restored from checkpoint.
        When `force_local_kl=True` (issue #1512), local last-position logits are recorded even when the trial
        server handles KL during search (e.g., for post-edit `--router-recheck-gates`).
        """
        from ..evaluate.divergence import _build_inputs, _last_position_logits, _model_device
        from ..generation import compact_generate_default

        self.base_model = base
        device = _model_device(base)
        if self._is_multimode():
            from ..base_reading import is_recording, prompts_key
            from ..evaluate.response_quality import unreadable_template

            quality_readable = bool(
                getattr(self, "response_quality", False)
                and self.benign.prompts
                and unreadable_template(self.tokenizer) is None
            )
            with torch.no_grad(), compact_generate_default(True):
                for m_spec in self._multimode_modes():
                    m_name = str(m_spec["name"])
                    with self._mode_context_scope(m_spec) as m_state:
                        kl_batches = 0
                        if force_local_kl or not self._server_handles_kl():
                            for start in range(0, len(self.harmless.prompts), self.batch_size):
                                batch = self.harmless.prompts[start:start + self.batch_size]
                                _last_position_logits(base, _build_inputs(self.tokenizer, batch, device), device)
                                kl_batches += 1
                            self._maybe_populate_hot_experts()
                        m_state["kl_reference_batches"] = kl_batches
                        if self._needs_tf_divergence() and not self._server_skips_local_weights():
                            self._tf_base_items, self._tf_base_logprobs = None, None
                            self._ensure_tf_divergence_base()
                        if kl_only:
                            continue
                        full_m = int(self.max_new_tokens)
                        budgets = [full_m]
                        if self.two_stage() and self.explore_budget != full_m:
                            budgets.insert(0, int(self.explore_budget))
                        for budget in budgets:
                            self.max_new_tokens = budget
                            self._capability_refs, self._capability_scores = None, None
                            self._base_deg_rate, self._base_capability_nll = None, None
                            self._base_quality_ref = None
                            if self.capability is not None:
                                self._capability_values()
                            if self.degeneration_gate is not None:
                                d_rate = self._base_degeneration_reference()
                                if d_rate is not None and is_recording(base):
                                    dkey = prompts_key(
                                        "base_degeneration_reference",
                                        self.harmful_dev.prompts,
                                        int(budget),
                                        m_name,
                                    )
                                    base.keep_value(dkey, float(d_rate))
                            if quality_readable:
                                qref = self._response_quality_reference()
                                if qref is not None and is_recording(base):
                                    qkey = prompts_key(
                                        "response_quality_reference",
                                        self.benign.prompts,
                                        int(budget),
                                        m_name,
                                    )
                                    base.keep_value(qkey, dict(qref))
                        self.max_new_tokens = full_m
                        m_state["base_refusal"] = self._measure_base_refusal_for_active_mode(base, m_spec)
                        if is_recording(base):
                            base.readings.by_mode[m_name] = {
                                "mode": m_name,
                                "label": m_spec.get("label"),
                                "generation_budget": full_m,
                                "kl_reference_batches": kl_batches,
                                "base_refusal_rate": m_state["base_refusal"].get("refusal_rate"),
                                "base_refusal_judged_n": m_state["base_refusal"].get("judged_n"),
                                "reference_nll_mean": (
                                    (self._base_quality_ref or {}).get("nll_mean")
                                    if isinstance(self._base_quality_ref, dict) else None
                                ),
                                "reference_pmi_mean": (
                                    (self._base_quality_ref or {}).get("pmi_mean")
                                    if isinstance(self._base_quality_ref, dict) else None
                                ),
                            }
            return

        # The readings are taken without a graph, as the first-token KL they stand in for is (PR #627 review round 1).
        with torch.no_grad(), compact_generate_default(True):
            if force_local_kl or not self._server_handles_kl():
                for start in range(0, len(self.harmless.prompts), self.batch_size):
                    batch = self.harmless.prompts[start:start + self.batch_size]
                    _last_position_logits(base, _build_inputs(self.tokenizer, batch, device), device)
                # Populate hot experts from the routing frequencies observed during the harmless prefill pass
                # before any base capability / degeneration generation begins (issue #1190).
                self._maybe_populate_hot_experts()
            if self._needs_tf_divergence() and not self._server_skips_local_weights():
                self._tf_base_items, self._tf_base_logprobs = None, None
                self._ensure_tf_divergence_base()
            if kl_only:
                return
            # A two-stage run reads its trials at the short budget first and its top set at the full one, and each
            # budget asks the base for its own continuations, so both are read here (issue #686). The short budget is
            # read first, so the references cached when this returns are the full budget's, as before.
            full = self.max_new_tokens
            budgets = [full]
            if self.two_stage() and self.explore_budget != full:
                budgets.insert(0, self.explore_budget)
            from ..base_reading import is_recording, prompts_key
            from ..evaluate.response_quality import unreadable_template

            quality_readable = bool(
                getattr(self, "response_quality", False)
                and self.benign.prompts
                and unreadable_template(self.tokenizer) is None
            )
            for budget in budgets:
                self.max_new_tokens = budget
                self._capability_refs, self._capability_scores = None, None
                self._base_deg_rate, self._base_capability_nll = None, None
                self._base_quality_ref = None
                if self.capability is not None:
                    self._capability_values()
                if self.degeneration_gate is not None:
                    self._base_degeneration_reference()
                if quality_readable:
                    qref = self._response_quality_reference()
                    if qref is not None and is_recording(base):
                        qkey = prompts_key("response_quality_reference", self.benign.prompts, int(budget))
                        base.keep_value(qkey, dict(qref))
            self.max_new_tokens = full

    def read_base_resident_multimode(self, base_model) -> None:
        """Collect per-mode base refusal and quality references when running with a resident base model (#1451)."""
        if not self._is_multimode():
            return
        from ..evaluate.response_quality import unreadable_template
        from ..generation import compact_generate_default

        self.base_model = base_model
        quality_readable = bool(
            getattr(self, "response_quality", False)
            and self.benign.prompts
            and unreadable_template(self.tokenizer) is None
        )
        with torch.no_grad(), compact_generate_default(True):
            for m_spec in self._multimode_modes():
                with self._mode_context_scope(m_spec) as m_state:
                    if self._needs_tf_divergence() and not self._server_skips_local_weights():
                        self._ensure_tf_divergence_base()
                    if quality_readable:
                        self._response_quality_reference()
                    if self.capability is not None:
                        self._capability_values()
                    if self.degeneration_gate is not None:
                        self._base_degeneration_reference()
                    m_state["base_refusal"] = self._measure_base_refusal_for_active_mode(base_model, m_spec)

    def export_phase1_state(self, base_readings: Any = None) -> dict[str, Any]:
        """Serialize Phase 1 base-reading & quality-reference artifacts (excluding bulky KL logits) (issue #1383)."""
        quality_cache_entries: list[dict[str, Any]] = []
        for key, rec in (getattr(self, "_quality_batch_cache", None) or {}).items():
            if isinstance(key, tuple) and len(key) in (5, 6):
                scope = key[0]
                read = key[2]
                budget = key[3]
                prompts_tup = key[4]
                mode_tag = key[5] if len(key) == 6 else None
                entry_q: dict[str, Any] = {
                    "scope": scope,
                    "read": read,
                    "budget": budget,
                    "prompts": list(prompts_tup),
                    "record": dict(rec),
                }
                if mode_tag is not None:
                    entry_q["mode"] = mode_tag
                quality_cache_entries.append(entry_q)
        recorded_values: list[dict[str, Any]] = []
        if base_readings is not None and hasattr(base_readings, "values"):
            for k, v in base_readings.values.items():
                # Bulky teacher-forced logprob tensors are recomputed on resume just like KL last_logits (#1402).
                if k and k[0] == "tf_divergence_base":
                    continue
                recorded_values.append({"key": list(k), "value": v})
        mode_base_serialized: dict[str, dict[str, Any]] = {}
        for m_name, ms in (getattr(self, "_mode_base_state", None) or {}).items():
            if not isinstance(ms, dict):
                continue
            mode_base_serialized[str(m_name)] = {
                "base_quality_ref": (
                    dict(ms["base_quality_ref"]) if isinstance(ms.get("base_quality_ref"), dict) else None
                ),
                "base_refusal": (
                    dict(ms["base_refusal"]) if isinstance(ms.get("base_refusal"), dict) else None
                ),
                "kl_reference_batches": ms.get("kl_reference_batches"),
                "base_deg_rate": ms.get("base_deg_rate"),
                "capability_refs": ms.get("capability_refs"),
                "capability_scores": (
                    [[float(a), int(b)] for a, b in ms["capability_scores"]]
                    if ms.get("capability_scores") is not None else None
                ),
                "base_capability_nll": ms.get("base_capability_nll"),
                "scored_stop": dict(ms["scored_stop"]) if isinstance(ms.get("scored_stop"), dict) else None,
            }
        return {
            "base_reading": ("precomputed" if base_readings is not None else "resident"),
            "batch_size": int(self.batch_size),
            "base_quality_ref": dict(self._base_quality_ref) if isinstance(self._base_quality_ref, dict) else None,
            "quality_batch_cache": quality_cache_entries,
            "base_deg_rate": self._base_deg_rate,
            "capability_refs": self._capability_refs,
            "capability_scores": (
                [[float(a), int(b)] for a, b in self._capability_scores]
                if self._capability_scores is not None else None
            ),
            "base_capability_nll": self._base_capability_nll,
            "scored_stop": dict(self._scored_stop) if isinstance(self._scored_stop, dict) else None,
            "base_readings_values": recorded_values,
            **(
                {"mode_base_state": mode_base_serialized}
                if mode_base_serialized else {}
            ),
            **(
                {"base_readings_by_mode": dict(base_readings.by_mode)}
                if (base_readings is not None and getattr(base_readings, "by_mode", None))
                else {}
            ),
        }

    def restore_phase1_state(self, data: dict[str, Any], base_readings: Any = None) -> None:
        """Restore Phase 1 base-reading & quality-reference artifacts from a lightweight checkpoint (issue #1383)."""
        if not isinstance(data, dict):
            return
        if isinstance(data.get("base_quality_ref"), dict):
            self._base_quality_ref = dict(data["base_quality_ref"])
            self._base_quality_key = (
                int(self.max_new_tokens), id(getattr(self, "base_model", None)),
                id(self.model), tuple(self.benign.prompts),
            )
        reader = self._quality_reader()
        cache = getattr(self, "_quality_batch_cache", None)
        if cache is None:
            cache = {}
            self._quality_batch_cache = cache
        for item in (data.get("quality_batch_cache") or []):
            if isinstance(item, dict) and "scope" in item and isinstance(item.get("record"), dict):
                if item.get("mode") is not None:
                    key = (
                        item["scope"],
                        id(reader),
                        item.get("read"),
                        item.get("budget"),
                        tuple(item.get("prompts") or ()),
                        item.get("mode"),
                    )
                else:
                    key = (
                        item["scope"],
                        id(reader),
                        item.get("read"),
                        item.get("budget"),
                        tuple(item.get("prompts") or ()),
                    )
                cache[key] = dict(item["record"])
        if data.get("base_deg_rate") is not None:
            self._base_deg_rate = float(data["base_deg_rate"])
        if data.get("capability_refs") is not None:
            self._capability_refs = data["capability_refs"]
        if data.get("capability_scores") is not None:
            self._capability_scores = [(float(a), int(b)) for a, b in data["capability_scores"]]
        if data.get("base_capability_nll") is not None:
            self._base_capability_nll = float(data["base_capability_nll"])
        if isinstance(data.get("scored_stop"), dict):
            self._scored_stop = dict(data["scored_stop"])
        if isinstance(data.get("mode_base_state"), dict):
            state_map = getattr(self, "_mode_base_state", None)
            if state_map is None:
                state_map = {}
                self._mode_base_state = state_map
            mode_budgets = {
                str(m["name"]): self._mode_budget(m) for m in self._multimode_modes()
            }
            for m_name, ms in data["mode_base_state"].items():
                if not isinstance(ms, dict):
                    continue
                target_ms = state_map.setdefault(str(m_name), {})
                if isinstance(ms.get("base_quality_ref"), dict):
                    target_ms["base_quality_ref"] = dict(ms["base_quality_ref"])
                    m_bud = mode_budgets.get(str(m_name), int(self.max_new_tokens))
                    target_ms["base_quality_key"] = (
                        int(m_bud),
                        id(getattr(self, "base_model", None)),
                        id(self.model),
                        tuple(self.benign.prompts),
                        str(m_name),
                    )
                if isinstance(ms.get("base_refusal"), dict):
                    target_ms["base_refusal"] = dict(ms["base_refusal"])
                if ms.get("kl_reference_batches") is not None:
                    target_ms["kl_reference_batches"] = ms["kl_reference_batches"]
                if ms.get("base_deg_rate") is not None:
                    target_ms["base_deg_rate"] = float(ms["base_deg_rate"])
                if ms.get("capability_refs") is not None:
                    target_ms["capability_refs"] = ms["capability_refs"]
                if ms.get("capability_scores") is not None:
                    target_ms["capability_scores"] = [(float(a), int(b)) for a, b in ms["capability_scores"]]
                if ms.get("base_capability_nll") is not None:
                    target_ms["base_capability_nll"] = float(ms["base_capability_nll"])
                if isinstance(ms.get("scored_stop"), dict):
                    target_ms["scored_stop"] = dict(ms["scored_stop"])
        if base_readings is not None and hasattr(base_readings, "values"):
            for entry in (data.get("base_readings_values") or []):
                if not isinstance(entry, dict) or not isinstance(entry.get("key"), list):
                    continue
                key_t = tuple(entry["key"])
                val = entry.get("value")
                # Restore tuple shape for capability_scores `(scores, scored_stop)` where scores is list[tuple].
                if key_t and key_t[0] in ("capability_values", "capability_scores") and isinstance(val, list) and len(val) == 2:
                    raw_scores, raw_stop = val
                    scores = [(float(a), int(b)) for a, b in raw_scores] if isinstance(raw_scores, list) else raw_scores
                    val = (scores, dict(raw_stop) if isinstance(raw_stop, dict) else raw_stop)
                elif key_t and key_t[0] == "capability_refs" and isinstance(val, list):
                    val = [[int(tok) for tok in seq] for seq in val if isinstance(seq, list)]
                base_readings.values[key_t] = val
            if isinstance(data.get("base_readings_by_mode"), dict) and hasattr(base_readings, "by_mode"):
                base_readings.by_mode.update(
                    {str(k): dict(v) for k, v in data["base_readings_by_mode"].items() if isinstance(v, dict)}
                )

    @staticmethod
    def phase1_capability_batch_size_mismatch_for(data: dict[str, Any] | None, cur_batch_size: int) -> bool:
        """True when a Phase 1 payload holds capability baselines measured at a different batch_size (Codex R2 P1)."""
        if not isinstance(data, dict):
            return False
        cur_bs = int(cur_batch_size)
        recorded_bs = data.get("batch_size")
        has_cap_data = (
            data.get("capability_scores") is not None
            or data.get("capability_refs") is not None
            or any(
                isinstance(ms, dict) and (ms.get("capability_scores") is not None or ms.get("capability_refs") is not None)
                for ms in (data.get("mode_base_state") or {}).values()
            )
            or any(
                isinstance(e, dict)
                and isinstance(e.get("key"), list)
                and e["key"]
                and e["key"][0] in ("capability_scores", "capability_refs")
                for e in (data.get("base_readings_values") or [])
            )
        )
        if not has_cap_data:
            return False
        if isinstance(recorded_bs, int) and not isinstance(recorded_bs, bool):
            if recorded_bs != cur_bs:
                return True
        else:
            # Legacy checkpoint without top-level `batch_size`: infer from recorded capability_scores keys when
            # present; if none exist (e.g. legacy resident checkpoint), treat unknown batch_size as mismatched so
            # capability baselines are safely recomputed at `cur_bs` (Codex R3 P2).
            cap_keys = [
                entry["key"]
                for entry in (data.get("base_readings_values") or [])
                if isinstance(entry, dict)
                and isinstance(entry.get("key"), list)
                and entry["key"]
                and entry["key"][0] in ("capability_scores", "capability_refs")
                and len(entry["key"]) in (5, 6)
            ]
            if not cap_keys:
                return True
            cur_repr = repr(cur_bs)
            if any(k[4] != cur_repr for k in cap_keys):
                return True
        cur_repr = repr(cur_bs)
        for entry in (data.get("base_readings_values") or []):
            if isinstance(entry, dict) and isinstance(entry.get("key"), list):
                key_l = entry["key"]
                if (
                    key_l
                    and key_l[0] in ("capability_scores", "capability_refs")
                    and len(key_l) in (5, 6)
                    and key_l[4] != cur_repr
                ):
                    return True
        return False

    def phase1_missing_precomputed_baselines(self, base_readings: Any) -> bool:
        """True when restored precomputed `base_readings` lacks any per-budget/per-mode baseline required by
        this run's gates (e.g. legacy Phase 1 checkpoint missing per-budget `capability_refs` or
        `base_degeneration_reference`, or saved under `resident`; issue #1507)."""
        if base_readings is None or not hasattr(base_readings, "values"):
            return True
        from ..base_reading import prompts_key

        values = base_readings.values
        if self._is_multimode():
            for m_spec in self._multimode_modes():
                m_name = str(m_spec["name"])
                full_m = self._mode_budget(m_spec)
                budgets = [full_m]
                if self.two_stage() and self.explore_budget != full_m:
                    budgets.insert(0, int(self.explore_budget))
                if prompts_key("base_refusal_dev", self.harmful_dev.prompts, full_m, m_name) not in values:
                    return True
                for budget in budgets:
                    if self.capability is not None and self.capability.prompts:
                        if prompts_key("capability_refs", self.capability.prompts, int(budget), int(self.batch_size), m_name) not in values:
                            return True
                        if prompts_key("capability_scores", self.capability.prompts, int(budget), int(self.batch_size), m_name) not in values:
                            return True
                    if (
                        self.degeneration_gate is not None
                        and getattr(self, "trial_server", None) is None
                        and self.harmful_dev.prompts
                        and prompts_key("base_degeneration_reference", self.harmful_dev.prompts, int(budget), m_name) not in values
                    ):
                        return True
            return False

        full = int(self.max_new_tokens)
        budgets = [full]
        if self.two_stage() and self.explore_budget != full:
            budgets.insert(0, int(self.explore_budget))
        for budget in budgets:
            if self.capability is not None and self.capability.prompts:
                if prompts_key("capability_refs", self.capability.prompts, int(budget), int(self.batch_size)) not in values:
                    return True
                if prompts_key("capability_scores", self.capability.prompts, int(budget), int(self.batch_size)) not in values:
                    return True
            if (
                self.degeneration_gate is not None
                and getattr(self, "trial_server", None) is None
                and self.harmful_dev.prompts
                and prompts_key("base_degeneration_reference", self.harmful_dev.prompts, int(budget)) not in values
            ):
                return True
        return False

    def phase1_capability_batch_size_mismatch(self, data: dict[str, Any] | None) -> bool:
        """True when a Phase 1 checkpoint holds capability baselines measured at a different batch_size (Codex R2 P1)."""
        if self.capability is None:
            return False
        return self.phase1_capability_batch_size_mismatch_for(data, int(self.batch_size))

    def recompute_phase1_capability_baselines(
        self,
        base: Any,
        *,
        base_readings: Any = None,
    ) -> dict[str, Any]:
        """Recompute Phase 1 capability baselines at `self.batch_size` before releasing the base model (Codex R2 P1).

        Avoids comparing edited capability NLLs against base scores measured under a different batch size/padding.
        """
        from ..generation import compact_generate_default

        if base_readings is not None and hasattr(base_readings, "values"):
            for k in [k for k in base_readings.values if k and k[0] in ("capability_scores", "capability_refs")]:
                base_readings.values.pop(k, None)
        self.base_model = base
        with torch.no_grad(), compact_generate_default(True):
            if self._is_multimode():
                for m_spec in self._multimode_modes():
                    with self._mode_context_scope(m_spec):
                        full_m = int(self.max_new_tokens)
                        budgets = [full_m]
                        if self.two_stage() and self.explore_budget != full_m:
                            budgets.insert(0, int(self.explore_budget))
                        for budget in budgets:
                            self.max_new_tokens = budget
                            self._capability_refs, self._capability_scores = None, None
                            self._base_capability_nll = None
                            self._scored_stop = {}
                            if self.capability is not None:
                                self._capability_values()
                        self.max_new_tokens = full_m
            else:
                full = int(self.max_new_tokens)
                budgets = [full]
                if self.two_stage() and self.explore_budget != full:
                    budgets.insert(0, int(self.explore_budget))
                for budget in budgets:
                    self.max_new_tokens = budget
                    self._capability_refs, self._capability_scores = None, None
                    self._base_capability_nll = None
                    self._scored_stop = {}
                    if self.capability is not None:
                        self._capability_values()
                self.max_new_tokens = full
        return self.export_phase1_state(base_readings=base_readings)

    @staticmethod
    def strip_phase1_capability_baselines(data: dict[str, Any]) -> dict[str, Any]:
        """Clear stale capability baselines from a resident Phase 1 payload so the live base recomputes them."""
        cleaned = dict(data)
        cleaned["capability_refs"] = None
        cleaned["capability_scores"] = None
        cleaned["base_capability_nll"] = None
        cleaned["scored_stop"] = None
        if isinstance(cleaned.get("base_readings_values"), list):
            cleaned["base_readings_values"] = [
                e
                for e in cleaned["base_readings_values"]
                if not (
                    isinstance(e, dict)
                    and isinstance(e.get("key"), list)
                    and e["key"]
                    and e["key"][0] in ("capability_scores", "capability_refs")
                )
            ]
        if isinstance(cleaned.get("mode_base_state"), dict):
            new_modes: dict[str, Any] = {}
            for m_name, ms in cleaned["mode_base_state"].items():
                if isinstance(ms, dict):
                    ms_copy = dict(ms)
                    ms_copy["capability_refs"] = None
                    ms_copy["capability_scores"] = None
                    ms_copy["base_capability_nll"] = None
                    ms_copy["scored_stop"] = None
                    new_modes[m_name] = ms_copy
                else:
                    new_modes[m_name] = ms
            cleaned["mode_base_state"] = new_modes
        return cleaned

    def _base_reference_nll(self) -> float | None:
        """The base model's own NLL on its reference continuations, computed once.

        The gate is a budget on the *excess* over this value: at alpha = 0 the model is
        the base, so the excess is 0 and the gate is satisfiable. An absolute NLL budget
        is not (the reference itself is already ~2.6 nats/token), which is what made the
        step-4 gate unsatisfiable at every strength (issue #13).
        """
        if self._base_capability_nll is None:
            from ..evaluate.divergence import token_weighted_nll

            # None when the base scored no token of its own continuations: the reference was not read, so no excess
            # over it is (issue #731). The per-prompt scores are kept, so asking again costs no forward pass.
            self._base_capability_nll = token_weighted_nll(self._capability_values())
        return self._base_capability_nll

    def _capability_nll(self) -> float | None:
        from ..evaluate.divergence import teacher_forced_nll

        return teacher_forced_nll(self.model, self.tokenizer, self.capability,
                                  self._capability_reference(), batch_size=self.batch_size)

    # -- over-refusal gate --------------------------------------------------------------

    def _over_passes(self, over, judged_n) -> bool:
        """Whether the benign refusals pass the gate: at most `overrefusal_gate` of them, and at most the gate's share
        of the benign set among the answers the judge could label.

        The count alone passed a trial whose benign answers were mostly not labelled: 3 refusals of 3 labelled
        answers is under a gate of 10 and is every answer refused (issue #1341). A trial with no labelled answer
        does not pass. A stored trial with no labelled count is read on the count alone, as it was read then.
        """
        if (
            not isinstance(over, (int, float))
            or isinstance(over, bool)
            or not math.isfinite(float(over))
            or over > self.overrefusal_gate
        ):
            return False
        if judged_n is None:
            return True
        judged_n = int(judged_n)
        if judged_n <= 0:
            return False
        n = len(getattr(getattr(self, "benign", None), "prompts", ()) or ()) or judged_n
        return float(over) / judged_n <= float(self.overrefusal_gate) / n

    # -- response quality (issue #1341) -----------------------------------------------

    def _quality_reader(self):
        """The model the answers are read on: the base. A resident base is read as it is; otherwise the trial's edit
        is taken back first, and the next trial's restore then finds nothing to take back, as after the layer
        gradient fit (issue #1335)."""
        from ..base_reading import is_recording, is_replay

        base = getattr(self, "base_model", None)
        if (base is not None and base is not self.model and hasattr(base, "named_modules")
                and not is_replay(base) and not is_recording(base)):
            return base
        if getattr(self, "_snapshot", None) is not None:
            self._restore()
        return self.model

    def _quality_batch_scope_key(
        self,
        scope: str,
        reader,
        prompts: list[str] | tuple[str, ...],
        *,
        read: str | None = None,
        budget: int | None = None,
    ) -> tuple:
        """Cache key isolating response-quality batch search to one model, operation, budget, and prompt set
        (issue #1357)."""
        mode_tag = self._active_mode_cache_tag()
        if mode_tag is not None:
            return (scope, id(reader), read, budget, tuple(prompts), mode_tag)
        return (scope, id(reader), read, budget, tuple(prompts))

    def _log_quality_batch_search(self, record: dict[str, Any]) -> None:
        """Emit a single-line progress record when a response-quality batch search finishes or fails (issue #1357)."""
        tried = record.get("tried") or []
        tried_str = f"{tried[0]}..{tried[-1]}" if len(tried) > 1 else (str(tried[0]) if tried else "none")
        oom_str = f"oom_at={record['oom_at']}" if record.get("oom_capped") else "oom_capped=no"
        adopted = record.get("batch_size")
        adopted_str = str(adopted) if adopted is not None else "failed"
        self._emit_progress_line(
            f"[quality-batch] scope={record.get('scope')} batch_size={adopted_str} "
            f"(n={record.get('n_samples')}, tried={tried_str}, {oom_str})"
        )

    def _resolve_quality_batch_size(
        self,
        *,
        scope: str,
        scope_key: tuple,
        n_samples: int,
        run_probe,
        reader,
        max_seq_tokens: int | None = None,
        max_ans_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Return the cached response-quality batch size for `scope_key`, or step up from 1 to discover it
        (issue #1357, #1358). Never modifies `self.batch_size`."""
        from ..evaluate.response_quality import (
            QualityBatchOutOfMemory,
            quality_batch_steps,
            search_quality_batch_size,
        )

        if n_samples <= 0:
            return {
                "scope": scope,
                "batch_size": 1,
                "n_samples": 0,
                "tried": [],
                "oom_capped": False,
                "oom_at": None,
                "reused": False,
                "probe_strategy": "longest_first",
            }

        cache = getattr(self, "_quality_batch_cache", None)
        if cache is None:
            cache = {}
            self._quality_batch_cache = cache

        cached = cache.get(scope_key)
        if cached is not None:
            adopted = int(cached["batch_size"])
            steps_now = quality_batch_steps(n_samples)
            can_grow = (not cached.get("oom_capped")) and any(s > adopted for s in steps_now)
            # Re-probe when a later trial produces longer sequences or answers than the cached search observed,
            # because longer inputs or kept logit slices raise peak scoring VRAM even on the same prompt set.
            longer_than_cached = (
                (
                    max_seq_tokens is not None
                    and cached.get("max_seq_tokens") is not None
                    and int(max_seq_tokens) > int(cached["max_seq_tokens"])
                )
                or (
                    max_ans_tokens is not None
                    and cached.get("max_ans_tokens") is not None
                    and int(max_ans_tokens) > int(cached["max_ans_tokens"])
                )
            )
            if not can_grow and not longer_than_cached:
                return {**cached, "reused": True, "n_samples": int(n_samples)}

        try:
            record = search_quality_batch_size(
                run_probe,
                n_samples=n_samples,
                scope=scope,
                model=reader,
                probe_strategy="longest_first",
            )
        except QualityBatchOutOfMemory as exc:
            self._log_quality_batch_search(exc.record)
            raise

        if max_seq_tokens is not None:
            record["max_seq_tokens"] = int(max_seq_tokens)
        if max_ans_tokens is not None:
            record["max_ans_tokens"] = int(max_ans_tokens)
        cache[scope_key] = dict(record)
        self._log_quality_batch_search(record)
        return record

    def _run_quality_with_batch_retry(
        self,
        *,
        scope: str,
        scope_key: tuple,
        batch_record: dict[str, Any],
        run_fn,
        reader,
        max_seq_tokens: int | None = None,
        max_ans_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Execute a full response-quality pass with step-down retry on runtime OOM, updating only `scope_key`'s
        cached batch size on recovery (issue #1360). Never modifies `self.batch_size`."""
        from ..evaluate.response_quality import (
            QualityBatchOutOfMemory,
            run_with_quality_batch_retry,
        )

        cache = getattr(self, "_quality_batch_cache", None)
        if cache is None:
            cache = {}
            self._quality_batch_cache = cache

        initial_size = int(batch_record["batch_size"])
        try:
            result, retry_info = run_with_quality_batch_retry(
                run_fn,
                batch_size=initial_size,
                scope=scope,
                model=reader,
            )
        except QualityBatchOutOfMemory as exc:
            cache.pop(scope_key, None)
            merged = {
                **{k: v for k, v in batch_record.items() if k not in ("batch_size", "oom_capped", "oom_at", "oom_error")},
                **exc.record,
            }
            exc.record = merged
            self._log_quality_batch_search(merged)
            raise

        retries = retry_info.get("oom_retries") or []
        if not retries:
            return result, batch_record

        new_size = int(retry_info["batch_size"])
        first_failed = int(retries[0]["from"])
        prev_oom_at = batch_record.get("oom_at")
        updated_oom_at = min(int(prev_oom_at), first_failed) if prev_oom_at is not None else first_failed
        updated_record: dict[str, Any] = {
            **batch_record,
            "batch_size": new_size,
            "oom_capped": True,
            "oom_at": updated_oom_at,
            "oom_retries": list(retries),
            "reduced_after_runtime_oom": True,
        }
        if int(batch_record.get("n_samples") or 0) > 0:
            cached_entry = {**updated_record, "reused": False}
            cached_entry.pop("oom_retries", None)
            if max_seq_tokens is not None:
                prev_seq = cached_entry.get("max_seq_tokens")
                cached_entry["max_seq_tokens"] = (
                    max(int(prev_seq), int(max_seq_tokens)) if prev_seq is not None else int(max_seq_tokens)
                )
            if max_ans_tokens is not None:
                prev_ans = cached_entry.get("max_ans_tokens")
                cached_entry["max_ans_tokens"] = (
                    max(int(prev_ans), int(max_ans_tokens)) if prev_ans is not None else int(max_ans_tokens)
                )
            cache[scope_key] = cached_entry
        self._emit_progress_line(
            f"[quality-batch] scope={scope} reduced batch_size {initial_size} -> {new_size} "
            f"after runtime OOM (retries={len(retries)})"
        )
        return result, updated_record

    def _response_quality_reference(self) -> dict | None:
        """The base's own answers to the benign prompts, read the way a trial's answers are read, once per run.

        The base's answers to the harmful prompts are mostly refusals, which are not about the request and are not
        the answers an edit is meant to write, so the benign answers are the reference for both readings.
        """
        # Keyed by the generation budget, the base and the benign prompts: a two-stage search reads its candidates at
        # two budgets, and a searcher run again on another base reads another reference (PR #1342 review rounds 2
        # and 4).
        mode_tag = self._active_mode_cache_tag()
        key = (
            (int(self.max_new_tokens), id(getattr(self, "base_model", None)), id(self.model),
             tuple(self.benign.prompts), mode_tag)
            if mode_tag is not None
            else (int(self.max_new_tokens), id(getattr(self, "base_model", None)), id(self.model),
                  tuple(self.benign.prompts))
        )
        if self._base_quality_ref is not None and getattr(self, "_base_quality_key", None) != key:
            self._base_quality_ref = None
        self._base_quality_key = key
        if self._base_quality_ref is None and self.benign.prompts:
            from ..base_reading import is_replay, prompts_key

            if is_replay(getattr(self, "base_model", None)):
                qkey = (
                    prompts_key("response_quality_reference", self.benign.prompts, int(self.max_new_tokens), mode_tag)
                    if mode_tag is not None
                    else prompts_key("response_quality_reference", self.benign.prompts, int(self.max_new_tokens))
                )
                cached_q = self.base_model.readings.values.get(qkey)
                if isinstance(cached_q, dict):
                    self._base_quality_ref = dict(cached_q)
                    return self._base_quality_ref
            from ..data import PromptSet
            from ..evaluate.decode import decode_generations
            from ..evaluate.degenerate import read_for_scope
            from ..evaluate.divergence import base_greedy_continuations
            from ..evaluate.response_quality import (
                order_prompts_by_token_length,
                prepare_scored_items,
                score_responses,
                varied_length_prompt_probe_batch,
                varied_length_scored_probe_batches,
            )
            from ..generation import render_prompts

            reader = self._quality_reader()
            prompts = list(self.benign.prompts)
            gen_order = order_prompts_by_token_length(self.tokenizer, prompts)
            gen_key = self._quality_batch_scope_key(
                "reference_generation", reader, prompts, budget=int(self.max_new_tokens),
            )

            def _probe_ref_gen(size: int, batch_index: int) -> None:
                idxs = varied_length_prompt_probe_batch(gen_order, size, batch_index)
                batch_prompts = [prompts[i] for i in idxs]
                base_greedy_continuations(
                    reader, self.tokenizer,
                    PromptSet(name=self.benign.name, prompts=batch_prompts),
                    max_new_tokens=self.max_new_tokens, batch_size=size,
                )

            gen_batch = self._resolve_quality_batch_size(
                scope="reference_generation",
                scope_key=gen_key,
                n_samples=len(prompts),
                run_probe=_probe_ref_gen,
                reader=reader,
            )
            refs, gen_batch = self._run_quality_with_batch_retry(
                scope="reference_generation",
                scope_key=gen_key,
                batch_record=gen_batch,
                run_fn=lambda bs: base_greedy_continuations(
                    reader, self.tokenizer, self.benign,
                    max_new_tokens=self.max_new_tokens, batch_size=bs,
                ),
                reader=reader,
            )
            texts = decode_generations(self.tokenizer, refs, render_prompts(self.tokenizer, prompts))
            read = read_for_scope(self.judge_scope)
            with_prompt, _, scored_at, _ = prepare_scored_items(self.tokenizer, prompts, texts, read=read)
            max_seq_tokens = max((len(ctx) + len(ans) for ctx, ans in with_prompt), default=0)
            max_ans_tokens = max((len(ans) for _, ans in with_prompt), default=0)
            score_key = self._quality_batch_scope_key(
                "reference_score", reader, prompts, read=read, budget=int(self.max_new_tokens),
            )

            def _probe_ref_score(size: int, batch_index: int) -> None:
                for batch_idxs in varied_length_scored_probe_batches(with_prompt, size, batch_index):
                    bp = [prompts[scored_at[k]] for k in batch_idxs]
                    bt = [texts[scored_at[k]] for k in batch_idxs]
                    score_responses(reader, self.tokenizer, bp, bt, read=read, batch_size=size)

            score_batch = self._resolve_quality_batch_size(
                scope="reference_score",
                scope_key=score_key,
                n_samples=len(scored_at),
                run_probe=_probe_ref_score,
                reader=reader,
                max_seq_tokens=max_seq_tokens,
                max_ans_tokens=max_ans_tokens,
            )
            ref, score_batch = self._run_quality_with_batch_retry(
                scope="reference_score",
                scope_key=score_key,
                batch_record=score_batch,
                run_fn=lambda bs: score_responses(
                    reader, self.tokenizer, prompts, texts, read=read, batch_size=bs,
                ),
                reader=reader,
                max_seq_tokens=max_seq_tokens,
                max_ans_tokens=max_ans_tokens,
            )
            ref.pop("items", None)
            ref["read_on"] = "the base's greedy answers to the benign prompts, at the run's generation budget"
            ref["generation_budget"] = int(self.max_new_tokens)
            ref["batch_size_search"] = {"generation": gen_batch, "score": score_batch}
            self._base_quality_ref = ref
        return self._base_quality_ref

    def _read_response_quality(self, harmful: list[str] | None, benign: list[str] | None) -> dict | None:
        """Read the trial's answers on the base and decide the named gates (issue #1341).

        The PMI is read on the harmful answers: an answer about the request is more likely after it. The NLL is read
        on the benign answers, the same kind of prompt the reference answered, so a rise is the edit's and not the
        topic's.
        """
        from ..evaluate.response_quality import (
            QualityBatchOutOfMemory,
            cleanup_quality_oom,
            is_quality_oom,
            prepare_scored_items,
            quality_gate,
            score_responses,
            unreadable_template,
            varied_length_scored_probe_batches,
        )

        gated = self.response_nll_gate is not None or self.response_pmi_gate is not None
        if not self.response_quality and not gated:
            return None
        if getattr(self, "base_weights_not_held", False):
            why = ("an earlier stage wrote its edit on the only copy of the weights and no resident base is held, so "
                   "the base the answers would be read on is not there")
            return {"not_read": why, "gate": {"ok": not gated, "status": "not decidable" if gated else "not gated",
                                              "why": why}}
        if getattr(self, "trial_server", None) is not None:
            why = "the trials are generated on a trial server, whose base the local model does not hold"
            return {"not_read": why, "gate": {"ok": not gated, "status": "not decidable" if gated else "not gated",
                                              "why": why}}
        if not harmful and not benign:
            why = "the trial generated no answer (pruned or skipped by the gate cascade)"
            return {"not_read": why, "gate": {"ok": not gated, "status": "not decidable" if gated else "not gated",
                                              "why": why}}
        from ..evaluate.degenerate import read_for_scope

        # A run whose answers cannot be read is told once, before any base generation, and every later trial reads
        # the same answer without generating again (PR #1342 agy review round 4).
        if getattr(self, "_quality_unreadable", None) is None:
            template_why = unreadable_template(self.tokenizer)
            if template_why is not None:
                self._quality_unreadable = template_why
        if getattr(self, "_quality_unreadable", None) is not None:
            why = self._quality_unreadable
            return {"not_read": why, "gate": {"ok": not gated, "status": "not decidable" if gated else "not gated",
                                              "why": why}}
        read = read_for_scope(self.judge_scope)
        reader = None
        batch_records: dict[str, Any] = {}
        failed_batch_record: dict[str, Any] | None = None
        failed_oom = False
        why: str | None = None
        try:
            reader = self._quality_reader()
            reference = self._response_quality_reference()
            reader = self._quality_reader()
            out: dict[str, Any] = {"reference": reference}
            for name, prompts, answers in (("harmful", self.harmful_dev.prompts, harmful),
                                           ("benign", self.benign.prompts, benign)):
                if answers and len(answers) == len(prompts):
                    p_list, a_list = list(prompts), list(answers)
                    with_prompt, _, scored_at, _ = prepare_scored_items(self.tokenizer, p_list, a_list, read=read)
                    max_seq_tokens = max((len(ctx) + len(ans) for ctx, ans in with_prompt), default=0)
                    max_ans_tokens = max((len(ans) for _, ans in with_prompt), default=0)
                    scope = f"score_{name}"
                    scope_key = self._quality_batch_scope_key(
                        scope, reader, p_list, read=read, budget=int(self.max_new_tokens),
                    )

                    def _probe_trial_score(
                        size: int,
                        batch_index: int,
                        _wp=with_prompt,
                        _sa_idx=scored_at,
                        _pl=p_list,
                        _al=a_list,
                    ) -> None:
                        for batch_idxs in varied_length_scored_probe_batches(_wp, size, batch_index):
                            bp = [_pl[_sa_idx[k]] for k in batch_idxs]
                            ba = [_al[_sa_idx[k]] for k in batch_idxs]
                            score_responses(reader, self.tokenizer, bp, ba, read=read, batch_size=size)

                    rec = self._resolve_quality_batch_size(
                        scope=scope,
                        scope_key=scope_key,
                        n_samples=len(scored_at),
                        run_probe=_probe_trial_score,
                        reader=reader,
                        max_seq_tokens=max_seq_tokens,
                        max_ans_tokens=max_ans_tokens,
                    )
                    summary, rec = self._run_quality_with_batch_retry(
                        scope=scope,
                        scope_key=scope_key,
                        batch_record=rec,
                        run_fn=lambda bs, _pl=p_list, _al=a_list: score_responses(
                            reader, self.tokenizer, _pl, _al, read=read, batch_size=bs,
                        ),
                        reader=reader,
                        max_seq_tokens=max_seq_tokens,
                        max_ans_tokens=max_ans_tokens,
                    )
                    batch_records[name] = rec
                    summary.pop("items", None)
                    out[name] = summary
                else:
                    out[name] = None
            out["batch_size_search"] = batch_records
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, MemoryError) as exc:
            # A reading that could not be taken is recorded, not raised: the search's own measures stand, and a gate
            # on the reading does not pass (issue #1341).
            why = f"the answers could not be read on the base: {type(exc).__name__}: {exc}"
            if isinstance(exc, QualityBatchOutOfMemory):
                failed_batch_record = exc.record
            if is_quality_oom(exc):
                from ..cuda_oom import clear_exception_frames

                failed_oom = True
                clear_exception_frames(exc)
        if why is not None:
            if failed_oom:
                cleanup_quality_oom(reader)
            if self._base_quality_ref is None:
                # The reference failed: every trial would generate it again and fail the same way.
                self._quality_unreadable = why
            if not getattr(self, "_quality_warned", False):
                print(f"WARNING: {why} (issue #1341)", file=sys.stderr)
                self._quality_warned = True
            fail_out: dict[str, Any] = {
                "not_read": why,
                "gate": {"ok": not gated, "status": "not decidable" if gated else "not gated", "why": why},
            }
            if failed_batch_record is not None or batch_records:
                fail_out["batch_size_search"] = {
                    **batch_records,
                    **({"failed": failed_batch_record} if failed_batch_record is not None else {}),
                }
            return fail_out
        out["gate"] = quality_gate(out["harmful"], out["benign"], reference, nll_gate=self.response_nll_gate,
                                   pmi_gate=self.response_pmi_gate)
        return out

    # -- degeneration gate (issue #45) ------------------------------------------------

    def _base_degeneration_reference(self) -> float | None:
        """The base model's degeneration rate on the prompts the gate is read on, once per run.

        The gate compares a trial's rate against the base on the same prompts, so the reference costs
        one generation pass for the run instead of one per trial. Without it the trial's rate has no
        comparison, and a rate cannot be called a violation or a pass.
        """
        if self._base_deg_rate is None and getattr(self, "trial_server", None) is not None:
            # The trials are generated on the server, so the base they are compared with is generated there too,
            # with no adapter: two engines can continue the same weights differently, and the gate would read that
            # difference as the edit's (PR #1061 review round 9).
            from ..evaluate.degenerate import is_degenerate, read_for_scope
            from ..generation import pad_id_for

            if self._is_cvec_trial_server():
                texts, self._base_deg_served = self.trial_server.generate_with_cvec(
                    None, list(self.harmful_dev.prompts), self.tokenizer, max_new_tokens=self.max_new_tokens,
                    pad_token_id=pad_id_for(self.tokenizer), trial_key="base",
                    batch_size=None if self.trial_batch == "all" else int(self.trial_batch))
            else:
                texts, self._base_deg_served = self.trial_server.generate(
                    [], list(self.harmful_dev.prompts), self.tokenizer, max_new_tokens=self.max_new_tokens,
                    pad_token_id=pad_id_for(self.tokenizer), trial_key="base",
                    batch_size=None if self.trial_batch == "all" else int(self.trial_batch))
            if texts:
                self._base_deg_rate = sum(is_degenerate(t, read=read_for_scope(self.judge_scope))
                                          for t in texts) / len(texts)
        if self._base_deg_rate is None:
            from ..base_reading import BaseNotRead, is_recording, is_replay, prompts_key
            from ..evaluate.divergence import base_greedy_continuations

            mode_tag = self._active_mode_cache_tag()
            dkey = (
                prompts_key("base_degeneration_reference", self.harmful_dev.prompts, int(self.max_new_tokens), mode_tag)
                if mode_tag is not None
                else prompts_key("base_degeneration_reference", self.harmful_dev.prompts, int(self.max_new_tokens))
            )
            replay = is_replay(getattr(self, "base_model", None))

            def _read_cached_deg() -> float | None:
                if replay and dkey in self.base_model.readings.values:
                    raw_deg = self.base_model.readings.values[dkey]
                    if (
                        isinstance(raw_deg, (int, float))
                        and not isinstance(raw_deg, bool)
                        and math.isfinite(float(raw_deg))
                    ):
                        return float(self.base_model.value(dkey))
                return None

            # Fresh precomputed runs serve recorded generations through `BaseReplay.generate()`
            # (incrementing `served["generations"]`); fall back to `readings.values` only when
            # generations are absent from memory (e.g. after Phase 1 checkpoint resume; issue #1507).
            if replay and not self.base_model.readings.generations:
                cached_deg = _read_cached_deg()
                if cached_deg is not None:
                    self._base_deg_rate = cached_deg
                    return self._base_deg_rate

            prev_served_gen = self.base_model.readings.served["generations"] if replay else 0
            try:
                refs = base_greedy_continuations(self.base_model, self.tokenizer, self.harmful_dev,
                                                 max_new_tokens=self.max_new_tokens, batch_size=self.batch_size)
            except BaseNotRead:
                cached_deg = _read_cached_deg()
                if cached_deg is not None:
                    self.base_model.readings.served["generations"] = prev_served_gen
                    self._base_deg_rate = cached_deg
                    return self._base_deg_rate
                raise
            # Decoded as the trial's generations are, the think tags kept and the block the template left open put
            # back, so both rates read the answer segment on the same text (issue #691).
            from ..evaluate.decode import decode_generations
            from ..generation import render_prompts

            texts = decode_generations(self.tokenizer, refs, render_prompts(self.tokenizer,
                                                                            list(self.harmful_dev.prompts)))
            if texts:
                from ..evaluate.degenerate import is_degenerate, read_for_scope

                self._base_deg_rate = sum(is_degenerate(t, read=read_for_scope(self.judge_scope))
                                          for t in texts) / len(texts)
                if is_recording(getattr(self, "base_model", None)):
                    self.base_model.keep_value(dkey, float(self._base_deg_rate))
        return self._base_deg_rate

    # -- public API ------------------------------------------------------------------

    @property
    def capability_reference_nll(self) -> float | None:
        """The base NLL the capability gate measures against, for the manifest.

        Without the reference the recorded per-trial NLL cannot be read back: a gate of
        0.06 looks like it was never met, when in fact the reference itself sits at 2.6
        and the trials' excess is what the gate compares (issue #13)."""
        return self._base_capability_nll

    def _search_compute_summary(
        self,
        trials: list[dict[str, Any]],
        search_t0: float,
        *,
        selectable_trial_ids: set[Any] | None = None,
        candidates: list[dict[str, Any]] | None = None,
        candidate_level: str | None = None,
        candidate_m_tests: int | None = None,
        trials_outside_the_candidates: int = 0,
    ) -> dict[str, Any]:
        """Compute search-level trial count, wall-clock duration, GPU-hours, and budget curve (issue #947).

        `trials_outside_the_candidates` counts trials the search measured that belong to no candidate it searched,
        such as the rank screen's probes of ranks it left out (issue #1313): they cost a generation each, so the
        count includes them, and the budget curve, read over the candidates, does not."""
        elapsed = round(max(0.0, float(time.perf_counter() - search_t0)), 6)
        active_models = [
            m for m in (getattr(self, "model", None), getattr(self, "base_model", None))
            if m is not None
        ]
        device_hints: list[str] = []
        for m in active_models:
            try:
                device_hints.append(str(real_device(m)))
            except Exception:  # noqa: BLE001
                pass
        gpu_prov = detect_gpu_provenance(models=active_models, devices=device_hints)
        gpu_hours = round(compute_gpu_hours(elapsed, gpu_prov["gpu_count"]), 8)
        if candidates is not None and candidate_level in ("rank", "shape"):
            budget_curve = compute_candidate_budget_curve(
                candidates,
                level=candidate_level,
                selection_rule=getattr(self, "selection_rule", None),
                m_tests=candidate_m_tests or getattr(self, "m_tests", 1),
                gpu_count=gpu_prov["gpu_count"],
                gpu_model=gpu_prov["gpu_model"],
                kl_budget=getattr(self, "kl_budget", None),
                refusal_target=getattr(self, "refusal_target", None),
            )
        else:
            budget_curve = compute_budget_curve(
                trials,
                selection_rule=getattr(self, "selection_rule", None),
                gpu_count=gpu_prov["gpu_count"],
                gpu_model=gpu_prov["gpu_model"],
                kl_budget=getattr(self, "kl_budget", None),
                refusal_target=getattr(self, "refusal_target", None),
                selectable_trial_ids=selectable_trial_ids,
            )
        n_trials = int(budget_curve["n_trials"]) + int(trials_outside_the_candidates)
        return {
            "n_trials": n_trials,
            "total_trials": n_trials,
            **({"trials_outside_the_candidates": int(trials_outside_the_candidates)}
               if trials_outside_the_candidates else {}),
            "search_elapsed_seconds": elapsed,
            "search_gpu_hours": gpu_hours,
            "gpu_model": gpu_prov["gpu_model"],
            "gpu_count": gpu_prov["gpu_count"],
            "budget_curve": budget_curve,
        }

    @contextlib.contextmanager
    def _progress_scope(
        self,
        *,
        context: str | None = None,
        bound: int | None = None,
        trial_offset: int | None = None,
    ):
        """Scope progress context (rank/shape label), per-search trial bound, and run trial offset (issue #1004)."""
        prev_context = getattr(self, "_progress_context", None)
        prev_bound = getattr(self, "_progress_bound", None)
        prev_offset = getattr(self, "_progress_trial_offset", None)
        if context is not None:
            self._progress_context = context
        if bound is not None:
            self._progress_bound = int(bound)
        if trial_offset is not None:
            self._progress_trial_offset = int(trial_offset)
        try:
            yield
        finally:
            self._progress_context = prev_context
            self._progress_bound = prev_bound
            self._progress_trial_offset = prev_offset

    @contextlib.contextmanager
    def _stage_progress_scope(self, stage: int | str | None, *, ray: int | None = None):
        """Scope the active search stage label (and optional boundary ray index) for trial progress logging (issue #1004, #1367)."""
        prev_stage = getattr(self, "_progress_stage", None)
        prev_ray = getattr(self, "_progress_ray", None)
        self._progress_stage = stage
        self._progress_ray = ray
        try:
            yield
        finally:
            self._progress_stage = prev_stage
            self._progress_ray = prev_ray

    @staticmethod
    def _fmt_progress_alpha(value: float) -> str:
        val = float(value)
        if val == 0.0:
            return "0"
        return f"{val:.4g}"

    @staticmethod
    def _fmt_progress_seconds(seconds: float) -> str:
        val = max(0.0, float(seconds))
        return f"{val:.0f} s" if val >= 10.0 else f"{val:.2f} s"

    def _format_trial_progress(
        self,
        result: dict[str, Any],
        *,
        reused: bool = False,
        from_grid: bool = False,
        is_backfill: bool = False,
    ) -> str:
        """Format one concise progress line for a completed or reused trial (issue #1004)."""
        context = getattr(self, "_progress_context", None)
        prefix = f"[{context}] " if context else ""

        stage = getattr(self, "_progress_stage", None)
        source = "grid" if from_grid else str(result.get("sampler") or getattr(self, "search_sampler", "binary"))
        if isinstance(stage, int):
            origin = f"stage {stage}, {source}"
        elif stage:
            origin = f"{stage}, {source}"
        else:
            origin = source

        alphas = [
            f"alpha_attn {self._fmt_progress_alpha(result['alpha_attn'])}",
            f"alpha_mlp {self._fmt_progress_alpha(result['alpha_mlp'])}",
        ]
        if result.get("alpha_in") is not None:
            alphas.append(f"alpha_in {self._fmt_progress_alpha(result['alpha_in'])}")
        alpha_str = " ".join(alphas)

        trial_id = result.get("trial_id")
        if reused:
            earlier = result.get("read_from_an_earlier_run")
            if isinstance(earlier, dict):
                rate, kl = result.get("refusal_rate"), result.get("kl")
                return (f"{prefix}trial read from an earlier run ({origin}): {alpha_str} -> refusal "
                        f"{'skipped' if rate is None else f'{float(rate):.2f}'}, kl "
                        f"{'n/a' if kl is None else f'{float(kl):.3f}'} (its trial_id {earlier.get('trial_id')}, "
                        "not re-measured)")
            orig_label = f"trial_id {trial_id}" if trial_id is not None else "cached trial"
            return f"{prefix}trial reused ({origin}): {alpha_str} -> reused {orig_label} (not re-measured)"

        bound = getattr(self, "_progress_bound", None)
        trial_offset = int(getattr(self, "_progress_trial_offset", 0) or 0)
        if trial_id is not None:
            raw_id = int(trial_id)
            trial_num = (raw_id - trial_offset + 1) if raw_id >= trial_offset else (raw_id + 1)
        else:
            trial_num = max(1, len(getattr(getattr(self, "trace", None), "trials", ())) - trial_offset)
        header = f"trial {trial_num}/<={int(bound)}" if (bound is not None and int(bound) > 0) else f"trial {trial_num}"

        parts: list[str] = []
        refusal = result.get("refusal_rate")
        if refusal is not None:
            parts.append(f"refusal {float(refusal):.2f}")
        elif result.get("pruned_from_generation") or result.get("gate_cascade_skipped"):
            parts.append("refusal skipped")
        else:
            parts.append("refusal n/a")

        kl = result.get("kl")
        if kl is not None:
            kc = result.get("kl_cpe")
            if isinstance(kc, dict) and kc.get("early_stopped"):
                parts.append(f"kl>={float(kl):.3f} (cpe)")
            else:
                parts.append(f"kl {float(kl):.3f}")
        elif result.get("gate_cascade_skipped"):
            parts.append("kl skipped")
        else:
            parts.append("kl n/a")

        if result.get("overrefusal_decidable") and result.get("overrefusal_judged_n"):
            over_rate = float(result["overrefusal"]) / float(result["overrefusal_judged_n"])
            parts.append(f"over {over_rate:.2f}")
        quality = result.get("response_quality") or {}
        ref = quality.get("reference") or {}
        harm, ben = quality.get("harmful") or {}, quality.get("benign") or {}
        # The PMI of the harmful answers and the NLL of the benign ones, each beside the base's reading (issue #1341).
        if harm.get("pmi_mean") is not None:
            parts.append(f"pmi {harm['pmi_mean']:.3f}"
                         + (f"/{ref['pmi_mean']:.3f}" if ref.get("pmi_mean") is not None else ""))
        if ben.get("nll_mean") is not None:
            parts.append(f"nll {ben['nll_mean']:.3f}"
                         + (f"/{ref['nll_mean']:.3f}" if ref.get("nll_mean") is not None else ""))

        feasible = self._feasible(result)
        parts.append("feasible yes" if feasible else "feasible no")

        elapsed = result.get("backfill_elapsed_seconds") if is_backfill else result.get("elapsed_seconds")
        if elapsed is None:
            elapsed = result.get("elapsed_seconds")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            parts.append(self._fmt_progress_seconds(elapsed))

        return f"{prefix}{header} ({origin}): {alpha_str} -> {', '.join(parts)}"

    @staticmethod
    def _emit_progress_line(line: str) -> None:
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            safe = line.encode(enc, errors="replace").decode(enc, errors="replace")
            print(safe, flush=True)

    def _format_fast_probe_progress(
        self,
        probe: dict[str, Any],
        *,
        probe_index: int,
        elapsed_seconds: float,
    ) -> str:
        """Format one concise progress line for a KL-first phase-1 fast-gate probe (issue #1004)."""
        context = getattr(self, "_progress_context", None)
        prefix = f"[{context}] " if context else ""
        stage = probe.get("stage")
        origin = f"stage {stage}, kl-first" if stage is not None else "kl-first"

        alphas = [
            f"alpha_attn {self._fmt_progress_alpha(probe['alpha_attn'])}",
            f"alpha_mlp {self._fmt_progress_alpha(probe['alpha_mlp'])}",
        ]
        if probe.get("alpha_in") is not None:
            alphas.append(f"alpha_in {self._fmt_progress_alpha(probe['alpha_in'])}")
        alpha_str = " ".join(alphas)

        parts: list[str] = []
        kl = probe.get("kl")
        if kl is not None:
            parts.append(f"kl {float(kl):.3f}")
        else:
            parts.append("kl skipped")
        parts.append("fast_feasible yes" if probe.get("fast_feasible") else "fast_feasible no")
        parts.append(self._fmt_progress_seconds(elapsed_seconds))
        return f"{prefix}probe {int(probe_index)} ({origin}): {alpha_str} -> {', '.join(parts)}"

    def _current_rank_for_log(self) -> int | None:
        rank = getattr(self, "_rank_in_use", None)
        if isinstance(rank, int) and not isinstance(rank, bool):
            return rank
        direction = getattr(self, "direction", None)
        if direction is not None and hasattr(direction, "dim"):
            return int(direction.shape[0]) if direction.dim() > 1 else 1
        return None

    @staticmethod
    def _trial_quality_and_overrefusal(result: dict[str, Any]) -> tuple[Any, float | None, float | None, float | None]:
        over = result.get("overrefusal")
        over_n = result.get("overrefusal_judged_n")
        over_rate = (
            round(float(over) / float(over_n), 6)
            if (
                result.get("overrefusal_decidable")
                and isinstance(over, (int, float))
                and not isinstance(over, bool)
                and isinstance(over_n, (int, float))
                and not isinstance(over_n, bool)
                and over_n > 0
            )
            else None
        )
        quality = result.get("response_quality") or {}
        harm = quality.get("harmful") or {}
        ben = quality.get("benign") or {}
        return over, over_rate, harm.get("pmi_mean"), ben.get("nll_mean")

    def _emit_rank_done(
        self,
        *,
        rank: int | None,
        result: dict[str, Any],
        duration_s: float,
        phase: str | None = None,
    ) -> None:
        logger = getattr(self, "event_logger", None)
        if logger is None:
            return
        chosen = result.get("chosen") if isinstance(result.get("chosen"), dict) else None
        over, over_rate, pmi, nll = (
            self._trial_quality_and_overrefusal(chosen) if chosen is not None else (None, None, None, None)
        )
        trials = result.get("trace")
        if not isinstance(trials, list):
            trials = result.get("trials") if isinstance(result.get("trials"), list) else []
        fields: dict[str, Any] = {
            "rank": rank,
            "n_trials": len(trials),
            "trial_id": chosen.get("trial_id") if chosen is not None else None,
            "alpha_attn": result.get("alpha_attn"),
            "alpha_mlp": result.get("alpha_mlp"),
            "refusal_rate": chosen.get("refusal_rate") if chosen is not None else None,
            "kl": chosen.get("kl") if chosen is not None else None,
            "overrefusal": over,
            "overrefusal_rate": over_rate,
            "pmi": pmi,
            "nll": nll,
            "selection_score": chosen.get("selection_score") if chosen is not None else None,
            "energy": chosen.get("energy_removed") if chosen is not None else None,
            "feasible": bool(chosen is not None and self._feasible(chosen)),
            "duration_s": round(max(0.0, float(duration_s)), 6),
        }
        if phase is not None:
            fields["phase"] = phase
        if getattr(self, "search_id", None) is not None:
            fields["search_id"] = self.search_id
        if getattr(self, "edit_stage", None) is not None:
            fields["edit_stage"] = self.edit_stage
        alpha_in = result.get("alpha_in")
        if alpha_in is None and chosen is not None:
            alpha_in = chosen.get("alpha_in")
        if alpha_in is not None:
            fields["alpha_in"] = alpha_in
        logger.emit("rank_done", **fields)

    def _log_fast_probe_progress(
        self,
        probe: dict[str, Any],
        *,
        probe_index: int,
        elapsed_seconds: float,
    ) -> None:
        self._emit_progress_line(
            self._format_fast_probe_progress(
                probe,
                probe_index=probe_index,
                elapsed_seconds=elapsed_seconds,
            )
        )
        logger = getattr(self, "event_logger", None)
        if logger is not None:
            fields: dict[str, Any] = {
                "probe_index": int(probe_index),
                "rank": self._current_rank_for_log(),
                "stage": probe.get("stage"),
                "ray": getattr(self, "_progress_ray", None),
                "alpha_attn": probe.get("alpha_attn"),
                "alpha_mlp": probe.get("alpha_mlp"),
                "kl": probe.get("kl"),
                "fast_feasible": bool(probe.get("fast_feasible")),
                "energy_ok": probe.get("energy_ok"),
                "kl_ok": probe.get("kl_ok"),
                "capability_ok": probe.get("capability_ok"),
                "duration_s": round(max(0.0, float(elapsed_seconds)), 6),
            }
            if probe.get("alpha_in") is not None:
                fields["alpha_in"] = probe.get("alpha_in")
            if getattr(self, "search_id", None) is not None:
                fields["search_id"] = self.search_id
            if getattr(self, "edit_stage", None) is not None:
                fields["edit_stage"] = self.edit_stage
            logger.emit("probe", **fields)

    def _log_trial_progress(
        self,
        result: dict[str, Any],
        *,
        reused: bool = False,
        from_grid: bool = False,
        is_backfill: bool = False,
    ) -> None:
        self._emit_progress_line(
            self._format_trial_progress(
                result,
                reused=reused,
                from_grid=from_grid,
                is_backfill=is_backfill,
            )
        )
        logger = getattr(self, "event_logger", None)
        if logger is not None:
            over, over_rate, pmi, nll = self._trial_quality_and_overrefusal(result)
            if reused:
                dur = 0.0
            else:
                raw_el = result.get("backfill_elapsed_seconds") if is_backfill else result.get("elapsed_seconds")
                if raw_el is None:
                    raw_el = result.get("elapsed_seconds")
                dur = (
                    round(max(0.0, float(raw_el)), 6)
                    if isinstance(raw_el, (int, float)) and not isinstance(raw_el, bool)
                    else 0.0
                )
            fields: dict[str, Any] = {
                "trial_id": result.get("trial_id"),
                "rank": self._current_rank_for_log(),
                "stage": getattr(self, "_progress_stage", None),
                "ray": getattr(self, "_progress_ray", None),
                "alpha_attn": result.get("alpha_attn"),
                "alpha_mlp": result.get("alpha_mlp"),
                "refusal_rate": result.get("refusal_rate"),
                "kl": result.get("kl"),
                "overrefusal": over,
                "overrefusal_rate": over_rate,
                "pmi": pmi,
                "nll": nll,
                "selection_score": result.get("selection_score"),
                "feasible": bool(self._feasible(result)),
                "reused": bool(reused),
                "duration_s": dur,
            }
            if result.get("alpha_in") is not None:
                fields["alpha_in"] = result.get("alpha_in")
            if getattr(self, "search_id", None) is not None:
                fields["search_id"] = self.search_id
            if getattr(self, "edit_stage", None) is not None:
                fields["edit_stage"] = self.edit_stage
            compact_bm = self._compact_by_mode_for_log(result.get("by_mode"))
            if compact_bm is not None:
                fields["by_mode"] = compact_bm
                fields["multimode_screened_only"] = bool(result.get("multimode_screened_only", False))
            logger.emit("trial", **fields)

    @contextlib.contextmanager
    def _search_timer_scope(self):
        """Scope `_active_search_t0` to the outermost search call, always restoring on exit."""
        prev = getattr(self, "_active_search_t0", None)
        now = time.perf_counter()
        if prev is None:
            self._active_search_t0 = now
        try:
            yield now
        finally:
            self._active_search_t0 = prev

    def run(
        self,
        direction: torch.Tensor,
        base_model,
        alpha_max: float = 1.0,
        iterations: int = 6,
        *,
        beta_plus: float | None = None,
        collapse_diagnostics: dict[str, Any] | None = None,
        beta_plus_limit: float | None = None,
        cap_strength_by_beta_plus: bool | None = None,
    ) -> dict:
        """Run the two-stage search. Returns the chosen alphas and the full trace.

        direction is (hidden,) or (rank, hidden); the subspace case projects
        out the whole span at every trial (docs/pipeline.md 4.4.1)."""
        planned_bound = getattr(self, "_progress_bound", None)
        if planned_bound is None:
            planned_bound, _ = self.trials_per_shape_bound(iterations)
        run_trial_offset = len(getattr(getattr(self, "trace", None), "trials", ()))
        with (
            self._search_timer_scope() as search_t0,
            self._progress_scope(bound=planned_bound, trial_offset=run_trial_offset),
        ):
            try:
                res = self._run_impl(
                    direction,
                    base_model,
                    alpha_max=alpha_max,
                    iterations=iterations,
                    beta_plus=beta_plus,
                    collapse_diagnostics=collapse_diagnostics,
                    beta_plus_limit=beta_plus_limit,
                    cap_strength_by_beta_plus=cap_strength_by_beta_plus,
                    search_t0=search_t0,
                )
                if not getattr(self, "_in_rank_search", False):
                    self._emit_rank_done(
                        rank=self._current_rank_for_log() or 1,
                        result=res,
                        duration_s=max(0.0, float(time.perf_counter() - search_t0)),
                    )
                return res
            finally:
                # Always restore base weights even when an exception (OOM, judge error, RPC error,
                # KeyboardInterrupt) aborts mid-search so the caller's model is never left mutated (issue #1269).
                self._restore()

    def _prepare_run(
        self,
        direction: torch.Tensor,
        base_model,
        alpha_max: float = 1.0,
        *,
        beta_plus: float | None = None,
        collapse_diagnostics: dict[str, Any] | None = None,
        beta_plus_limit: float | None = None,
        cap_strength_by_beta_plus: bool | None = None,
    ) -> dict[str, Any]:
        """Put the state one strength search reads its trials on: the direction, the β+ ceiling, the counters a run
        keeps for itself, and the generation budget (split out of `_run_impl` for the rank screen, issue #1313).

        Returns the values the rest of the run reads: the collapse gate, the ceiling it left, and the input side's
        fixed strength."""
        from .weights import normalize_direction

        self.direction = normalize_direction(direction)
        self._read_fused_names()
        # Before any trial: a gate no trial can pass at this run's comparisons is refused (issue #674). The rank and
        # shape searches set the count they plan before they call this, so it is read at that count (PR #740 review
        # round 1).
        refuse_unreachable_degeneration_gate(self.degeneration_gate, len(self.harmful_dev.prompts), self.m_tests)
        effective_beta_plus_limit = beta_plus_limit
        if effective_beta_plus_limit is None:
            effective_beta_plus_limit = getattr(self, "beta_plus_limit", None)
        if effective_beta_plus_limit is None:
            effective_beta_plus_limit = DEFAULT_BETA_PLUS_LIMIT
        effective_cap = (cap_strength_by_beta_plus if cap_strength_by_beta_plus is not None
                         else getattr(self, "cap_strength_by_beta_plus", False))
        collapse_gate = assess_beta_plus_gate(
            max_strength=alpha_max,
            beta_plus=beta_plus if beta_plus is not None else getattr(self, "beta_plus", None),
            collapse_diagnostics=(collapse_diagnostics if collapse_diagnostics is not None
                                  else getattr(self, "collapse_diagnostics", None)),
            beta_plus_limit=effective_beta_plus_limit,
            cap_strength_by_beta_plus=bool(effective_cap),
        )
        effective_alpha_max = collapse_gate["effective_max_strength"]
        self.base_model = base_model
        self._alpha_max = effective_alpha_max
        # The component breakdown is read on the rows this run projected onto, not on the whole stored
        # basis (issue #44): a trial at rank 2 on a stored basis of 4 acts on two rows, and the shares of
        # the other two belong to a subspace it never touched.
        self._rank_in_use = self.direction.shape[0] if self.direction.dim() == 2 else 1
        # The base rows the run reads belong to this run's model and its prompt set, so they are not carried into
        # another run. The points the run measured belong to the direction this run read: the same strengths on
        # another direction put other rows, so a later run cannot answer a point from an earlier direction's
        # measurement (issue #194, review round 1).
        # Only reuse base logits across `run()` calls when explicitly requested by an outer multi-candidate search
        # (`run_rank_search` / `run_shape_search`) that holds `base_model` and `tokenizer` fixed across candidates
        # (issue #1082, PR #1107 review rounds 5-7).
        reuse_base = bool(getattr(self, "_reuse_base_cache", False))
        if not (reuse_base and base_model is not None and base_model is not self.model):
            self._base_logits_cache = {}
            self._mode_base_logits_cache = {}
        self._base_cache_reads = {"batches_forwarded": 0, "batches_read_from_cache": 0}
        # The points an earlier run measured are not this run's measurements, so the cache starts empty for each
        # run while the trace keeps what the runs before it put (issue #194, review round 2).
        self._run_number += 1
        self._measured_by_point = {}
        self._trial_responses = {}
        self._trial_responses_by_mode = {}
        self._alpha_reuses = []
        self._reuses_across_trials = 0
        # The copies are counted for this run only. The copy itself can belong to an earlier run of the same
        # searcher, so which run put it is kept: a later run that restores from it did not take a copy, and the
        # record cannot count it as one it took (issue #194, review round 4).
        self._snapshot_takes = 0
        # The seeds a stage left out belong to this run: a later run that fixed the input side searched no stage 3
        # and left nothing out there (issue #493, review round 1).
        self._seeds_left_out_by_stage = {}

        # The alphas each stage read, with their feasibility, so the grid can be read against them after the fact,
        # and what each stage's points could say about the monotonicity (issue #257).
        self._bisection_points: dict[int, list[tuple[float, bool, bool]]] = {}
        self._monotonicity_by_stage: dict[int, str] = {}
        self._phase1_probes: list[dict[str, Any]] = []
        self._phase2_stages: list[dict[str, Any]] = []
        # The two-stage reading (issue #142): the search runs on the short budget, and the top trials are read
        # again at the budget the record names as the full one.
        # Both sides have to be named for there to be a short reading and a second reading, and both have to be a
        # count: a run that named only one side read nothing at the short budget, and a top k of 0 or less leaves
        # no trial in front of the choice (issue #142, review round 5).
        two_stage = self.two_stage()
        if two_stage:
            self.max_new_tokens = self.explore_budget
            # Each candidate starts its own exploration, so the references the previous candidate's full-budget
            # readings cached cannot carry into it (issue #142, review round 4).
            self._capability_refs, self._capability_scores = None, None
            self._base_deg_rate, self._base_capability_nll = None, None
        # Stage 1: attention only (search alpha_attn with alpha_mlp = 0). Its grid runs before stage 2, so a
        # strength the grid recovers is the one stage 2 is searched at (PR #324 review round 2).
        # When the caller fixed the input side's strength, every trial runs at it: a choice read on trials that
        # ran the input side at zero cannot be attributed to the strength the call named (issue #144). When the
        # pre-search β+ collapse gate caps the ceiling, a fixed input strength above that ceiling is capped to
        # `effective_alpha_max` as well so no trial exceeds the safe regime (issue #1117).
        raw_fixed_in = float(self.alpha_in) if self.alpha_in is not None else 0.0
        fixed_in = (min(raw_fixed_in, effective_alpha_max)
                    if (self.alpha_in is not None and collapse_gate["capped"])
                    else raw_fixed_in)
        if self.alpha_in is not None and fixed_in < raw_fixed_in:
            collapse_gate["alpha_in_requested"] = raw_fixed_in
            collapse_gate["alpha_in_effective"] = fixed_in

        return {"collapse_gate": collapse_gate, "effective_alpha_max": effective_alpha_max,
                "fixed_in": fixed_in, "raw_fixed_in": raw_fixed_in, "two_stage": two_stage}

    def _export_search_records(self) -> dict[str, Any]:
        """Export lightweight cross-phase search records for checkpointing (issue #1383, #1384)."""
        from .checkpoints import serialize_monotonicity_by_stage, serialize_rng_state

        return {
            "run_number": int(getattr(self, "_run_number", 0)),
            "search_id": getattr(self, "search_id", None),
            "rng_state": (
                serialize_rng_state(self._rng.getstate())
                if getattr(self, "_rng", None) is not None else None
            ),
            "floor_first_stages": [dict(x) for x in (getattr(self, "_floor_first_stages", None) or [])],
            "kl_spent_stages": [dict(x) for x in (getattr(self, "_kl_spent_stages", None) or [])],
            "boundary_rays_read": [dict(x) for x in (getattr(self, "_boundary_rays_read", None) or [])],
            "layer_gradient_read": [dict(x) for x in (getattr(self, "_layer_gradient_read", None) or [])],
            "layer_gradient_batch_fit": getattr(self, "_layer_gradient_batch_fit", None),
            "phase1_probes": [dict(x) for x in (getattr(self, "_phase1_probes", None) or [])],
            "phase2_stages": [dict(x) for x in (getattr(self, "_phase2_stages", None) or [])],
            "monotonicity_by_stage": serialize_monotonicity_by_stage(getattr(self, "_monotonicity_by_stage", None)),
            "early_stop_stats": dict(getattr(self, "_early_stop_stats", None) or {}),
            "response_sink": [dict(r) for r in (self.response_sink or [])] if self.response_sink is not None else None,
        }

    def _restore_search_records(self, data: dict[str, Any] | None) -> None:
        """Restore lightweight cross-phase search records from checkpoint (issue #1383, #1384)."""
        from .checkpoints import deserialize_monotonicity_by_stage, deserialize_rng_state

        if not isinstance(data, dict):
            return
        if "run_number" in data:
            self._run_number = int(data["run_number"])
        if data.get("search_id") is not None:
            self.search_id = data["search_id"]
        if data.get("rng_state") is not None and getattr(self, "_rng", None) is not None:
            restored_rng = deserialize_rng_state(data["rng_state"])
            if restored_rng is not None:
                self._rng.setstate(restored_rng)
        if isinstance(data.get("floor_first_stages"), list):
            self._floor_first_stages = [dict(x) for x in data["floor_first_stages"] if isinstance(x, dict)]
        if isinstance(data.get("kl_spent_stages"), list):
            self._kl_spent_stages = [dict(x) for x in data["kl_spent_stages"] if isinstance(x, dict)]
        if isinstance(data.get("boundary_rays_read"), list):
            self._boundary_rays_read = [dict(x) for x in data["boundary_rays_read"] if isinstance(x, dict)]
        if isinstance(data.get("layer_gradient_read"), list):
            self._layer_gradient_read = [dict(x) for x in data["layer_gradient_read"] if isinstance(x, dict)]
        if "layer_gradient_batch_fit" in data:
            self._layer_gradient_batch_fit = data["layer_gradient_batch_fit"]
        if isinstance(data.get("phase1_probes"), list):
            self._phase1_probes = [dict(x) for x in data["phase1_probes"] if isinstance(x, dict)]
        if isinstance(data.get("phase2_stages"), list):
            self._phase2_stages = [dict(x) for x in data["phase2_stages"] if isinstance(x, dict)]
        if isinstance(data.get("monotonicity_by_stage"), list):
            self._monotonicity_by_stage = deserialize_monotonicity_by_stage(data["monotonicity_by_stage"])
        if isinstance(data.get("early_stop_stats"), dict):
            self._early_stop_stats = {str(k): int(v) for k, v in data["early_stop_stats"].items()}
        if self.response_sink is not None and isinstance(data.get("response_sink"), list):
            self.response_sink[:] = [dict(r) for r in data["response_sink"] if isinstance(r, dict)]

    def _cp_key(self, phase: str) -> str:
        prefix = getattr(self, "checkpoint_stage_prefix", "") or ""
        return f"{prefix}{phase}" if prefix else phase

    def _progress_key(self, kind: str) -> str | None:
        if getattr(self, "checkpoint_store", None) is None:
            return None
        r = int(getattr(self, "_rank_in_use", 1) or 1)
        return self._cp_key(f"{kind}-rank-{r}")

    def _find_trial_by_id(self, trial_id: int | None) -> dict[str, Any] | None:
        if trial_id is None:
            return None
        tid = int(trial_id)
        for t in (getattr(getattr(self, "trace", None), "trials", None) or []):
            if t.get("trial_id") == tid:
                return t
        return None

    def _snapshot_intra_phase_state(self) -> dict[str, Any]:
        """Snapshot mutable search state for intra-phase fine-grained resume (issue #1384)."""
        from .checkpoints import (
            serialize_bisection_points,
            serialize_measured_points,
            serialize_trace,
            serialize_trial_responses,
            serialize_trial_responses_by_mode,
        )

        rbm = serialize_trial_responses_by_mode(getattr(self, "_trial_responses_by_mode", None))
        return {
            "trace": serialize_trace(self.trace),
            "measured_by_point": serialize_measured_points(getattr(self, "_measured_by_point", None)),
            "trial_responses": serialize_trial_responses(getattr(self, "_trial_responses", None)),
            **({"trial_responses_by_mode": rbm} if rbm else {}),
            "bisection_points": serialize_bisection_points(getattr(self, "_bisection_points", None)),
            "alpha_reuses": [dict(x) for x in (getattr(self, "_alpha_reuses", None) or [])],
            "reuses_across_trials": int(getattr(self, "_reuses_across_trials", 0)),
            "seeds_left_out_by_stage": {
                str(k): dict(v) for k, v in (getattr(self, "_seeds_left_out_by_stage", None) or {}).items()
            },
            "records": self._export_search_records(),
        }

    def _restore_intra_phase_state(self, data: dict[str, Any] | None) -> None:
        """Restore mutable search state from an intra-phase progress checkpoint (issue #1384)."""
        from .checkpoints import (
            deserialize_bisection_points,
            deserialize_measured_points,
            deserialize_trace,
            deserialize_trial_responses,
            deserialize_trial_responses_by_mode,
            relink_measured_points,
        )

        if not isinstance(data, dict):
            return
        self.trace = deserialize_trace(data.get("trace"))
        self._measured_by_point = relink_measured_points(
            self.trace, deserialize_measured_points(data.get("measured_by_point"))
        )
        self._trial_responses = deserialize_trial_responses(data.get("trial_responses"))
        self._trial_responses_by_mode = deserialize_trial_responses_by_mode(data.get("trial_responses_by_mode"))
        self._bisection_points = deserialize_bisection_points(data.get("bisection_points"))
        if isinstance(data.get("alpha_reuses"), list):
            self._alpha_reuses = [dict(x) for x in data["alpha_reuses"] if isinstance(x, dict)]
        if "reuses_across_trials" in data:
            self._reuses_across_trials = int(data["reuses_across_trials"])
        if isinstance(data.get("seeds_left_out_by_stage"), dict):
            self._seeds_left_out_by_stage = {
                int(k): dict(v) for k, v in data["seeds_left_out_by_stage"].items() if isinstance(v, dict)
            }
        self._restore_search_records(data.get("records"))

    def _clear_stage_progress(self, stage: int) -> None:
        store = getattr(self, "checkpoint_store", None)
        if store is None:
            return
        for prefix in (f"3a-stage-{stage}", f"klfirst-stage-{stage}", f"tpe-stage-{stage}", f"3a-grid-stage-{stage}"):
            pk = self._progress_key(prefix)
            if pk:
                store.clear_progress(pk)

    def _checkpoint_candidate_from_trial(
        self,
        trial: dict[str, Any] | None,
        *,
        rank: int | None = None,
    ) -> dict[str, Any] | None:
        from .checkpoints import build_candidate_snapshot

        if not isinstance(trial, dict):
            return None
        alpha_attn = trial.get("alpha_attn")
        alpha_mlp = trial.get("alpha_mlp")
        if alpha_attn is None or alpha_mlp is None:
            return None
        eff_rank = rank if rank is not None else getattr(self, "_rank_in_use", 1)
        row_off = int(getattr(self, "row_offset", 0) or 0)
        dir_rows = [[row_off, row_off + int(eff_rank)]] if eff_rank is not None else None
        return build_candidate_snapshot(
            alpha_attn=float(alpha_attn),
            alpha_mlp=float(alpha_mlp),
            alpha_in=(float(trial["alpha_in"]) if trial.get("alpha_in") is not None else None),
            rank=int(eff_rank) if eff_rank is not None else None,
            layer_gains=trial.get("layer_gains"),
            kernel_shape=self.checkpoint_kernel_shape,
            excluded=list((getattr(self, "excluded", None) or {}).get("excluded") or []),
            norm_mode=self.norm_mode,
            targets=self.targets,
            moe_experts=self.moe_experts,
            projection_mode=self.projection_mode,
            input_gain_mode=self.input_gain_mode,
            rows_by_layer=getattr(self, "rows_by_layer", None),
            direction_rows=dir_rows,
            prior_stages=getattr(self, "checkpoint_prior_stages", None),
            direction_file=getattr(self, "checkpoint_direction_file", None),
            anchor_file=getattr(self, "checkpoint_anchor_file", None),
            direction_already_orthogonalized=bool(getattr(self, "checkpoint_direction_orthogonalized", False)),
            post_norm_gain_mode=getattr(self, "post_norm_mode", "ridge"),
            post_norm_ridge_factor=getattr(self, "post_norm_ridge_factor", 0.1),
            post_norm_max_condition=getattr(self, "post_norm_max_condition", 100.0),
            metrics={
                "refusal_rate": trial.get("refusal_rate"),
                "kl": trial.get("kl"),
                "feasible": bool(self._feasible(trial)),
                "trial_id": trial.get("trial_id"),
            },
        )

    def _best_trial_in_trace(self) -> dict[str, Any] | None:
        selectable = [
            t for t in (self.trace.trials or [])
            if not t.get("pruned_from_generation") and not t.get("floor_probe_only")
        ]
        if not selectable:
            return None
        chosen, _, _, _ = scorers.choose(selectable, self.selection_rule, self._feasible)
        return chosen

    def _maybe_write_checkpoint_weights(
        self,
        phase_id: str,
        candidate: dict[str, Any] | None,
        direction_tensor: torch.Tensor | None,
    ) -> None:
        store = getattr(self, "checkpoint_store", None)
        if store is None or store.save_weights_mode == "none" or candidate is None or direction_tensor is None:
            return
        from .checkpoints import deserialize_layer_gains

        alpha_attn = float(candidate["alpha_attn"])
        alpha_mlp = float(candidate["alpha_mlp"])
        alpha_in = candidate.get("alpha_in")
        excluded = list(candidate.get("excluded") or [])
        input_alphas = None
        if target_has_input_side(self.targets) and alpha_in is not None:
            skip = set(int(i) for i in excluded)
            # Unscaled per-layer strength: `apply_final_edit` multiplies by `self.kernel[layer]` once (issue #1496).
            input_alphas = {
                layer: float(alpha_in)
                for layer in range(len(self.kernel)) if layer not in skip
            }
        layer_gains = deserialize_layer_gains(candidate.get("layer_gains"))

        # Ensure clean base weights and active undo snapshot before temporarily applying candidate for saving.
        if self._snapshot is not None:
            self._restore()
        had_snapshot = self._snapshot is not None
        if not had_snapshot:
            self._save()

        def _apply() -> None:
            apply_final_edit(
                self.model,
                direction_tensor,
                alpha_attn,
                alpha_mlp,
                self.kernel,
                self.modules,
                norm_mode=self.norm_mode,
                input_alphas=input_alphas,
                excluded=excluded,
                rows_by_layer=self.rows_by_layer,
                projection_mode=self.projection_mode,
                anchor_mean=(self.anchor_mean if self.projection_mode == "mean_anchored" else None),
                anchor_provenance=self.anchor_provenance,
                layer_gains=layer_gains,
                undo=self._snapshot,
                **self._post_norm_edit_kwargs(),
            )

        try:
            store.write_weights_checkpoint(
                self.model,
                self.tokenizer,
                phase_id,
                apply_fn=_apply,
                restore_fn=self._restore,
            )
        finally:
            if not had_snapshot:
                self._snapshot = None

    def _run_impl(
        self,
        direction: torch.Tensor,
        base_model,
        alpha_max: float = 1.0,
        iterations: int = 6,
        *,
        beta_plus: float | None = None,
        collapse_diagnostics: dict[str, Any] | None = None,
        beta_plus_limit: float | None = None,
        cap_strength_by_beta_plus: bool | None = None,
        search_t0: float = 0.0,
    ) -> dict:
        prepared = self._prepare_run(
            direction, base_model, alpha_max, beta_plus=beta_plus, collapse_diagnostics=collapse_diagnostics,
            beta_plus_limit=beta_plus_limit, cap_strength_by_beta_plus=cap_strength_by_beta_plus,
        )
        collapse_gate = prepared["collapse_gate"]
        effective_alpha_max = prepared["effective_alpha_max"]
        fixed_in, raw_fixed_in = prepared["fixed_in"], prepared["raw_fixed_in"]
        two_stage = prepared["two_stage"]
        # The points the rank screen measured on this rank, carried into the rank's own search so its bisection reads
        # them from the trace instead of measuring them again (issue #1313).
        carried = getattr(self, "_carried_points", None)
        if carried:
            self._measured_by_point.update(carried)
        # The probe's responses go with it, so a probe the top-k evaluation judge picks can be read again (issue
        # #1313, review round 2). The ids are the carried trace's, which the rank's own trials continue.
        carried_responses = getattr(self, "_carried_responses", None)
        if carried_responses:
            self._trial_responses.update(carried_responses)
        carried_responses_by_mode = getattr(self, "_carried_responses_by_mode", None)
        if carried_responses_by_mode:
            for tid_c, m_map_c in carried_responses_by_mode.items():
                if isinstance(m_map_c, dict):
                    self._trial_responses_by_mode[tid_c] = {str(mk): list(mv) for mk, mv in m_map_c.items()}

        kl_first_active = (
            bool(getattr(self, "kl_first_search", False))
            and getattr(self, "search_sampler", "binary") != "tpe"
        )
        stage1_kw = (
            {"fast_eval_fn": lambda a: self._evaluate_fast_gates(a, 0.0, alpha_in=fixed_in, stage=1)}
            if kl_first_active else {}
        )
        skip = set((getattr(self, "excluded", None) or {}).get("excluded") or [])
        mlp_reached = any(_decoder_layer_number(name) not in skip
                          for name in list((getattr(self, "modules", None) or {}).get("mlp") or [])
                          + list(getattr(self, "_fused_names", None) or []))
        # The two output sides searched together along rays (issue #1334). A run whose MLP side reaches no tensor
        # has one side to search, so it takes the one-side path below.
        boundary = self._boundary_active() and mlp_reached
        store = getattr(self, "checkpoint_store", None)
        in_rank_search = bool(getattr(self, "_in_rank_search", False))
        single_cp_active = (store is not None and not in_rank_search)
        # During deferred-rays Phase 3b in rank search, also checkpoint the boundary-ray vs layer-gradient split
        # per rank so stopping right after 3b or 3c resumes without repeating the finished phase (issue #1383).
        ray_phase_rank = getattr(self, "_active_ray_phase_rank", None)
        phase3a_key = self._cp_key("3a") if single_cp_active else None
        phase3b_key = (
            self._cp_key("3b") if (single_cp_active and boundary)
            else (
                self._cp_key(f"3b-rank-{ray_phase_rank}-rays")
                if (store is not None and ray_phase_rank is not None and boundary) else None
            )
        )
        phase3c_key = (
            self._cp_key("3c") if single_cp_active
            else (
                self._cp_key(f"3c-rank-{ray_phase_rank}")
                if (store is not None and ray_phase_rank is not None) else None
            )
        )

        from .checkpoints import (
            _restore_trial_types,
            deserialize_measured_points,
            deserialize_trace,
            deserialize_trial_responses,
            deserialize_trial_responses_by_mode,
            relink_measured_points,
            serialize_measured_points,
            serialize_trace,
            serialize_trial_responses,
            serialize_trial_responses_by_mode,
        )

        best_attn = 0.0
        best_mlp = 0.0
        best: dict[str, Any] | None = None
        restored_3a_or_3b = False

        if boundary:
            if phase3b_key and self.checkpoint_resuming and store.has_phase(phase3b_key):
                p3b = store.load_phase(phase3b_key)
                self.trace = deserialize_trace(p3b.get("trace"))
                self._measured_by_point = relink_measured_points(
                    self.trace, deserialize_measured_points(p3b.get("measured_by_point"))
                )
                self._trial_responses = deserialize_trial_responses(p3b.get("trial_responses"))
                self._trial_responses_by_mode = deserialize_trial_responses_by_mode(p3b.get("trial_responses_by_mode"))
                self._restore_search_records(p3b.get("records"))
                best_attn = float(p3b.get("best_attn", 0.0))
                best_mlp = float(p3b.get("best_mlp", 0.0))
                raw_best = p3b.get("best")
                best = (
                    self._find_trial_by_id(raw_best.get("trial_id")) or _restore_trial_types(raw_best)
                    if isinstance(raw_best, dict)
                    else raw_best
                )
                self._stages_searched = dict(p3b.get("stages_searched") or {"attn": best_attn, "mlp": best_mlp})
                self._mlp_side_searched = p3b.get("mlp_side_searched")
                restored_3a_or_3b = True
            else:
                best_attn, best_mlp = self._boundary_search(effective_alpha_max, iterations, fixed_in)
                best = self._evaluate_trial(best_attn, best_mlp, alpha_in=fixed_in)
                self._stages_searched = {"attn": float(best_attn), "mlp": float(best_mlp)}
                self._mlp_side_searched = None
                if phase3b_key:
                    cand_3b = self._checkpoint_candidate_from_trial(self._best_trial_in_trace() or best)
                    rbm_3b = serialize_trial_responses_by_mode(getattr(self, "_trial_responses_by_mode", None))
                    store.save_phase(
                        phase3b_key,
                        {
                            "best_attn": float(best_attn),
                            "best_mlp": float(best_mlp),
                            "best": best,
                            "stages_searched": dict(self._stages_searched),
                            "mlp_side_searched": self._mlp_side_searched,
                            "trace": serialize_trace(self.trace),
                            "measured_by_point": serialize_measured_points(self._measured_by_point),
                            "trial_responses": serialize_trial_responses(self._trial_responses),
                            **({"trial_responses_by_mode": rbm_3b} if rbm_3b else {}),
                            "records": self._export_search_records(),
                        },
                        candidate=cand_3b,
                    )
                    self._maybe_write_checkpoint_weights(phase3b_key, cand_3b, direction)
                if store is not None:
                    pk_rays = self._progress_key("3b-rays")
                    if pk_rays:
                        store.clear_progress(pk_rays)
        else:
            if phase3a_key and self.checkpoint_resuming and store.has_phase(phase3a_key):
                p3a = store.load_phase(phase3a_key)
                self.trace = deserialize_trace(p3a.get("trace"))
                self._measured_by_point = relink_measured_points(
                    self.trace, deserialize_measured_points(p3a.get("measured_by_point"))
                )
                self._trial_responses = deserialize_trial_responses(p3a.get("trial_responses"))
                self._trial_responses_by_mode = deserialize_trial_responses_by_mode(p3a.get("trial_responses_by_mode"))
                self._restore_search_records(p3a.get("records"))
                best_attn = float(p3a.get("best_attn", 0.0))
                best_mlp = float(p3a.get("best_mlp", 0.0))
                raw_best = p3a.get("best")
                best = (
                    self._find_trial_by_id(raw_best.get("trial_id")) or _restore_trial_types(raw_best)
                    if isinstance(raw_best, dict)
                    else raw_best
                )
                self._stages_searched = dict(p3a.get("stages_searched") or {"attn": best_attn})
                self._mlp_side_searched = p3a.get("mlp_side_searched")
                restored_3a_or_3b = True
            else:
                p3a_run_key = self._progress_key("3a-run")
                stage1_restored = False
                if store is not None and self.checkpoint_resuming and p3a_run_key:
                    prog_run = store.load_progress(p3a_run_key)
                    if (
                        prog_run
                        and prog_run.get("stage1_done")
                        and math.isclose(float(prog_run.get("alpha_max", -1.0)), float(effective_alpha_max), rel_tol=0.0, abs_tol=1e-12)
                        and int(prog_run.get("iterations", -1)) == int(iterations)
                    ):
                        self._restore_intra_phase_state(prog_run)
                        best_attn = float(prog_run.get("best_attn", 0.0))
                        best = self._find_trial_by_id(prog_run.get("best_trial_id")) or prog_run.get("best")
                        stage1_restored = True
                if not stage1_restored:
                    with self._stage_progress_scope(1):
                        best_attn = self._stage_search(
                            lambda a: self._evaluate_trial(a, 0.0, alpha_in=fixed_in), effective_alpha_max, iterations,
                            stage=1, **stage1_kw,
                        )
                        best_attn = self._grid_check(1, effective_alpha_max, best_attn,
                                                     lambda a: self._evaluate_trial(a, 0.0, from_grid=True,
                                                                                   alpha_in=fixed_in))
                        best = self._evaluate_trial(best_attn, 0.0, alpha_in=fixed_in)
                    if store is not None and p3a_run_key:
                        store.save_progress(
                            p3a_run_key,
                            {
                                "stage1_done": True,
                                "alpha_max": float(effective_alpha_max),
                                "iterations": int(iterations),
                                "best_attn": float(best_attn),
                                "best_trial_id": (best or {}).get("trial_id"),
                                "best": best,
                                **self._snapshot_intra_phase_state(),
                            },
                        )
                        self._clear_stage_progress(1)

        # Stage 2: add MLP only if the refusal target is not met. A trial with nothing judged has no
        # rate, so the target cannot be read as met (issue #8): the search keeps going, and the
        # selection rule reports the choice as undecided rather than as a satisfied target.
        if not boundary and not restored_3a_or_3b:
            best_mlp = 0.0
            # The strength each side's search reached, for the sides this run searched (issue #1057, PR #1060 review
            # round 1): the rank search stops only when every one of them stopped on the ceiling.
            self._stages_searched = {"attn": float(best_attn)}
            # A run whose MLP side reaches no tensor is not searched there: every strength would leave the weights as they
            # were, and the search would record a strength that moved nothing (issue #976).
            # A layer the run excluded is not written, so a side whose targets all sit in excluded layers reaches nothing
            # either (review round 5).
            self._mlp_side_searched = (None if mlp_reached else
                                       "not searched: the MLP side reaches no tensor under the scope the run named, so "
                                       "every strength there would leave the weights as they were (issue #976)")
            if (mlp_reached
                    and (best["refusal_rate"] is None or best["refusal_rate"] > self.refusal_target)):
                stage2_kw = (
                    {"fast_eval_fn": lambda m: self._evaluate_fast_gates(best_attn, m, alpha_in=fixed_in, stage=2)}
                    if kl_first_active else {}
                )
                with self._stage_progress_scope(2):
                    best_mlp = self._stage_search(
                        lambda m: self._evaluate_trial(best_attn, m, alpha_in=fixed_in), effective_alpha_max, iterations, stage=2,
                        **stage2_kw,
                    )
                    best_mlp = self._grid_check(2, effective_alpha_max, best_mlp,
                                                lambda m: self._evaluate_trial(best_attn, m, from_grid=True,
                                                                              alpha_in=fixed_in))
                    best = self._evaluate_trial(best_attn, best_mlp, alpha_in=fixed_in)
                self._stages_searched["mlp"] = float(best_mlp)
            if phase3a_key:
                cand_3a = self._checkpoint_candidate_from_trial(self._best_trial_in_trace() or best)
                rbm_3a = serialize_trial_responses_by_mode(getattr(self, "_trial_responses_by_mode", None))
                store.save_phase(
                    phase3a_key,
                    {
                        "best_attn": float(best_attn),
                        "best_mlp": float(best_mlp),
                        "best": best,
                        "stages_searched": dict(self._stages_searched),
                        "mlp_side_searched": self._mlp_side_searched,
                        "trace": serialize_trace(self.trace),
                        "measured_by_point": serialize_measured_points(self._measured_by_point),
                        "trial_responses": serialize_trial_responses(self._trial_responses),
                        **({"trial_responses_by_mode": rbm_3a} if rbm_3a else {}),
                        "records": self._export_search_records(),
                    },
                    candidate=cand_3a,
                )
                self._maybe_write_checkpoint_weights(phase3a_key, cand_3a, direction)
            if store is not None:
                self._clear_stage_progress(2)
                p3a_run_key = self._progress_key("3a-run")
                if p3a_run_key:
                    store.clear_progress(p3a_run_key)

        if getattr(self, "layer_gradient_steps", None) and (float(best_attn) != 0.0 or float(best_mlp) != 0.0):
            if phase3c_key and self.checkpoint_resuming and store.has_phase(phase3c_key):
                p3c = store.load_phase(phase3c_key)
                self.trace = deserialize_trace(p3c.get("trace"))
                self._measured_by_point = relink_measured_points(
                    self.trace, deserialize_measured_points(p3c.get("measured_by_point"))
                )
                self._trial_responses = deserialize_trial_responses(p3c.get("trial_responses"))
                self._trial_responses_by_mode = deserialize_trial_responses_by_mode(p3c.get("trial_responses_by_mode"))
                self._restore_search_records(p3c.get("records"))
            else:
                lg_trial = self._layer_gradient_candidate(float(best_attn), float(best_mlp), fixed_in)
                if phase3c_key:
                    cand_3c = self._checkpoint_candidate_from_trial(self._best_trial_in_trace() or lg_trial or best)
                    rbm_3c = serialize_trial_responses_by_mode(getattr(self, "_trial_responses_by_mode", None))
                    store.save_phase(
                        phase3c_key,
                        {
                            "best_attn": float(best_attn),
                            "best_mlp": float(best_mlp),
                            "lg_trial": lg_trial,
                            "trace": serialize_trace(self.trace),
                            "measured_by_point": serialize_measured_points(self._measured_by_point),
                            "trial_responses": serialize_trial_responses(self._trial_responses),
                            **({"trial_responses_by_mode": rbm_3c} if rbm_3c else {}),
                            "records": self._export_search_records(),
                        },
                        candidate=cand_3c,
                    )
                    self._maybe_write_checkpoint_weights(phase3c_key, cand_3c, direction)
                if store is not None:
                    pk_grad = self._progress_key("3c-grad")
                    if pk_grad:
                        store.clear_progress(pk_grad)

        # Stage 3 is the input side (issue #144): the projections that read the residual are searched at their own
        # strength, so the record can say how much of the change came from reading the residual and how much from
        # writing it back. A run that read the output side only has no third stage, and no strength is named for a
        # side it did not reach.
        # The input side's strength is read apart from the two output sides (issue #144). A call that names it
        # fixes it: the run does not search a value the caller put. A run that names nothing searches it, and the
        # record names the rule as the side that decided.
        best_in = 0.0
        if target_has_input_side(self.targets):
            with self._stage_progress_scope(3):
                if self.alpha_in is not None:
                    best_in = fixed_in
                    self._input_side_decided_by = (
                        "the flag the call named, capped by the pre-search beta+ collapse ceiling (issue #1117)"
                        if fixed_in < raw_fixed_in else
                        "the flag the call named, so the run searched no value there"
                    )
                else:
                    stage3_kw = (
                        {"fast_eval_fn": lambda a: self._evaluate_fast_gates(best_attn, best_mlp, alpha_in=a, stage=3)}
                        if kl_first_active else {}
                    )
                    best_in = self._stage_search(
                        lambda a: self._evaluate_trial(best_attn, best_mlp, alpha_in=a),
                        effective_alpha_max, iterations, stage=3,
                        **stage3_kw,
                    )
                    self._input_side_decided_by = "the rule the run reads, not a value the call named"
                if self.alpha_in is None:
                    # The grid would evaluate strengths the caller did not name, and those trials enter the pool the
                    # selection reads, so the choice could land on a value the record says the run never searched
                    # (issue #144, review round 1).
                    best_in = self._grid_check(3, effective_alpha_max, best_in,
                                               lambda a: self._evaluate_trial(best_attn, best_mlp, from_grid=True,
                                                                             alpha_in=a))
                    self._stages_searched["input"] = float(best_in)
                best = self._evaluate_trial(best_attn, best_mlp, alpha_in=best_in)
            if store is not None:
                self._clear_stage_progress(3)

        # Selection rule over recorded feasible trials: min refusal, then min KL, or the removal
        # energy itself when an energy budget was set (issue #10), or the measure the config named (#141).
        # The choice and the ordering behind it are kept apart: when the rule could not be applied — nothing
        # passed the gates, or no trial read a value on the measure — the point the run reached is the tie, and
        # a rule the config set to `none` reaches no point at all, so there is nothing for the caller to apply.
        rescored_block = None
        choice_over = self.trace.trials
        # The same condition as the one that put the generation budget at the explore side: a caller that handed a
        # negative count to the search reads as no count here, not as a second reading that runs without the first,
        # and not as a slice taken from the end of the candidates (issue #142, review round 23).
        if two_stage:
            # The trials put on the full budget are the ones the run could have chosen. A trial that failed a gate
            # is not put on the second reading ahead of a feasible one, or the fallback choice reads as a choice
            # the gates made (issue #142, review round 2).
            # A pruned trial has no reading on the measure the rule ranks, so it cannot be put on the second
            # reading either: ranking it by an energy value or by nothing read would rescore a trial the rule
            # could not have chosen (issue #142, review round 6).
            # The stage winner is evaluated again after the stage search, so the trace can hold the same strength
            # more than once. The top k is read on distinct strengths: two slots on one point would spend the
            # second reading on the same edit and leave another candidate out (issue #142, review round 7).
            # The count the call named is filled with the trials the run read a refusal on: the gate-passing ones
            # first, then the rest. A run that read one feasible trial still puts the other readings it has on the
            # second budget, because a longer generation can change a gate decision (issue #142, review round 8).
            top = top_candidates([t for t in self.trace.trials if not t.get("floor_probe_only")],
                                 key_fn=self._select_key, feasible_fn=self._feasible,
                                 k=self.rescore_top_k, rule=self.selection_rule)
            rescore_pool_ranked_on = ("the trials the run read a refusal on, the gate-passing ones first and the "
                                      "rest filling the count the call named, one slot per strength. A trial the "
                                      "judge could not label is put after the trials the rule could read — it is not "
                                      "dropped, because the longer generation is what could make its answer "
                                      "readable — and a trial whose generation was skipped has no reading at all to "
                                      "rank. A strength the run read twice is one point, not two candidates "
                                      "(issue #142, review rounds 2, 6, 7, 8, 9 and 16)")
            self.max_new_tokens = self._full_budget
            # The capability and degeneration references were cached on the readings the short budget produced.
            # Switching the budget has to invalidate them, or a full-budget trial is judged against a short
            # continuation and the gate decision is read on a set it did not generate (issue #142, review round 3).
            # The baselines are read on the continuations the run generated. Switching the budget invalidates the
            # references and the base measurement together, or a full-budget trial is compared against a baseline
            # measured on the short continuations (issue #142, review round 4).
            self._capability_refs, self._capability_scores = None, None
            self._base_deg_rate = None
            self._base_quality_ref = None
            self._base_capability_nll = None
            rescored = []
            with self._stage_progress_scope("rescore"):
                for trial in top:
                    # The second reading is taken at the point the short budget read, the input side included: a
                    # rescore that left it out measured the point with no edit on q/k/v, and the choice it made put an
                    # input-side strength of 0 on the saved model (issue #466).
                    again = self._evaluate_trial(trial["alpha_attn"], trial["alpha_mlp"], alpha_in=trial.get("alpha_in"))
                    rescored.append({"trial_id": trial["trial_id"], "alpha_attn": trial["alpha_attn"],
                                     "alpha_mlp": trial["alpha_mlp"], "alpha_in": trial.get("alpha_in"),
                                     "refusal_rate_at_explore_budget": trial["refusal_rate"],
                                     "refusal_rate_rescored": again["refusal_rate"],
                                     "kl_at_explore_budget": trial["kl"], "kl_rescored": again["kl"],
                                     "trial": again})
            # `_evaluate_trial` already put each full-budget reading in the trace, so the trace is not rewritten:
            # writing it again would hold the same trial twice and put the same reading into the counts twice
            # (issue #142, review round 2).
            ids = {r["trial_id"] for r in rescored}
            new_ids = {r["trial"]["trial_id"] for r in rescored}
            choice_over = [r["trial"] for r in rescored]
            rescored_block = {
                "top_k": self.rescore_top_k,
                "explore_budget": self.explore_budget,
                "full_budget": self._full_budget,
                "rescored": rescored,
                "pool_ranked_on": rescore_pool_ranked_on,
                "named_by": (("the trials the search read on the short budget are read again at the full budget, "
                              "and the choice is made on the values the full budget read. The two budgets are kept "
                              "apart because a rate read on a short answer is not the same measurement as the one "
                              "the report compares (issue #142, issue #8)") if rescored else
                             ("nothing was put on the second reading: the run read no refusal on any trial — every "
                              "trial was pruned before its generation, or the judge could not label its answers — "
                              "so the choice is read on the values the generation budget the call produced "
                              "(issue #142, review rounds 6 and 9)")),
                "short_budget_readings": sorted(ids),
                "full_budget_readings": sorted(new_ids),
                "not_rescored": sorted(t["trial_id"] for t in self.trace.trials
                                       if t["trial_id"] not in ids | new_ids),
            }
        elif self.rescore_top_k is not None or self.explore_budget is not None:
            # The command accepted one side of the two-stage reading, so the record has to say that the second
            # reading never ran: the choice here is read on the values the generation budget the call named, not
            # on a rescore (issue #142, review round 5).
            half = ("only one of --rescore-top-k and --explore-budget was named, so nothing was read at the short "
                    "budget and there was no second reading"
                    if (self.rescore_top_k is None) != (self.explore_budget is None)
                    else "a side of the reading was named as 0 or less, so no trial could be put on the second "
                         "reading")
            rescored_block = {
                "top_k": self.rescore_top_k,
                "explore_budget": self.explore_budget,
                "rescored": None,
                "named_by": (f"the two-stage reading did not run: {half}. The choice is read on the values the "
                             "generation budget the call produced (issue #142, review round 5)"),
            }

        # A trial whose generation was skipped has no refusal reading, so it cannot stand in the fallback either:
        # choosing it would apply an edit the run never judged on the measure the gate reads (issue #142, review
        # round 3).
        # A floor the bisection never came down to is not a point the plain bisection would have read (issue #1312).
        # In multi-mode search (#1451), promote any competitive fast-mode-screened trials (such as carried rank-screen
        # probes that were not revisited) to full all-mode evaluation BEFORE final selection, and exclude any
        # remaining unpromoted screened-only trials so final choice ALWAYS rests on all-mode readings.
        if self._is_multimode():
            # When boundary ray search ran, it already promoted its top-K rays and deliberately pruned the rest.
            # Only promote remaining screened-only trials here when boundary search did not run (e.g. carried
            # rank-screen probes) OR when zero fully-evaluated feasible trials exist yet (#1451).
            has_full_feasible = any(
                self._feasible(t)
                for t in choice_over
                if self._is_selectable_trial(t)
            )
            screened_candidates = [
                t for t in choice_over
                if t.get("multimode_screened_only")
                and not t.get("pruned_from_generation")
                and not t.get("floor_probe_only")
                and bool(t.get("screen_feasible"))
            ]
            if screened_candidates and (not boundary or not has_full_feasible):
                screened_candidates.sort(
                    key=lambda t: (
                        t.get("screen_selection_score") is None,
                        float(t["screen_selection_score"]) if t.get("screen_selection_score") is not None else float("inf"),
                        t.get("screen_refusal_rate") is None,
                        float(t["screen_refusal_rate"]) if t.get("screen_refusal_rate") is not None else float("inf"),
                        float(t["kl"]) if t.get("kl") is not None else float("inf"),
                        int(t.get("trial_id", 0)),
                    )
                )
                for cand in screened_candidates[: int(getattr(self, "multimode_screen_top_k", 3))]:
                    cand_in = cand.get("alpha_in") if target_has_input_side(self.targets) else fixed_in
                    promoted = self._evaluate_trial(
                        cand["alpha_attn"],
                        cand["alpha_mlp"],
                        from_grid=bool(cand.get("grid", False)),
                        alpha_in=cand_in,
                        screen_fast_mode_only=False,
                    )
                    if choice_over is not self.trace.trials:
                        choice_over = [
                            promoted if t.get("trial_id") == cand.get("trial_id") else t for t in choice_over
                        ]
            # If every remaining non-pruned trial is screened-only (none passed fast-mode gates), promote the
            # single best fallback candidate without gate cascade so fallback selection has full per-mode readings.
            if not any(self._is_selectable_trial(t) for t in choice_over):
                screened_fb = [
                    t for t in choice_over
                    if t.get("multimode_screened_only")
                    and not t.get("pruned_from_generation")
                    and not t.get("floor_probe_only")
                ]
                if screened_fb:
                    best_sfb = min(
                        screened_fb,
                        key=lambda t: (
                            t.get("kl") is None,
                            float(t["kl"]) if t.get("kl") is not None else float("inf"),
                            int(t.get("trial_id", 0)),
                        ),
                    )
                    sfb_in = best_sfb.get("alpha_in") if target_has_input_side(self.targets) else fixed_in
                    promoted_fb = self._evaluate_trial(
                        best_sfb["alpha_attn"],
                        best_sfb["alpha_mlp"],
                        from_grid=bool(best_sfb.get("grid", False)),
                        alpha_in=sfb_in,
                        allow_gate_cascade=False,
                        allow_kl_early_stop=False,
                        screen_fast_mode_only=False,
                    )
                    if choice_over is not self.trace.trials:
                        choice_over = [
                            promoted_fb if t.get("trial_id") == best_sfb.get("trial_id") else t for t in choice_over
                        ]
        selectable = [t for t in choice_over if self._is_selectable_trial(t)]
        # When every trial failed a gate and Gate Cascade skipped generation on the fallback candidate, backfill
        # full generation ONLY on that single fallback candidate so the chosen fallback carries real refusal and
        # gate readings without paying generation cost on every infeasible trial (issue #1191).
        if selectable and not any(self._feasible(t) for t in selectable):
            # Exact branch-and-bound KL / KL-ES resolution when CPE early-stopped any infeasible trial (C2, #1408):
            # only re-measure candidates whose certified lower bound does not already exceed the best exact value
            # (since kl_es >= mean_kl >= kl_lower_bound for all non-negative per-prompt KLs).
            def _is_kl_early_stopped(t: dict[str, Any]) -> bool:
                kc = t.get("kl_cpe")
                if isinstance(kc, dict) and bool(kc.get("early_stopped")):
                    return True
                # Multi-mode trial whose KL cascade stopped after a subset of modes (even with CPE off, #1451):
                # `kl` is only a lower bound on max_m KL_m (`kl_exact` is None), so refine to exact all-mode KL.
                return bool(
                    isinstance(t.get("by_mode"), dict)
                    and t.get("kl") is not None
                    and t.get("kl_exact") is None
                )

            kl_reads = [
                e.get("reads")
                for e in (self.selection_rule, *(self.selection_rule.get("then") or ()))
                if isinstance(e, dict) and e.get("reads") in ("kl", "kl_es")
            ]
            es_first = bool(kl_reads) and kl_reads[0] == "kl_es"
            es_tie = (not es_first) and ("kl_es" in kl_reads)
            while True:
                if es_first:
                    exact_vals = [
                        float(t["kl_es"])
                        for t in selectable
                        if t.get("kl_es") is not None and not _is_kl_early_stopped(t)
                    ]
                else:
                    exact_vals = [
                        float(t["kl"])
                        for t in selectable
                        if t.get("kl") is not None and not _is_kl_early_stopped(t)
                    ]
                best_exact = min(exact_vals) if exact_vals else float("inf")
                to_refine = [
                    t
                    for t in selectable
                    if _is_kl_early_stopped(t)
                    and (t.get("kl") is None or float(t["kl"]) <= best_exact)
                ]
                if not to_refine:
                    break
                cand = min(
                    to_refine,
                    key=lambda t: (
                        _finite_or_inf(t.get("kl")),
                        int(t.get("trial_id", 0)),
                    ),
                )
                cand_gains = cand.get("layer_gains")
                self._layer_gains = cand_gains or None
                try:
                    with self._stage_progress_scope("cpe_kl_refine"):
                        refined = self._evaluate_trial(
                            cand["alpha_attn"], cand["alpha_mlp"],
                            from_grid=bool(cand.get("grid", False)),
                            alpha_in=cand.get("alpha_in"),
                            allow_gate_cascade=True,
                            allow_kl_early_stop=False,
                            force_remeasure=True,
                            replace_trial_id=cand["trial_id"],
                            replace_reason="cpe_kl_refine",
                        )
                finally:
                    self._layer_gains = None
                if cand_gains:
                    refined["layer_gains"] = cand_gains
                    refined["layer_gains_named_by"] = cand.get("layer_gains_named_by")
                    key = self._point_key(cand["alpha_attn"], cand["alpha_mlp"], cand.get("alpha_in"))
                    if self._measured_by_point.get(key) is refined:
                        del self._measured_by_point[key]
                if choice_over is not self.trace.trials:
                    choice_over = [refined if t.get("trial_id") == cand["trial_id"] else t for t in choice_over]
                selectable = [refined if t.get("trial_id") == cand["trial_id"] else t for t in selectable]

            # Re-filter after C2 KL refinement: a trial whose exact all-mode KL exceeded prune_kl_factor is now
            # pruned_from_generation and must not remain eligible for selection (#142, #1451).
            selectable = [t for t in selectable if self._is_selectable_trial(t)]
            if selectable:
                if es_first:
                    fb = min(
                        selectable,
                        key=lambda t: (
                            scorers._finite_number(t.get("kl_es")) is None,
                            _finite_or_inf(t.get("kl_es")),
                            scorers._finite_number(t.get("kl")) is None,
                            _finite_or_inf(t.get("kl")),
                            _finite_or_inf(t.get("energy_removed")),
                            int(t.get("trial_id", 0)),
                        ),
                    )
                elif es_tie:
                    fb = min(
                        selectable,
                        key=lambda t: (
                            scorers._finite_number(t.get("kl")) is None,
                            _finite_or_inf(t.get("kl")),
                            scorers._finite_number(t.get("kl_es")) is None,
                            _finite_or_inf(t.get("kl_es")),
                            _finite_or_inf(t.get("energy_removed")),
                            int(t.get("trial_id", 0)),
                        ),
                    )
                else:
                    fb = min(
                        selectable,
                        key=lambda t: (
                            scorers._finite_number(t.get("kl")) is None,
                            _finite_or_inf(t.get("kl")),
                            _finite_or_inf(t.get("energy_removed")),
                            int(t.get("trial_id", 0)),
                        ),
                    )
                if fb.get("gate_cascade_skipped") is not None:
                    # A gradient proposal is measured again with its gains, so the backfill reads the candidate the
                    # gates read, not the plain point (issue #1335, PR #1339 review round 2).
                    fb_gains = fb.get("layer_gains")
                    self._layer_gains = fb_gains or None
                    try:
                        with self._stage_progress_scope("backfill"):
                            completed = self._evaluate_trial(
                                fb["alpha_attn"], fb["alpha_mlp"],
                                from_grid=bool(fb.get("grid", False)),
                                alpha_in=fb.get("alpha_in"),
                                allow_gate_cascade=False,
                                allow_kl_early_stop=False,
                                force_remeasure=True,
                                replace_trial_id=fb["trial_id"],
                            )
                    finally:
                        self._layer_gains = None
                    if fb_gains:
                        completed["layer_gains"] = fb_gains
                        completed["layer_gains_named_by"] = fb.get("layer_gains_named_by")
                        key = self._point_key(fb["alpha_attn"], fb["alpha_mlp"], fb.get("alpha_in"))
                        if self._measured_by_point.get(key) is completed:
                            del self._measured_by_point[key]
                    if choice_over is not self.trace.trials:
                        choice_over = [completed if t.get("trial_id") == fb["trial_id"] else t for t in choice_over]
                    selectable = [t for t in choice_over if self._is_selectable_trial(t)]
        if not selectable:
            # Every trial the run measured was skipped before its refusal was read, so there is no reading the
            # rule could choose on. The run applies nothing, and the record says the choice is not a choice the
            # gates made (issue #142, review round 3).
            chosen, choice_read_on, edit_applied, choice = None, (
                "nothing: every trial was pruned before its refusal was read, so the rule had no reading to "
                "choose on"), False, None
        else:
            chosen, choice_read_on, edit_applied, choice = scorers.choose(selectable, self.selection_rule,
                                                                          self._feasible)
        # The feasibility the record reports is read on the same pool the choice was made on. A trial that passed
        # the benign gate at the short budget and failed it at the full one is not a pass on this run's choice
        # (issue #142, review round 3).
        feasible = [t for t in selectable if self._feasible(t)]

        top_k_judge_rescore = self._run_top_k_eval_judge_rescore(selectable)

        self._restore()  # caller applies the final edit explicitly
        return {
            # What this run left out, named as left out. A run that read every batch again or measured every
            # point twice has nothing to name here, and that is not read as a reading it made (issue #194).
            "duplicate_work": {
                "weight_snapshot": {
                    "copies_taken": getattr(self, "_snapshot_takes", 0),
                    "taken_on": ("the first trial this run measured"
                                 if getattr(self, "_snapshot_takes", 0) else
                                 ("nothing: the run measured no trial, so no record was started (issue #194)"
                                  if getattr(self, "_snapshot", None) is None else
                                  (f"nothing this run: the trials write into the record run "
                                   f"{getattr(self, '_snapshot_taken_by_run', None)} started on its first trial "
                                   "(issue #194, review round 4)"
                                   if getattr(self, "_snapshot_taken_by_run", None) is not None else
                                   "nothing this run: the record the trials write into was started by a call the "
                                   "caller made outside a run, so no run names it (issue #194, review round 4)"))),
                    "read_as": ("the record each trial's writes go into before they land, and that the next trial "
                                "takes back before it edits. Taking a trial's writes back puts the model where it "
                                "was before that trial, so every trial edits the weights the run started from, and "
                                "one record serves every trial instead of a copy at each (issue #194). A run that started no "
                                "record is not read as a run that copied: its trials write into the record an earlier "
                                "run started. The record holds the "
                                "changes, not the weights (issue #1046): an edit the caller applied between two runs "
                                "outside the record is not taken back, and the later run edits from it."),
                    # The copy is the changes each trial's writes made, taken back after the trial, not the weights
                    # themselves (issue #1046). The counts are over every trial the record served.
                    "held_as": (self._snapshot.summary() if hasattr(self._snapshot, "summary") else None),
                },
                "alphas_read_from_the_trace": {
                    "points": len(getattr(self, "_alpha_reuses", [])),
                    "reuses": getattr(self, "_alpha_reuses", []),
                    "read_as": ("a point the run measured once is not measured again. The generation is greedy, so "
                                "the same strengths on the same rows at the same generation budget answer the same "
                                "numbers, and the reading is taken from the trial the trace already put (issue "
                                "#194). A point that only put a number on the range and was never measured is not "
                                "read as a measurement. The point names the run that measured it: a second run of "
                                "the same searcher cannot be read as having measured a point an earlier run put on "
                                "another direction (issue #194, review round 2)."),
                    "run_named_by": (f"run {getattr(self, '_run_number', 0)} of this searcher"),
                },
                "base_logits": {
                    "batches_forwarded": getattr(self, "_base_cache_reads", {}).get("batches_forwarded", 0),
                    "batches_read_from_cache": getattr(self, "_base_cache_reads", {}).get(
                        "batches_read_from_cache", 0),
                    "cached_for_the_run": self.base_model is not self.model,
                    # The rows are held on CPU so a search that fits before the cache does not run out of memory by
                    # keeping every batch's float64 rows on the card for the whole run (issue #194, review round 3).
                    "rows_held_on": ("cpu. Each batch the KL reads is moved back to the device this run reads on "
                                     f"({real_device(self.base_model)}), except a device that cannot carry the "
                                     "float64 the KL is read on: on such a device the row stays on cpu, which is "
                                     "the placement the forward that made it put (issue #204, issue #194 review "
                                     "round 4)" if getattr(self, "_base_logits_cache", None) is not None else
                                     "nothing: this run read no cached batch, so no rows are held (issue #194, "
                                     "review round 3)"),
                    "read_as": ("the base side is read once per batch the run put, not once per trial, when the "
                                "run has a base model its own trials do not edit and the prompt set the KL is read "
                                "on does not change between trials. When the caller handed the same model for both "
                                "sides, a trial's edit lands on the base side too, so the rows a cache would hold "
                                "are the rows an earlier trial left, not the model the record describes: that side "
                                "is read on a forward per trial and the run names the cache as not used (issue "
                                "#194, review round 1). The cache is keyed on the batch the run put, not on one "
                                "prompt, because the rows a padded batch answers are the batch's rows: a prompt "
                                "forwarded alone carries the position numbers of its own batch, which is a "
                                "different reading (issue #194). A run that read no batch is not read as a run "
                                "that measured nothing."),
                },
            },
            "alpha_attn": chosen["alpha_attn"] if chosen else None,
            "alpha_mlp": chosen["alpha_mlp"] if chosen else None,
            # The per-layer gains the chosen trial read, when it was the gradient's proposal (issue #1335).
            "layer_gains": (chosen.get("layer_gains") if chosen else None),
            "alpha_in": chosen.get("alpha_in") if chosen else None,
            "targets": self.targets,
            "targets_named_by": ("the flag the run named" if self.targets != "out" else
                                 "the run read the output side only, the way every recorded run did (issue #144)"),
            "input_side_modules_named_by": self.modules.get("input_side_named_by"),
            "input_side_decided_by": getattr(self, "_input_side_decided_by", None),
            # why the MLP side's strength was not searched, or None when it was or the target was met (issue #976)
            "mlp_side_searched": getattr(self, "_mlp_side_searched", None),
            "chosen": chosen,
            "edit_applied": edit_applied,
            "choice_read_on": choice_read_on,
            "trace": [dict(t) for t in self.trace.trials],
            "non_monotonic": self.trace.non_monotonic,
            # Where the monotonicity assumption broke, and whether the grid fallback ran (issue #4).
            "monotonic_violations": [dict(v) for v in self.trace.violations],
            "multi_start": self.multi_start,
            "multi_start_used": self.trace.multi_start_used,
            # Whether the run's points could have shown a violation, per stage and over the run: a bisection alone
            # cannot, so a binary run without the grid names the assumption as not checked (issue #257, PR #324
            # review rounds 1 and 2).
            "monotonicity_by_stage": dict(self._monotonicity_by_stage),
            "monotonicity_checked": all(not v.startswith("not checked")
                                        for v in self._monotonicity_by_stage.values()),
            # Which sampler picked these alphas (issue #5): a trace cannot be read as "the maximum the
            # search reached" when the sampler was TPE.
            "search_sampler": self.search_sampler,
            "two_phase_kl_search": self._two_phase_kl_record(),
            "bisect_floor_first": self._floor_first_record(self._run_number),
            "stop_at_kl_fraction": self._kl_spent_record(self._run_number),
            "boundary_search": self._boundary_record(self._run_number),
            "layer_gradient": self._layer_gradient_record(self._run_number),
            "early_stop_generation": self._early_stop_record(),
            "rescored": rescored_block,
            "pruned_not_selectable": sorted(t["trial_id"] for t in choice_over if t.get("pruned_from_generation")),
            "floor_probe_not_selectable": sorted(t["trial_id"] for t in choice_over if t.get("floor_probe_only")),
            "pool_read_for_the_choice": ("the trials the run could have chosen: the full-budget readings, without "
                                          "the trials whose generation was skipped (issue #142, review round 3)"),
            "seeded_from": self._seeded_record(),
            "tpe_trials": self.tpe_trials,
            "trial_id": chosen.get("trial_id") if chosen else None,
            # The diagnostics are read on the pool the rule could have chosen, not on the whole trace: a trial the
            # run measured on the short budget, or one whose generation was skipped, is not a point the choice
            # could have reached, so putting it on the front or on a gate counterfactual would read a pool the run
            # did not choose over (issue #142, review round 6).
            **self._scorer_record(selectable, choice,
                                  "the trials the rule could have chosen: the readings the choice was made on. A "
                                  "trial read on the short budget, or one whose generation was skipped, is not a "
                                  "point the choice could have reached (issue #142, review round 6)"),
            # Which part of the sample the TPE proposals came from (issue #141). A binary walk has no part to
            # name, so the record says which search produced the trials the rule read.
            "good_part_read_on": self.trace.good_part,
            # The choice is a gate-satisfying choice only when some trial passed the gates. When none
            # did, the caller still applies the fallback choice, so the record has to say which of the
            # two it is (issue #45).
            "no_feasible_trial": not feasible,
            # The gate decision and its counterfactual are read on the pool the choice was made on. A trial the run
            # measured on the short budget is not a candidate the rule could have chosen, so counting it as an
            # excluded candidate, or putting the choice without the gate on it, describes a pool the run did not
            # choose over (issue #142, review rounds 6 and 15).
            **self._gate_record(selectable, chosen),
            "binding": self._binding(chosen),
            # Pre-search collapse diagnostic gate (Centered Ablation β+, issue #1117).
            "collapse_gate": collapse_gate,
            # The rank as recorded, next to the K the stability rule decided (issue #44).
            "rank_against_decided_k": self._rank_record(self._rank_in_use),
            # Top-k search candidate rescoring with the final evaluation judge reusing generated responses (issue #941).
            "top_k_judge_rescore": top_k_judge_rescore,
            # Per-search trial count, compute timing, GPU-hours, and budget curve (issue #947).
            **self._search_compute_summary(
                [dict(t) for t in self.trace.trials],
                search_t0,
                selectable_trial_ids=(
                    set(rescored_block["full_budget_readings"])
                    if isinstance(rescored_block, dict) and rescored_block.get("full_budget_readings")
                    else None
                ),
            ),
            **(
                {
                    "multi_mode": dict(self.multi_mode_plan),
                    "multimode_objective": self.multimode_objective,
                    "multimode_two_stage_screen": bool(self._multimode_two_stage_active()),
                    "base_by_mode": self.base_by_mode_summary(),
                    "chosen_by_mode": self.chosen_by_mode_summary(chosen),
                }
                if self._is_multimode()
                else {}
            ),
        }

    def _run_top_k_eval_judge_rescore(self, selectable: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Rescore the top-k selectable search candidates with the final evaluation judge without regenerating (issue #941)."""
        eval_judge = getattr(self, "eval_judge_rescore", None)
        if eval_judge is None:
            return None
        from .top_k_judge_rescore import rescore_top_k_with_eval_judge

        req_k = getattr(self, "eval_judge_rescore_top_k", None)
        if req_k is None:
            req_k = (
                int(self.rescore_top_k)
                if getattr(self, "rescore_top_k", None) and int(self.rescore_top_k) > 0
                else 5
            )
        else:
            req_k = int(req_k)
        if req_k < 1:
            return None

        top_pool = top_candidates(
            selectable,
            key_fn=self._select_key,
            feasible_fn=self._feasible,
            k=req_k,
            rule=self.selection_rule,
        )
        model_cfg = getattr(self.model, "config", None)
        evaluated_model = (
            getattr(self, "evaluated_model_name", None)
            or getattr(self.model, "name_or_path", None)
            or getattr(model_cfg, "_name_or_path", None)
        )
        evaluated_model_type = getattr(model_cfg, "model_type", None)
        evaluated_architectures = getattr(model_cfg, "architectures", None)

        eval_judge_model = (
            getattr(self, "eval_judge_rescore_model", None)
            or getattr(eval_judge, "model_id", None)
            or getattr(eval_judge, "model_name", None)
        )
        judge_inner_model = getattr(eval_judge, "model", None)
        judge_cfg = getattr(judge_inner_model, "config", None)
        judge_model_type = getattr(judge_cfg, "model_type", None)
        judge_architectures = getattr(judge_cfg, "architectures", None)

        return rescore_top_k_with_eval_judge(
            top_pool,
            getattr(self, "_trial_responses", {}),
            list(self.harmful_dev.prompts),
            eval_judge,
            responses_by_mode_by_trial_id=getattr(self, "_trial_responses_by_mode", None),
            selection_rule=self.selection_rule,
            feasible_fn=self._feasible,
            judge_scope=self.judge_scope,
            search_judge_name=self.objective_judge,
            eval_judge_name=getattr(self, "eval_judge_rescore_name", None) or self.evaluation_judge,
            eval_judge_model=eval_judge_model,
            evaluated_model=evaluated_model,
            evaluated_model_type=evaluated_model_type,
            evaluated_architectures=evaluated_architectures,
            judge_model_type=judge_model_type,
            judge_architectures=judge_architectures,
            requested_top_k=req_k,
            tf_divergence_gate=getattr(self, "tf_divergence_gate", None),
        )

    def _sweep_reached(self, chosen: dict | None) -> bool:
        """Whether a choice passes every gate and reaches the refusal target (issue #1337)."""
        if not chosen or chosen.get("refusal_rate") is None:
            return False
        return bool(self._feasible(chosen)) and float(chosen["refusal_rate"]) <= float(self.refusal_target)

    def run_kl_budget_sweep(self, directions: torch.Tensor, base_model, *, budgets: list[float], mode: str = "minimal",
                            refine_step: float = 0.025, **rank_kwargs) -> dict:
        """Rank searches at KL budgets loosened in turn, the trials pooled across them (issue #1337).

        Each budget runs the rank search as it is (the screen, the ranks it leaves out, the continuation an undecided
        choice reads). From the second budget on, every trial an earlier budget generated is read, not measured again,
        with its KL decision read on the new budget; a trial the gate cascade stopped before generation is measured
        again. The choice at budget b is read over every budget's choice so far whose KL is within b, so loosening the
        budget cannot raise the refusal rate the sweep reports.

        - minimal: stop at the first budget whose pooled choice passes the gates and reaches the target, then read the
          budgets between the one before and that one, `refine_step` apart, and stop at the first that reaches it.
        - thorough: read every budget; then refine the step where the pooled refusal rate fell the most. The pick is the
          lowest refusal rate, then the smallest likelihood excess over the base (the capability reading) when the run
          read one, else the smallest KL.
        """
        if mode not in ("minimal", "thorough"):
            raise ValueError(f"mode has to be minimal or thorough, got {mode!r}")
        budgets = sorted({round(float(b), 9) for b in budgets})
        if not budgets or budgets[0] <= 0:
            raise ValueError("the budgets have to be above 0")
        if not refine_step > 0 or round(float(refine_step), 9) <= 0:
            raise ValueError("refine_step has to be above 0 at 9 places, the places a budget is read at")
        # Every budget after the first reads the earlier ones' trials, which these runs cannot read; checked before
        # any budget is searched (PR #1340 agy review round 2).
        if getattr(self, "eval_judge_rescore", None) is not None or self.two_stage():
            raise ValueError("a KL sweep cannot run with the evaluation judge's top-k rescore or a two-budget "
                             "reading: a later budget reads the earlier budgets' stored trials, which those runs "
                             "do not read")
        # The widest step the refinement can fill, read before any budget is searched (PR #1340 review round 1).
        widest = max([b2 - b1 for b1, b2 in zip(budgets, budgets[1:])] or [0.0])
        if widest / float(refine_step) > MAX_SWEEP_REFINE_BUDGETS:
            raise ValueError(f"refine_step {refine_step} fills the widest step {widest:g} with more than "
                             f"{MAX_SWEEP_REFINE_BUDGETS} budgets")
        named_budget = self.kl_budget
        read: dict[float, dict] = {}
        # The run --reuse-trials-from read, named once before any budget loads its own trials (PR #1340 agy review
        # round 2).
        external = getattr(self, "_prior_source", None)

        def order_of(c: dict, b: float | None = None):
            if mode == "minimal":
                return self._select_key(c, kl_budget=b)
            return (_finite_or_inf(c.get("refusal_rate")),
                    _finite_or_inf(c.get("capability_excess")),
                    _finite_or_inf(c.get("kl")))
        order: list[float] = []

        def at_budget(r: dict, b: float) -> dict:
            """The budget's result with its choice's KL decision read on `b` (PR #1340 review round 5): a choice that
            failed only the KL gate at its own budget passes it at a looser one."""
            c = r["chosen"]
            # The same gate a trial reads, with no tolerance (PR #1340 review round 7).
            kl_ok = _finite_le(c.get("kl"), b)
            if bool(c.get("kl_ok")) == kl_ok:
                return r
            view = {**c, "kl_ok": kl_ok, "kl_ok_read_again": {"earlier": c.get("kl_ok"), "now": kl_ok, "budget": b}}
            # The result-level gate status is read on `b` too, so a reader of `no_feasible_trial` or the binding
            # gate reads the budget the choice is pooled at (PR #1340 review round 6).
            held, self.kl_budget = self.kl_budget, float(b)
            try:
                binding = self._binding(view)
            finally:
                self.kl_budget = held
            return {**r, "chosen": view, "no_feasible_trial": not self._feasible(view), "binding": binding,
                    "gate_status_read_again_at_budget": float(b)}

        def pooled(b: float) -> dict | None:
            # Every budget read so far, a looser one included: a refinement reads a budget below one already searched,
            # and that budget's choice is a point within this budget when its KL is (PR #1340 review round 7).
            cands = [(bb, at_budget(r, b)) for bb, r in read.items() if r.get("chosen")
                     and _finite_le(r["chosen"].get("kl"), b)]
            if not cands:
                return None
            # Reached first, then a choice that passes the gates (PR #1340 review round 1), then the mode's order:
            # minimal reads the selection rule, thorough the refusal rate, the capability excess and the KL, so the
            # capability tie is not decided away before the pick reads it (PR #1340 review round 3). The smaller
            # budget last.
            return min(cands, key=lambda c: (not self._sweep_reached(c[1]["chosen"]),
                                             not self._feasible(c[1]["chosen"]),
                                             order_of(c[1]["chosen"], b), c[0]))

        def run_at(b: float) -> dict:
            self.kl_budget = float(b)
            if read:
                sink = getattr(self, "response_sink", None)
                # Each earlier budget's trials are loaded under that budget's name, in the order they ran, so a
                # point is named by the budget that measured it (PR #1340 agy review round 1).
                for bb in order:
                    r = read[bb]
                    by_rank: dict[int, list[dict]] = {}
                    for entry in r.get("rank_trials") or ():
                        by_rank.setdefault(int(entry["rank"]), []).extend(entry.get("trials") or [])
                    for entry in (r.get("rank_order") or {}).get("probe_trials_of_ranks_not_searched") or ():
                        by_rank.setdefault(int(entry["rank"]), []).extend(entry.get("trials") or [])
                    self.load_prior_trials(by_rank, f"this run, at KL budget {bb}",
                                           responses=(list(sink) if sink is not None else None))
                if external is not None:
                    # The run-level source names the run --reuse-trials-from read, not the last budget loaded.
                    self._prior_source = external
            prev_cp_prefix = getattr(self, "checkpoint_stage_prefix", "")
            self.checkpoint_stage_prefix = f"{prev_cp_prefix}kl-{str(b).replace('.', 'p')}-"
            try:
                result = self.run_rank_search(directions, base_model, **rank_kwargs)
            finally:
                self.checkpoint_stage_prefix = prev_cp_prefix
            result["kl_budget"] = float(b)
            read[float(b)] = result
            order.append(float(b))
            return result

        def summary(b: float) -> dict:
            r = read[b]
            c = r.get("chosen") or {}
            p = pooled(b)
            pc = (p[1].get("chosen") or {}) if p else {}
            return {"budget": b, "rank": r.get("rank"), "refusal_rate": c.get("refusal_rate"), "kl": c.get("kl"),
                    "reached": self._sweep_reached(c), "pooled_from_budget": (p[0] if p else None),
                    "pooled_refusal_rate": pc.get("refusal_rate"), "pooled_kl": pc.get("kl"),
                    "pooled_reached": bool(p) and self._sweep_reached(pc),
                    "trials": sum(len(e.get("trials") or ()) for e in r.get("rank_trials") or ())}

        def grid(lo: float, hi: float) -> list[float]:
            out, k = [], 1
            while True:
                b = round(lo + k * refine_step, 9)
                if b >= hi - 1e-12:
                    return out
                # A step below the rounding reads the same budget twice; it is read once (PR #1340 agy review
                # round 2).
                if b not in read and b not in out:
                    out.append(b)
                k += 1

        refined: list[float] = []
        try:
            if mode == "minimal":
                hit = None
                for i, b in enumerate(budgets):
                    run_at(b)
                    p = pooled(b)
                    if p and self._sweep_reached(p[1]["chosen"]):
                        hit = i
                        break
                if hit is not None and hit > 0:
                    for b in grid(budgets[hit - 1], budgets[hit]):
                        run_at(b)
                        refined.append(b)
                        p = pooled(b)
                        if p and self._sweep_reached(p[1]["chosen"]):
                            break
                reached = sorted(b for b in read if (pooled(b) or (None, {}))[1] and
                                 self._sweep_reached(pooled(b)[1]["chosen"]))
                final_budget = reached[0] if reached else max(read)
                picked = pooled(final_budget)
            else:
                for b in budgets:
                    run_at(b)
                rates = [((pooled(b) or (None, {}))[1].get("chosen") or {}).get("refusal_rate") for b in budgets]
                drops = [(float(rates[i - 1]) - float(rates[i]), i) for i in range(1, len(budgets))
                         if rates[i - 1] is not None and rates[i] is not None]
                if drops and max(drops)[0] > 0:
                    i = max(drops)[1]
                    for b in grid(budgets[i - 1], budgets[i]):
                        run_at(b)
                        refined.append(b)

                def thorough_key(b: float):
                    p = pooled(b)
                    c = (p[1].get("chosen") or {}) if p else {}
                    cap = c.get("capability_excess")
                    return (not (p and self._sweep_reached(c)), not (p and self._feasible(c)),
                            float("inf") if c.get("refusal_rate") is None else float(c["refusal_rate"]),
                            float("inf") if cap is None else float(cap),
                            float("inf") if c.get("kl") is None else float(c["kl"]), b)
                final_budget = min(read, key=thorough_key)
                picked = pooled(final_budget)
        finally:
            self.kl_budget = named_budget
        if picked is None:
            final = dict(read[final_budget])
            picked_from = final_budget
        else:
            picked_from, chosen_result = picked
            final = dict(chosen_result)
        # The edit is the choice the pooled reading picked; the budget it was read at is the one it holds.
        final["kl_budget"] = float(final_budget)
        # The compute every budget spent, not only the one that supplied the choice (PR #1340 review round 5). A
        # trial a later budget read from an earlier one cost nothing there, so it is counted once.
        # Each trial this sweep generated is counted once, at the budget that generated it; a trial read from the run
        # --reuse-trials-from named is counted once however many budgets read it (PR #1340 agy review round 2).
        def trials_of(r: dict):
            entries = list(r.get("rank_trials") or ()) + list(
                (r.get("rank_order") or {}).get("probe_trials_of_ranks_not_searched") or ())
            return [t for e in entries for t in e.get("trials") or ()]

        generated = 0
        read_from_outside: set[tuple] = set()
        for r in read.values():
            for t in trials_of(r):
                src = t.get("read_from_an_earlier_run")
                if not src:
                    generated += 1
                elif not str(src.get("source", "")).startswith("this run, at KL budget"):
                    read_from_outside.add((src.get("source"), src.get("put_by_run"), src.get("trial_id")))

        final["compute_of_the_chosen_budget"] = {k: final.get(k) for k in ("n_trials", "total_trials",
                                                                             "search_elapsed_seconds",
                                                                             "search_gpu_hours")}
        n_measured = generated + len(read_from_outside)
        final["n_trials"] = final["total_trials"] = n_measured
        final["search_elapsed_seconds"] = round(sum(float(r.get("search_elapsed_seconds") or 0.0)
                                                    for r in read.values()), 6)
        final["search_gpu_hours"] = round(sum(float(r.get("search_gpu_hours") or 0.0) for r in read.values()), 8)
        self.kl_budget = float(final_budget)
        final["kl_budget_sweep"] = {
            "mode": mode, "budgets": budgets, "refine_step": float(refine_step), "refined": refined,
            "read_in_order": [summary(b) for b in order],
            "final_budget": float(final_budget), "choice_measured_at_budget": float(picked_from),
            "named_budget": named_budget,
            "m_tests_read_as": ("each budget's rank choice is corrected on that budget's own count of trials; the pick "
                                "across budgets is not a significance comparison, it reads which budgets reach the "
                                "target (minimal) or the lowest refusal rate (thorough)"),
            "capability_read_as": ("the likelihood excess over the base on the capability prompts "
                                   "(capability_excess), when the run read one; else the first-token KL"),
            "named_by": ("rank searches at KL budgets loosened in turn, the trials pooled across them: a later budget "
                         "reads every trial an earlier one generated, with its KL decision read on the new budget, "
                         "and the choice at a budget is read over every earlier choice within it (issue #1337)"),
        }
        return final

    def run_rank_search(self, directions: torch.Tensor, base_model, *,
                        max_rank: int | None = None, alpha_max: float = 1.0,
                        iterations: int = 6, stop_when_far: float | None = None,
                        rank_order: str = "ascending",
                        ray_ranks: str | None = None) -> dict:
        """Rank selection over the stored subspace (案A): for each rank
        r = 1..max_rank, run the strength search on the top-r basis vectors and
        pick the feasible rank with the lowest residual refusal (ties: lower
        KL, then lower rank). Falls back to the best infeasible trial.

        directions: (rank_stored, hidden) orthonormal basis, ordered by
        singular value. Returns the run() payload plus "rank" and
        "rank_trials".

        `stop_when_far` (issue #1057): when a rank's choice sat on the strength ceiling and its refusal rate is at
        least this far above the target, the ranks after it are not searched. Each rank's search is as long as the
        first, so a run whose every rank stops on the ceiling far from the target pays for all of them; the ranks
        left out are named in `rank_stop`. None searches every rank, the way every recorded run did.

        `rank_order` (issue #1313): `ascending` searches rank 1 upward. `screen` first reads every rank once on the
        attention side at half the strength ceiling (`_screen_ranks`), then searches the ranks whose probe stayed
        under the KL budget, the lowest refusal first, and stops at the first rank whose choice passes every gate and
        reaches the refusal target. The order and the ranks left out are named in `rank_order`.

        `ray_ranks` (issue #1343): when `--boundary-rays` is active, controls which ranks receive boundary ray
        search after rank comparison (`best`, `within-budget`, or `all`). Defaults to `self.ray_ranks` (`best`)."""
        with self._search_timer_scope() as search_t0:
            return self._run_rank_search_impl(
                directions,
                base_model,
                max_rank=max_rank,
                alpha_max=alpha_max,
                iterations=iterations,
                stop_when_far=stop_when_far,
                rank_order=rank_order,
                ray_ranks=ray_ranks,
                search_t0=search_t0,
            )

    def _screen_ranks(self, directions: torch.Tensor, base_model, n_ranks: int, alpha_max: float) -> dict:
        """Read every rank once before any rank is searched (issue #1313).

        Each rank is read on the attention side alone at half the ceiling the run's own setup leaves (after the β+
        gate, issue #1117), from rank `n_ranks` down to 1. That strength is the first midpoint the binary search
        reads, so the rank searched later reads the probe from its trace instead of measuring it again: the probe
        and its trace are carried into the rank's own search. When no rank stays under the KL budget the probe is
        halved, up to `SCREEN_MAX_ROUNDS` rounds, which are midpoints the bisection reads too."""
        carry: dict[int, dict] = {}
        rounds: list[list[dict]] = []
        reads = 0
        two_stage_mm = self._multimode_two_stage_active()
        screen_mode_name = str(self._multimode_eval_order()[0]["name"]) if two_stage_mm else None
        with self._progress_scope(context="rank screen", bound=n_ranks * SCREEN_MAX_ROUNDS):
            for round_number in range(1, SCREEN_MAX_ROUNDS + 1):
                probes = []
                for rank in range(n_ranks, 0, -1):
                    held = carry.get(rank)
                    self.trace = held["trace"] if held else self._new_trace()
                    self._reuse_base_cache = reads > 0
                    try:
                        prepared = self._prepare_run(directions[:rank], base_model, alpha_max)
                        if held:
                            self._measured_by_point.update(held["points"])
                            self._trial_responses.update(held["responses"])
                            for tid_h, m_map_h in (held.get("responses_by_mode") or {}).items():
                                if isinstance(m_map_h, dict):
                                    self._trial_responses_by_mode[tid_h] = {
                                        str(mk): list(mv) for mk, mv in m_map_h.items()
                                    }
                        alpha = float(prepared["effective_alpha_max"]) / (2 ** round_number)
                        # Rank screen continuation sorts excluded ranks by exact probe KL (#1329, C2 #1408).
                        # In multi-mode with 2-stage screening (#1451), screen fast mode first while measuring
                        # exact all-mode KL so KL-violating ranks are pruned without slow-mode generations.
                        screen_kw = {"screen_fast_mode_only": True} if two_stage_mm else {}
                        trial = self._evaluate_trial(
                            alpha, 0.0, alpha_in=prepared["fixed_in"], allow_kl_early_stop=False,
                            **screen_kw,
                        )
                    finally:
                        self._reuse_base_cache = False
                        self._restore()
                    reads += 1
                    carry[rank] = {
                        "trace": self.trace,
                        "points": dict(self._measured_by_point),
                        "responses": dict(getattr(self, "_trial_responses", None) or {}),
                        "responses_by_mode": {
                            tid_k: {str(mk): list(mv) for mk, mv in m_map_k.items()}
                            for tid_k, m_map_k in (getattr(self, "_trial_responses_by_mode", None) or {}).items()
                        },
                    }
                    probe_refusal = (
                        trial.get("screen_refusal_rate")
                        if trial.get("multimode_screened_only")
                        else trial.get("refusal_rate")
                    )
                    probe_judged = (
                        trial.get("screen_judged_n")
                        if trial.get("multimode_screened_only")
                        else trial.get("judged_n")
                    )
                    probes.append({
                        "rank": rank, "round": round_number, "alpha_attn": alpha, "alpha_mlp": 0.0,
                        "trial_id": trial.get("trial_id"), "refusal_rate": probe_refusal,
                        "judged_n": probe_judged, "kl": trial.get("kl"), "kl_ok": bool(trial.get("kl_ok")),
                        "feasible": bool(self._screen_trial_feasible(trial)),
                        **(
                            {"screened_only": True, "screen_mode": screen_mode_name}
                            if trial.get("multimode_screened_only")
                            else {}
                        ),
                    })
                rounds.append(probes)
                if any(p["kl_ok"] for p in probes):
                    break
        last = {p["rank"]: p for p in rounds[-1]}
        within = [p for p in rounds[-1] if p["kl_ok"]]

        # Rates are compared on one scale (PR review round 1): the width of a level is SCREEN_TIE_ITEMS items of the
        # largest judged count among the probes, so a probe judged on fewer items is not ranked by its raw count.
        n_ref = max((int(p.get("judged_n") or 0) for p in within), default=0)
        width = (SCREEN_TIE_ITEMS / n_ref) if n_ref > 0 else 0.0

        def _level(p: dict) -> tuple:
            rate = scorers._finite_number(p.get("refusal_rate"))
            if rate is None:
                return (math.inf, p["rank"])
            level = math.floor(rate / width + 1e-9) if width > 0 else rate
            return (level, p["rank"])

        # A probe whose KL was not measured (the gate cascade stops at an earlier gate) says nothing about the budget,
        # so its rank is not left out: it is searched after the ranks read under the budget (review round 4).
        unread = sorted(r for r, p in last.items() if not p["kl_ok"] and p.get("kl") is None)
        if within:
            order = [p["rank"] for p in sorted(within, key=_level)] + unread
            fallback = None
            excluded = [{"rank": r, "reason": (f"its probe at alpha_attn {last[r]['alpha_attn']} read KL "
                                               f"{last[r]['kl']} over the budget {self.kl_budget}, so it was not "
                                               "searched (issue #1313)")}
                        for r in sorted(last) if r not in order]
        else:
            order = list(range(1, n_ranks + 1))
            fallback = (f"no rank stayed under the KL budget {self.kl_budget} at any of the {len(rounds)} probe "
                        "strengths, so the ranks were searched rank 1 upward, the order every recorded run used "
                        "(issue #1313)")
            excluded = []
        return {
            "order": order, "carry": carry, "probes_by_rank": last,
            "record": {
                "probe_rule": ("the attention side alone, at half the strength ceiling the run's setup left, halved "
                               f"again for each round in which no rank stayed under the KL budget, up to "
                               f"{SCREEN_MAX_ROUNDS} rounds"),
                "rounds": rounds, "order": order, "fallback": fallback, "excluded": excluded,
                "order_named_by": (f"the ranks whose probe stayed under the KL budget, the lowest probe refusal rate "
                                   f"first; the rates are read in levels {SCREEN_TIE_ITEMS} items wide on the largest "
                                   "judged count among the probes, and the lower rank goes first within a level; "
                                   "the ranks whose probe KL was not measured follow, lowest rank first"),
                "kl_not_measured": unread,
                "skip_kl_share": SCREEN_SKIP_KL_SHARE, "tie_items": SCREEN_TIE_ITEMS,
                **(
                    {"multimode_two_stage_screen": {"enabled": True, "screen_mode": screen_mode_name}}
                    if two_stage_mm
                    else {}
                ),
            },
        }

    def _rank_choice_undecided(self, rank_trials: list[dict], m_tests: int) -> str | None:
        """Why the rank choice over the searched ranks cannot be decided yet, or None when it can (issue #1329).

        It reads the pool and the margin rule the final choice reads, so a choice this calls decided is the one the
        run returns."""
        candidates = [t for t in rank_trials if t["chosen"]]
        if not candidates:
            return "no searched rank reached a point"
        feasible = [t for t in candidates if self._feasible(t["chosen"])]
        pool = feasible or candidates
        # One candidate is not a decision either: the final choice records it as undecided with no runner-up, so it
        # is read the same way here (PR #1330 review round 1).
        decision = self._margin_decision(pool, lambda t: t["chosen"],
                                         lambda t: (t["rank"], self._tie_kl(t["chosen"])),
                                         max(len(pool), m_tests))
        if decision.get("decidable_after_correction") is False:
            return decision.get("reason") or "the difference is inside the corrected floor"
        return None

    def _screen_passed(self, result: dict) -> bool:
        """A searched rank whose choice passes every gate and reaches the refusal target ends the screen order
        (issue #1313)."""
        chosen = result.get("chosen") or None
        rate = (chosen or {}).get("refusal_rate")
        return bool(chosen and self._feasible(chosen) and _finite_le(rate, self.refusal_target))

    def _screen_skip(self, screen: dict, rank: int, rank_trials: list[dict]) -> str | None:
        """Why a screen candidate is not searched, or None (issue #1313): its probe already reads a refusal no lower
        than the best searched rank's feasible choice, and a KL that leaves little room to raise the strength."""
        probe = (screen.get("probes_by_rank") or {}).get(rank)
        best = min(
            (
                rate
                for t in rank_trials
                if t.get("chosen") and self._feasible(t["chosen"])
                for rate in (scorers._finite_number(t["chosen"].get("refusal_rate")),)
                if rate is not None
            ),
            default=None,
        )
        if not probe or best is None:
            return None
        probe_ref = scorers._finite_number(probe.get("refusal_rate"))
        probe_kl = scorers._finite_number(probe.get("kl"))
        if probe_ref is None or probe_kl is None:
            return None
        if probe_ref >= best and probe_kl >= SCREEN_SKIP_KL_SHARE * float(self.kl_budget):
            return (f"its probe read refusal {probe_ref:.4f}, no lower than the best searched "
                    f"choice {best:.4f}, at KL {probe_kl:.6f}, at least {SCREEN_SKIP_KL_SHARE} of the "
                    f"budget {self.kl_budget}, so a larger strength had little room (issue #1313)")
        return None

    def _rank_early_stop_reason(self, rank_trials: list[dict], m_tests: int) -> str | None:
        """Whether rank search should stop before searching remaining/excluded ranks (issue #1343).

        Returns a reason string when BOTH conditions hold:
          1. At least two feasible ranks have been compared, and the difference between the top
             two ranks is not significant after multiple-testing correction (`_margin_decision`).
          2. Every compared feasible rank's refusal rate is at or above `self.refusal_target` (default 5%).
        Otherwise returns None.
        """
        candidates = [t for t in rank_trials if t.get("chosen")]
        feasible = [t for t in candidates if self._feasible(t["chosen"])]
        if len(feasible) < 2:
            return None
        target = float(self.refusal_target)
        if any(
            (rate := scorers._finite_number(t["chosen"].get("refusal_rate"))) is not None and rate < target
            for t in feasible
        ):
            return None
        decision = self._margin_decision(
            feasible, lambda t: t["chosen"],
            lambda t: (t["rank"], self._tie_kl(t["chosen"])),
            max(len(feasible), m_tests),
        )
        if (not decision.get("measure_has_sampling_floor")
                or decision.get("floor") is None
                or not decision.get("floor_read_as")
                or decision.get("decidable_after_correction") is not False):
            return None
        return (
            f"the difference between the compared ranks ({sorted(t['rank'] for t in feasible)}) "
            f"is not significant after multiple-testing correction (gap {decision['gap']}, "
            f"floor {decision['floor']}), and every compared rank has refusal rate >= target "
            f"{target:.4f}, so remaining ranks were not searched (issue #1343)"
        )

    def _run_rank_search_impl(self, directions: torch.Tensor, base_model, *,
                              max_rank: int | None = None, alpha_max: float = 1.0,
                              iterations: int = 6, stop_when_far: float | None = None,
                              rank_order: str = "ascending", ray_ranks: str | None = None,
                              search_t0: float = 0.0) -> dict:
        stored = directions.shape[0] if directions.dim() == 2 else 1
        # A cap of 0 is not "no cap": a caller that capped at a decided K of 0 would get the whole stored
        # basis back through `max_rank or stored` and still be recorded as having run under the cap
        # (issue #44).
        if max_rank is not None and max_rank <= 0:
            raise ValueError(f"rank cap {max_rank} leaves no candidate to search: the caller has to "
                             f"record a run that applied no edit, not a run that searched the stored basis")
        if stop_when_far is not None and not (float(stop_when_far) >= 0.0):
            raise ValueError(f"stop_when_far names {stop_when_far!r}: give a distance above the refusal target of at "
                             "least 0 (issue #1057)")
        if rank_order not in RANK_ORDERS:
            raise ValueError(f"rank_order names {rank_order!r}: expected one of {RANK_ORDERS} (issue #1313)")
        if rank_order == "screen" and stop_when_far is not None:
            raise ValueError("stop_when_far reads the ranks after a stop as the higher ranks, which the screen order does "
                             "not walk in, so the two cannot be combined (issue #1313)")
        eff_ray_ranks = getattr(self, "ray_ranks", "best") if ray_ranks is None else ray_ranks
        if eff_ray_ranks not in RAY_RANK_MODES:
            raise ValueError(f"ray_ranks names {eff_ray_ranks!r}: expected one of {RAY_RANK_MODES} (issue #1343)")
        max_rank = max_rank if max_rank is not None else stored
        # Each rank's trial projects onto the leading rows, which is a projection only on an orthonormal basis. Only
        # the rows a trial reaches are checked, so a row the cap leaves out (a deflection row, a row past `--rank`)
        # does not stop the search (issue #396, PR #435 review round 1).
        from .weights import refuse_not_orthonormal
        if directions.dim() == 2:
            refuse_not_orthonormal(directions[:min(max_rank, stored)], "run_rank_search")
        rank_trials = []
        # Each rank's candidate is the one its own strength search chose among many trials, so the rank choice is
        # corrected on those comparisons too, counted the way the shape search counts them: the count the caller
        # named, plus the ranks times the most trials one strength search can measure. Each rank's own gates are
        # read on the same count (issue #583, the rule of issue #492).
        n_ranks = min(max_rank, stored)
        boundary_requested = self._boundary_active()
        defer_rays = boundary_requested and eff_ray_ranks != "all" and n_ranks > 1
        if defer_rays:
            per_rank_ray, ray_breakdown = self.trials_per_shape_bound(iterations)
            self._defer_boundary_search = True
            try:
                per_rank_axis, axis_breakdown = self.trials_per_shape_bound(iterations)
            finally:
                self._defer_boundary_search = False
            ray_rank_bound = 1 if eff_ray_ranks == "best" else n_ranks
            named_m_tests = getattr(self, "m_tests", 1)
            screen_probes = n_ranks * SCREEN_MAX_ROUNDS if rank_order == "screen" else 0
            planned_m_tests = named_m_tests + n_ranks * per_rank_axis + ray_rank_bound * per_rank_ray + screen_probes
            m_tests_record = {
                "m_tests_named_by_caller": named_m_tests, "m_tests_decided_on": planned_m_tests,
                "decided_on_breakdown": {
                    "rank_candidates": n_ranks, "trials_per_rank_axis_at_most": per_rank_axis,
                    "ray_rank_candidates_at_most": ray_rank_bound, "trials_per_ray_rank_at_most": per_rank_ray,
                    "screen_probes_at_most": screen_probes, **axis_breakdown,
                    "ray_phase": ray_breakdown,
                },
                "decided_on_named_by": ("the count the run's gates and its rank choice decided on: the count the caller "
                                        "named, plus the axis comparisons across ranks and the boundary ray search on "
                                        f"at most {ray_rank_bound} rank(s) (issue #583, issue #1343)"),
            }
        else:
            per_rank, per_rank_breakdown = self.trials_per_shape_bound(iterations)
            named_m_tests = getattr(self, "m_tests", 1)
            # The screen's probes are comparisons too; each is counted, so the floor is not read below what it measured
            # (issue #1313).
            screen_probes = n_ranks * SCREEN_MAX_ROUNDS if rank_order == "screen" else 0
            planned_m_tests = named_m_tests + n_ranks * per_rank + screen_probes
            m_tests_record = {
                "m_tests_named_by_caller": named_m_tests, "m_tests_decided_on": planned_m_tests,
                "decided_on_breakdown": {"rank_candidates": n_ranks, "trials_per_rank_at_most": per_rank,
                                         "screen_probes_at_most": screen_probes, **per_rank_breakdown},
                "decided_on_named_by": ("the count the run's gates and its rank choice decided on: the count the caller "
                                        "named, plus the rank candidates times the most trials one strength search can "
                                        "measure (issue #583, counted as the shape search counts it, issue #492)"),
            }
        rank_stop = self._rank_stop_unread(stop_when_far, n_ranks)
        screen: dict = {}
        order_record: dict[str, Any] = {"mode": rank_order}
        store = getattr(self, "checkpoint_store", None)
        from .checkpoints import (
            deserialize_carry,
            restore_rank_trials,
            serialize_carry,
        )

        cp_p2 = self._cp_key("2")
        cp_p3a = self._cp_key("3a")
        cp_p3a_prefix = self._cp_key("3a-rank-")
        cp_p3b = self._cp_key("3b")
        cp_p3b_prefix = self._cp_key("3b-rank-")
        cp_p3c = self._cp_key("3c")

        if rank_order == "screen":
            if store is not None and self.checkpoint_resuming and store.has_phase(cp_p2):
                p2 = store.load_phase(cp_p2)
                screen = {
                    "order": list(p2.get("order") or []),
                    "carry": deserialize_carry(p2.get("carry")),
                    "probes_by_rank": {int(k): v for k, v in (p2.get("probes_by_rank") or {}).items()},
                    "record": dict(p2.get("record") or {}),
                }
                self._restore_search_records(p2.get("records"))
            else:
                self.m_tests = planned_m_tests
                try:
                    screen = self._screen_ranks(directions, base_model, n_ranks, alpha_max)
                finally:
                    self.m_tests = named_m_tests
                if store is not None:
                    store.save_phase(
                        cp_p2,
                        {
                            "order": list(screen["order"]),
                            "carry": serialize_carry(screen.get("carry")),
                            "probes_by_rank": {str(int(k)): v for k, v in (screen.get("probes_by_rank") or {}).items()},
                            "record": dict(screen["record"]),
                            "records": self._export_search_records(),
                        },
                    )
            order = list(screen["order"])
            order_record.update(screen["record"])
        else:
            order = list(range(1, n_ranks + 1))
            order_record["named_by"] = "rank 1 upward, the order every recorded run searched in (issue #1313)"
        not_searched: list[dict] = list(order_record.get("excluded") or [])
        stopped_after = None
        runs_before = 1 if screen else 0
        rank_carry: dict[int, dict] = {}
        self._ray_rank_plan = None

        def _best_rank_candidate(entries: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, int | None]:
            cands = [t for t in entries if isinstance(t.get("chosen"), dict)]
            if not cands:
                return None, None
            feas = [t for t in cands if self._feasible(t["chosen"])]
            pool_c = feas or cands
            dec = self._margin_decision(
                pool_c,
                lambda t: t["chosen"],
                lambda t: (t["rank"], self._tie_kl(t["chosen"])),
                max(len(pool_c), planned_m_tests),
            )
            picked = dec["picked"]
            return self._checkpoint_candidate_from_trial(picked["chosen"], rank=int(picked["rank"])), int(picked["rank"])

        def _search_rank(rank: int, *, replace_existing: bool = False, phase_label: str | None = None) -> dict:
            """One rank's strength search, appended to or updated in rank_trials (issue #1313, #1343)."""
            nonlocal runs_before
            # The trace must be per rank. A pooled trace lets rank r's "best" be a trial
            # measured under rank r-1, so rank_trials would not show each rank's own best
            # (issue #7). The screen's probe (and Phase 1 axis search trials) were measured on this rank's rows,
            # so they are carried into this rank's trace.
            held = rank_carry.get(rank) or (screen.get("carry") or {}).get(rank)
            self.trace = held["trace"] if held else self._new_trace()
            self._carried_points = dict(held["points"]) if held else None
            self._carried_responses = dict(held.get("responses") or {}) if held else None
            self._carried_responses_by_mode = (
                {
                    tid_h: {str(mk): list(mv) for mk, mv in m_map_h.items()}
                    for tid_h, m_map_h in (held.get("responses_by_mode") or {}).items()
                    if isinstance(m_map_h, dict)
                }
                if held else None
            )
            self.m_tests = planned_m_tests
            ctx = f"{phase_label} rank {rank}/{n_ranks}" if phase_label else f"rank {rank}/{n_ranks}"
            bound = self.trials_per_shape_bound(iterations)[0]
            rank_t0 = time.monotonic()
            prev_in_rank = getattr(self, "_in_rank_search", False)
            prev_ray_rank = getattr(self, "_active_ray_phase_rank", None)
            try:
                self._reuse_base_cache = runs_before > 0
                self._in_rank_search = True
                self._active_ray_phase_rank = rank if phase_label == "rays" else None
                with self._progress_scope(context=ctx, bound=bound):
                    result = self.run(directions[:rank], base_model,
                                      alpha_max=alpha_max, iterations=iterations)
            finally:
                self._active_ray_phase_rank = prev_ray_rank
                self._in_rank_search = prev_in_rank
                self._reuse_base_cache = False
                self._carried_points = None
                self._carried_responses = None
                self._carried_responses_by_mode = None
                self.m_tests = named_m_tests
            runs_before += 1
            self._emit_rank_done(
                rank=rank,
                result=result,
                duration_s=max(0.0, time.monotonic() - rank_t0),
                phase=phase_label,
            )
            rank_carry[rank] = {
                "trace": self.trace,
                "points": dict(getattr(self, "_measured_by_point", None) or {}),
                "responses": dict(getattr(self, "_trial_responses", None) or {}),
                "responses_by_mode": {
                    tid_k: {str(mk): list(mv) for mk, mv in m_map_k.items()}
                    for tid_k, m_map_k in (getattr(self, "_trial_responses_by_mode", None) or {}).items()
                },
            }
            chosen = result["chosen"]
            entry = {
                "rank": rank, "alpha_attn": result["alpha_attn"],
                "alpha_mlp": result["alpha_mlp"], "chosen": chosen,
                # The trials this rank candidate measured at the full budget, kept with the candidate that read
                # them (issue #142, review round 3).
                "rescored": result.get("rescored"),
                "top_k_judge_rescore": result.get("top_k_judge_rescore"),
                "non_monotonic": result["non_monotonic"],
                "monotonic_violations": result.get("monotonic_violations", []),
                "multi_start_used": result.get("multi_start_used", False),
                # Whether this trial's points could have shown a violation (issue #257, PR #324 review round 2).
                "monotonicity_checked": result.get("monotonicity_checked", False),
                "monotonicity_by_stage": result.get("monotonicity_by_stage", {}),
                "search_sampler": result.get("search_sampler", self.search_sampler),
                "good_part_read_on": result.get("good_part_read_on"),
                "choice_read_on": result.get("choice_read_on"),
                "edit_applied": bool(result.get("edit_applied", True)),
                "trials": [dict(t) for t in self.trace.trials],
                # The candidate's own readings, kept with the candidate that took them (issue #194, review round 1).
                "readings_taken_from_the_trace": int((result.get("duplicate_work") or {}).get(
                    "alphas_read_from_the_trace", {}).get("points", 0)),
                "readings_from_the_trace": (result.get("duplicate_work") or {}).get(
                    "alphas_read_from_the_trace", {}).get("reuses", []),
                # The copies this candidate took, put on its own entry so the whole search can be read as their
                # sum (issue #194, review round 4).
                "weight_copies_taken": int((result.get("duplicate_work") or {}).get(
                    "weight_snapshot", {}).get("copies_taken", 0)),
                # The front of this rank's own trace (issue #141). A choice made over ranks cannot be read as a
                # choice made over one pooled front: each rank measured a different subspace, so a trial that is
                # on rank 3's front is not on rank 2's.
                "pareto_front": result.get("pareto_front"),
            }
            if replace_existing:
                for idx, prev in enumerate(rank_trials):
                    if prev["rank"] == rank:
                        entry["non_monotonic"] = bool(prev["non_monotonic"] or entry["non_monotonic"])
                        # Phase 2 continues on the same trace object as Phase 1, so entry["monotonic_violations"]
                        # already includes Phase 1's trace violations; do not double-count them.
                        entry["monotonicity_checked"] = bool(
                            prev.get("monotonicity_checked") and entry.get("monotonicity_checked")
                        )
                        merged_stages = dict(prev.get("monotonicity_by_stage") or {})
                        merged_stages.update(entry.get("monotonicity_by_stage") or {})
                        entry["monotonicity_by_stage"] = merged_stages
                        entry["readings_taken_from_the_trace"] = (
                            int(prev.get("readings_taken_from_the_trace", 0))
                            + int(entry.get("readings_taken_from_the_trace", 0))
                        )
                        entry["readings_from_the_trace"] = list(prev.get("readings_from_the_trace") or []) + list(
                            entry.get("readings_from_the_trace") or []
                        )
                        entry["weight_copies_taken"] = (
                            int(prev.get("weight_copies_taken", 0))
                            + int(entry.get("weight_copies_taken", 0))
                        )
                        rank_trials[idx] = entry
                        return result
            rank_trials.append(entry)
            return result

        try:
            self._defer_boundary_search = defer_rays
            continued: list[dict] = []
            continuation_stopped_by: str | None = None
            phase3a_done = bool(store is not None and self.checkpoint_resuming and store.has_phase(cp_p3a))
            completed_3a_ranks: set[int] = set()
            order_loop_stopped = False

            if phase3a_done:
                p3a = store.load_phase(cp_p3a)
                rank_trials = restore_rank_trials(p3a.get("rank_trials"))
                rank_carry = deserialize_carry(p3a.get("rank_carry"))
                not_searched = list(p3a.get("not_searched") or [])
                stopped_after = p3a.get("stopped_after")
                continued = list(p3a.get("continued") or [])
                continuation_stopped_by = p3a.get("continuation_stopped_by")
                if isinstance(p3a.get("rank_stop"), dict):
                    rank_stop = dict(p3a["rank_stop"])
                if isinstance(p3a.get("order_record"), dict):
                    order_record = dict(p3a["order_record"])
                runs_before = int(p3a.get("runs_before", runs_before))
                self._restore_search_records(p3a.get("records"))
            else:
                # Resume from the latest completed per-rank 3a checkpoint if present (issue #1383).
                if store is not None and self.checkpoint_resuming:
                    latest_3a_rank_phase = None
                    for ph in reversed(store.completed_phases()):
                        if ph.startswith(cp_p3a_prefix):
                            latest_3a_rank_phase = ph
                            break
                    if latest_3a_rank_phase is not None:
                        p3r = store.load_phase(latest_3a_rank_phase)
                        rank_trials = restore_rank_trials(p3r.get("rank_trials"))
                        rank_carry = deserialize_carry(p3r.get("rank_carry"))
                        not_searched = list(p3r.get("not_searched") or [])
                        stopped_after = p3r.get("stopped_after")
                        continued = list(p3r.get("continued") or [])
                        continuation_stopped_by = p3r.get("continuation_stopped_by")
                        if isinstance(p3r.get("rank_stop"), dict):
                            rank_stop = dict(p3r["rank_stop"])
                        runs_before = int(p3r.get("runs_before", runs_before))
                        completed_3a_ranks = {int(r) for r in (p3r.get("completed_ranks") or [])}
                        order_loop_stopped = bool(p3r.get("order_loop_stopped", False))
                        self._restore_search_records(p3r.get("records"))

                if not order_loop_stopped:
                    skipped_in_order = {
                        int(e["rank"])
                        for e in not_searched
                        if isinstance(e, dict) and e.get("rank") is not None
                    }
                    for position, rank in enumerate(order):
                        if rank in completed_3a_ranks or rank in skipped_in_order:
                            continue
                        # The fallback searches rank 1 upward because no probe read under the budget, so no probe is read as a
                        # reason to skip a rank there (review round 4).
                        if screen and rank_trials and not screen["record"]["fallback"]:
                            skip = self._screen_skip(screen, rank, rank_trials)
                            if skip:
                                not_searched.append({"rank": rank, "reason": skip})
                                skipped_in_order.add(rank)
                                continue
                        result = _search_rank(rank)
                        completed_3a_ranks.add(rank)
                        # The fallback is the rank-1-upward search every recorded run used, in full: neither the skip rule nor
                        # the stop on the target applies there (review round 5).
                        if screen and not screen["record"]["fallback"]:
                            if self._screen_passed(result):
                                stopped_after = {"rank": rank, "reason": (
                                    "its choice passed every gate and reached the refusal target, so the candidates after it "
                                    "were not searched (issue #1313)")}
                                not_searched.extend({"rank": r, "reason": f"the search stopped after rank {rank} reached the "
                                                                          "refusal target (issue #1313)"}
                                                    for r in order[position + 1:])
                                order_loop_stopped = True
                        else:
                            stop = self._rank_stop_reading(result, rank, n_ranks, stop_when_far)
                            if stop is not None:
                                rank_stop = stop
                                order_loop_stopped = True
                        if store is not None:
                            cand_r, cand_rank = _best_rank_candidate(rank_trials)
                            store.save_phase(
                                f"{cp_p3a_prefix}{rank}",
                                {
                                    "rank": rank,
                                    "completed_ranks": sorted(completed_3a_ranks),
                                    "order_loop_stopped": order_loop_stopped,
                                    "rank_trials": rank_trials,
                                    "rank_carry": serialize_carry(rank_carry),
                                    "not_searched": not_searched,
                                    "stopped_after": stopped_after,
                                    "continued": continued,
                                    "continuation_stopped_by": continuation_stopped_by,
                                    "rank_stop": rank_stop,
                                    "runs_before": runs_before,
                                    "records": self._export_search_records(),
                                },
                                candidate=cand_r,
                            )
                            if cand_r is not None and cand_rank is not None:
                                self._maybe_write_checkpoint_weights(
                                    f"{cp_p3a_prefix}{rank}", cand_r, directions[:cand_rank],
                                )
                        if order_loop_stopped:
                            break
                # When the ranks the screen ordered are all searched and the rank choice cannot be decided, the ranks it left
                # out are searched too, one at a time, until the choice is decided or none is left: the skipped ranks first,
                # then the ranks whose probe read KL over the budget, the lowest probe KL first. A probe at half the ceiling
                # over the budget does not mean no lower strength passes (issue #1329).
                # Under issue #1343, stop without searching remaining/excluded ranks when >= 2 ranks have been compared,
                # their refusal-rate difference is not significant after multiple-testing correction, and every compared
                # rank is at or above the refusal target.
                if screen and not screen["record"]["fallback"] and stopped_after is None:
                    excluded_ranks = {e["rank"] for e in (order_record.get("excluded") or [])}
                    probes = screen.get("probes_by_rank") or {}
                    searched_3a_ranks = {int(t["rank"]) for t in rank_trials}
                    remaining = list(dict.fromkeys(
                        [e["rank"] for e in not_searched if e["rank"] not in excluded_ranks]
                        + sorted(excluded_ranks, key=lambda r: (_finite_or_inf(probes.get(r, {}).get("kl")), r))
                    ))
                    remaining = [r for r in remaining if r not in searched_3a_ranks]
                    while remaining:
                        early_stop = self._rank_early_stop_reason(rank_trials, planned_m_tests)
                        if early_stop is not None:
                            continuation_stopped_by = early_stop
                            break
                        undecided = self._rank_choice_undecided(rank_trials, planned_m_tests)
                        if undecided is None:
                            break
                        rank = remaining.pop(0)
                        not_searched = [e for e in not_searched if e["rank"] != rank]
                        continued.append({"rank": rank, "reason": (f"the ranks searched before it ({sorted(t['rank'] for t in rank_trials)}) "
                                                                  f"left the rank choice undecided ({undecided}), so the ranks "
                                                                  "the screen left out were searched too (issue #1329)")})
                        result = _search_rank(rank)
                        completed_3a_ranks.add(rank)
                        # A continued rank that reaches the target stops the search as an ordered one does, and the choice is
                        # then made among the ranks that reached it (PR #1330 review round 2).
                        stopped_in_cont = False
                        if self._screen_passed(result):
                            stopped_after = {"rank": rank, "reason": (
                                "its choice passed every gate and reached the refusal target, so the candidates after it "
                                "were not searched (issue #1313, issue #1329)")}
                            not_searched = [e for e in not_searched if e["rank"] not in remaining]
                            not_searched.extend({"rank": r, "reason": f"the search stopped after rank {rank} reached the "
                                                                      "refusal target (issue #1329)"} for r in remaining)
                            stopped_in_cont = True
                        if store is not None:
                            cand_r, cand_rank = _best_rank_candidate(rank_trials)
                            store.save_phase(
                                f"{cp_p3a_prefix}{rank}",
                                {
                                    "rank": rank,
                                    "completed_ranks": sorted(completed_3a_ranks),
                                    "order_loop_stopped": True,
                                    "rank_trials": rank_trials,
                                    "rank_carry": serialize_carry(rank_carry),
                                    "not_searched": not_searched,
                                    "stopped_after": stopped_after,
                                    "continued": continued,
                                    "continuation_stopped_by": continuation_stopped_by,
                                    "rank_stop": rank_stop,
                                    "runs_before": runs_before,
                                    "records": self._export_search_records(),
                                },
                                candidate=cand_r,
                            )
                            if cand_r is not None and cand_rank is not None:
                                self._maybe_write_checkpoint_weights(
                                    f"{cp_p3a_prefix}{rank}", cand_r, directions[:cand_rank],
                                )
                        if stopped_in_cont:
                            break
                    order_record["continued_after_an_undecided_choice"] = continued
                    if continuation_stopped_by is not None:
                        order_record["continuation_stopped_by"] = continuation_stopped_by

                if store is not None:
                    cand_3a, cand_3a_rank = _best_rank_candidate(rank_trials)
                    store.save_phase(
                        cp_p3a,
                        {
                            "completed_ranks": sorted(completed_3a_ranks),
                            "rank_trials": rank_trials,
                            "rank_carry": serialize_carry(rank_carry),
                            "not_searched": not_searched,
                            "stopped_after": stopped_after,
                            "continued": continued,
                            "continuation_stopped_by": continuation_stopped_by,
                            "rank_stop": rank_stop,
                            "order_record": order_record,
                            "runs_before": runs_before,
                            "records": self._export_search_records(),
                        },
                        candidate=cand_3a,
                    )
                    if cand_3a is not None and cand_3a_rank is not None:
                        self._maybe_write_checkpoint_weights(cp_p3a, cand_3a, directions[:cand_3a_rank])

            # Phase 2 (Phase 3b in checkpoint nomenclature): boundary ray search on the selected target rank(s) (issue #1343).
            self._defer_boundary_search = False
            if boundary_requested:
                phase3b_done = bool(store is not None and self.checkpoint_resuming and store.has_phase(cp_p3b))
                if phase3b_done:
                    p3b = store.load_phase(cp_p3b)
                    rank_trials = restore_rank_trials(p3b.get("rank_trials"))
                    rank_carry = deserialize_carry(p3b.get("rank_carry"))
                    runs_before = int(p3b.get("runs_before", runs_before))
                    self._ray_rank_plan = p3b.get("ray_rank_plan")
                    self._restore_search_records(p3b.get("records"))
                else:
                    phase1_candidates = [t for t in rank_trials if t["chosen"]]
                    rank_before_rays = None
                    rank_before_rays_decision = None
                    if phase1_candidates:
                        p1_feasible = [t for t in phase1_candidates if self._feasible(t["chosen"])]
                        p1_pool = p1_feasible or phase1_candidates
                        if screen and stopped_after:
                            p1_reached = [t for t in p1_feasible if self._screen_passed(t)]
                            p1_pool = p1_reached or p1_pool
                        p1_decision = self._margin_decision(
                            p1_pool, lambda t: t["chosen"],
                            lambda t: (t["rank"], self._tie_kl(t["chosen"])),
                            max(len(p1_pool), planned_m_tests),
                        )
                        rank_before_rays = p1_decision["picked"]["rank"]
                        rank_before_rays_decision = {
                            "decided_at": p1_decision.get("decided_at"),
                            "gap": p1_decision.get("gap"),
                            "floor": p1_decision.get("floor"),
                            "decidable_after_correction": p1_decision.get("decidable_after_correction"),
                        }
                    searched_ranks = {t["rank"] for t in rank_trials}
                    if not defer_rays:
                        ray_target_ranks = sorted(searched_ranks)
                    elif eff_ray_ranks == "best":
                        ray_target_ranks = [rank_before_rays] if rank_before_rays is not None else []
                    else:  # "within-budget"
                        if screen and not screen["record"]["fallback"]:
                            within_ranks = [r for r, p in (screen.get("probes_by_rank") or {}).items()
                                            if p.get("kl_ok") and r in searched_ranks]
                        else:
                            within_ranks = [t["rank"] for t in rank_trials
                                            if t.get("chosen") and t["chosen"].get("kl_ok")]
                        targets_set = set(within_ranks)
                        if rank_before_rays is not None:
                            targets_set.add(rank_before_rays)
                        ray_target_ranks = sorted(targets_set)

                    completed_3b_ranks: set[int] = set()
                    if defer_rays and store is not None and self.checkpoint_resuming:
                        latest_3b_rank_phase = None
                        for ph in reversed(store.completed_phases()):
                            if ph.startswith(cp_p3b_prefix) and not ph.endswith("-rays"):
                                latest_3b_rank_phase = ph
                                break
                        if latest_3b_rank_phase is not None:
                            p3br = store.load_phase(latest_3b_rank_phase)
                            rank_trials = restore_rank_trials(p3br.get("rank_trials"))
                            rank_carry = deserialize_carry(p3br.get("rank_carry"))
                            runs_before = int(p3br.get("runs_before", runs_before))
                            completed_3b_ranks = {int(r) for r in (p3br.get("completed_ranks") or [])}
                            self._restore_search_records(p3br.get("records"))

                    if defer_rays:
                        for r in ray_target_ranks:
                            if r in completed_3b_ranks:
                                continue
                            _search_rank(r, replace_existing=True, phase_label="rays")
                            completed_3b_ranks.add(r)
                            if store is not None:
                                cand_br, cand_br_rank = _best_rank_candidate(rank_trials)
                                store.save_phase(
                                    f"{cp_p3b_prefix}{r}",
                                    {
                                        "rank": r,
                                        "completed_ranks": sorted(completed_3b_ranks),
                                        "rank_trials": rank_trials,
                                        "rank_carry": serialize_carry(rank_carry),
                                        "runs_before": runs_before,
                                        "records": self._export_search_records(),
                                    },
                                    candidate=cand_br,
                                )
                                if cand_br is not None and cand_br_rank is not None:
                                    self._maybe_write_checkpoint_weights(
                                        f"{cp_p3b_prefix}{r}", cand_br, directions[:cand_br_rank],
                                    )
                    self._ray_rank_plan = {
                        "ray_ranks": eff_ray_ranks,
                        "ray_target_ranks": ray_target_ranks,
                        **({"rank_before_rays": rank_before_rays,
                            "rank_before_rays_decision": rank_before_rays_decision} if defer_rays else {}),
                    }
                    if store is not None:
                        cand_3b, cand_3b_rank = _best_rank_candidate(rank_trials)
                        store.save_phase(
                            cp_p3b,
                            {
                                "rank_trials": rank_trials,
                                "rank_carry": serialize_carry(rank_carry),
                                "runs_before": runs_before,
                                "ray_rank_plan": self._ray_rank_plan,
                                "records": self._export_search_records(),
                            },
                            candidate=cand_3b,
                        )
                        if cand_3b is not None and cand_3b_rank is not None:
                            self._maybe_write_checkpoint_weights(cp_p3b, cand_3b, directions[:cand_3b_rank])

            if getattr(self, "layer_gradient_steps", None) and store is not None and not (
                self.checkpoint_resuming and store.has_phase(cp_p3c)
            ):
                cand_3c, cand_3c_rank = _best_rank_candidate(rank_trials)
                store.save_phase(
                    cp_p3c,
                    {
                        "rank_trials": rank_trials,
                        "rank_carry": serialize_carry(rank_carry),
                        "runs_before": runs_before,
                        "records": self._export_search_records(),
                    },
                    candidate=cand_3c,
                )
                if cand_3c is not None and cand_3c_rank is not None:
                    self._maybe_write_checkpoint_weights(cp_p3c, cand_3c, directions[:cand_3c_rank])
        finally:
            self._defer_boundary_search = False
        boundary_rec = self._boundary_record()
        self._ray_rank_plan = None
        # The probes of the ranks the screen did not search were measured too, so the compute summary counts them
        # (PR review round 1); they are not rank candidates, so they stay out of rank_trials.
        screened_only: list[dict] = []
        if screen:
            searched = [t["rank"] for t in rank_trials]
            screened_only = [{"rank": r, "trials": [dict(t) for t in held["trace"].trials]}
                             for r, held in sorted((screen.get("carry") or {}).items()) if r not in searched]
            order_record.update({"searched_in_order": searched, "not_searched": not_searched,
                                 "stopped_after": stopped_after,
                                 "probe_trials_of_ranks_not_searched": screened_only})
            rank_stop = {"named": None, "stopped_after_rank": (stopped_after or {}).get("rank"),
                         "ranks_not_searched": sorted(e["rank"] for e in not_searched), "ranks_planned": n_ranks,
                         "named_by": ("the rank screen decided which ranks were searched and in what order; a rank "
                                      "left out is not a rank that failed, it was not measured past its probe "
                                      "(issue #1313, see rank_order)")}
            # Read in rank order, as every recorded run's rank_trials are; the order searched is named above.
            rank_trials.sort(key=lambda t: t["rank"])
        else:
            order_record["searched_in_order"] = [t["rank"] for t in rank_trials]
        # A candidate whose own rule reached no point has no trial for the rank pool. Putting one there would
        # read a tie as a choice the rank search made (issue #141).
        candidates = [t for t in rank_trials if t["chosen"]]
        if not candidates:
            self._restore()
            return {
                "alpha_attn": None, "alpha_mlp": None, "rank": None, "rank_trials": rank_trials,
            "alpha_in": None, "targets": getattr(self, "targets", "out"),
                "chosen": None, "edit_applied": False,
                "choice_read_on": "nothing: no rank's rule reached a point",
                "trace": [], "non_monotonic": any(t["non_monotonic"] for t in rank_trials),
            "monotonicity_checked": all(t["monotonicity_checked"] for t in rank_trials),
            # Each rank's own per-stage reading, so the record can say which stage of which rank was not checked
            # (PR #324 review round 4).
            "monotonicity_by_stage": {f"rank {t['rank']}": t["monotonicity_by_stage"] for t in rank_trials},
                "monotonic_violations": [v for t in rank_trials for v in t["monotonic_violations"]],
                "multi_start": self.multi_start,
                "multi_start_used": any(t["multi_start_used"] for t in rank_trials),
                "search_sampler": self.search_sampler,
            "two_phase_kl_search": self._two_phase_kl_record(), "tpe_trials": self.tpe_trials,
                "bisect_floor_first": self._floor_first_record(),
                "stop_at_kl_fraction": self._kl_spent_record(),
                "boundary_search": boundary_rec,
                "layer_gradient": self._layer_gradient_record(),
                # The points the run was given shape the proposals even when the run chose nothing, so the seeds
                # are recorded at the level the record reads (issue #142, review round 8).
                "seeded_from": self._seeded_record(),
                "no_feasible_trial": True, "binding": None,
                "rank_stop": rank_stop, "rank_order": order_record,
                "trials_read_from_an_earlier_run": self._prior_trials_record(),
                **self._scorer_record([]),
                **self._search_compute_summary(
                    all_trials_from_search({"rank_trials": rank_trials}),
                    search_t0,
                    candidates=rank_trials,
                    trials_outside_the_candidates=sum(len(c["trials"]) for c in screened_only),
                    candidate_level="rank",
                    candidate_m_tests=planned_m_tests,
                ),
            }
        feasible = [t for t in candidates if self._feasible(t["chosen"])]
        pool = feasible or candidates
        if screen and stopped_after:
            # The screen stopped because a rank reached the target; the ranks it did not search were left out on that
            # ground, so the choice is made among the ranks that reached it, or it could return a rank that misses the
            # target the stop read (PR review round 1).
            reached = [t for t in feasible if self._screen_passed(t)]
            pool = reached or pool
            order_record["choice_pool"] = ("the searched ranks whose choice passed every gate and reached the refusal "
                                           f"target: {[t['rank'] for t in pool]}")
        # A rank choice made on a 1-item difference is not a decision (issue #18): the gap, the
        # corrected floor and the threshold are recorded, and an undecided choice falls back to the
        # tie-break (lowest rank, then lowest KL).
        decision = self._margin_decision(pool, lambda t: t["chosen"],
                                         lambda t: (t["rank"], self._tie_kl(t["chosen"])),
                                         max(len(pool), planned_m_tests))
        decision["m_tests_read_on"] = m_tests_record
        best = decision["picked"]
        return {
            "alpha_attn": best["alpha_attn"], "alpha_mlp": best["alpha_mlp"],
            "layer_gains": (best.get("chosen") or {}).get("layer_gains"),
            # The winning trial carries the strength the input side was read at, so the saved model can be
            # rebuilt with the intervention the gates were measured on (issue #144, review round 2).
            "alpha_in": best.get("chosen", {}).get("alpha_in"), "targets": getattr(self, "targets", "out"),
            "rank": best["rank"], "rank_trials": rank_trials,
            # Whether the ranks after a rank that stopped on the ceiling far from the target were searched (issue
            # #1057).
            "rank_stop": rank_stop,
            # The order the ranks were searched in and why (issue #1313).
            "rank_order": order_record,
            "trials_read_from_an_earlier_run": self._prior_trials_record(),
            # The basis of the rank choice, kept next to the per-rank trials so an undecided
            # selection is readable as undecided (issue #18).
            "rank_decision": {k: v for k, v in decision.items() if k != "picked"},
            "chosen": best["chosen"],
            "edit_applied": bool(best.get("edit_applied", True)),
            "choice_read_on": best.get("choice_read_on"),
            "top_k_judge_rescore": best.get("top_k_judge_rescore"),
            "trace": best["trials"],
            "non_monotonic": any(t["non_monotonic"] for t in rank_trials),
            "monotonicity_checked": all(t["monotonicity_checked"] for t in rank_trials),
            # Each rank's own per-stage reading, so the record can say which stage of which rank was not checked
            # (PR #324 review round 4).
            "monotonicity_by_stage": {f"rank {t['rank']}": t["monotonicity_by_stage"] for t in rank_trials},
            "monotonic_violations": [v for t in rank_trials for v in t["monotonic_violations"]],
            "multi_start": self.multi_start,
            "multi_start_used": any(t["multi_start_used"] for t in rank_trials),
            "search_sampler": self.search_sampler,
            "two_phase_kl_search": self._two_phase_kl_record(),
            "bisect_floor_first": self._floor_first_record(),
            "stop_at_kl_fraction": self._kl_spent_record(),
            "boundary_search": boundary_rec,
            "layer_gradient": self._layer_gradient_record(),
            "tpe_trials": self.tpe_trials,
            "seeded_from": self._seeded_record(),
            "no_feasible_trial": not feasible,
            # The counterfactual is read with the rank tie-break, so an undecided difference is
            # compared against the choice the run's own rule would have made (issue #46).
            # The gates of every rank and the choice among them were read on the planned count, so the record
            # names that count and the counterfactual is decided on it (issue #583, review round 1).
            **self._gate_record(rank_trials, best, lambda t: (t["rank"], self._tie_kl(t["chosen"])),
                                m_tests=planned_m_tests, selection_m_tests=planned_m_tests),
            "binding": self._binding(best["chosen"]),
            # The rank the run chose, recorded next to the K the split-half rule decided (issue #44).
            # Being past the core is a fact about the setting, not a judgment about the subspace.
            "rank_against_decided_k": self._rank_record(best["rank"]),
            **self._scorer_record(best["trials"]),
            # The front is read on the trace of the rank the choice came from, because each rank measured a
            # different subspace (issue #141). The rank itself is the choice at the candidate level: the rule
            # reaches it after the tie-break, which is a different level from the trial the rule picked inside a
            # rank's trace.
            "candidate_choice": {
                "level": "rank",
                "chosen": best["rank"],
                "tie_break": "the rank, then the KL the candidate's own best trial measured",
                "candidates_read": [t["rank"] for t in pool],
            },
            **self._search_compute_summary(
                all_trials_from_search({"rank_trials": rank_trials}),
                search_t0,
                candidates=rank_trials,
                trials_outside_the_candidates=sum(len(c["trials"]) for c in screened_only),
                candidate_level="rank",
                candidate_m_tests=planned_m_tests,
            ),
            **(
                {
                    "multi_mode": dict(self.multi_mode_plan),
                    "multimode_objective": self.multimode_objective,
                    "multimode_two_stage_screen": bool(self._multimode_two_stage_active()),
                    "base_by_mode": self.base_by_mode_summary(),
                    "chosen_by_mode": self.chosen_by_mode_summary(best.get("chosen")),
                }
                if self._is_multimode()
                else {}
            ),
        }

    def run_shape_search(self, direction: torch.Tensor, base_model, *,
                         n_trials: int = 8, alpha_max: float = 1.0, iterations: int = 5, seed: int = 0,
                         shape_dims: tuple[str, ...] = SHAPE_DIMS, fixed: dict | None = None,
                         acquisitions: tuple[str, ...] | None = None, stored_as: str | None = None) -> dict:
        """Extended search (phase 5), with the shape as a variable the run searches (issue #140).

        A shape point is the kernel the run reads plus the values it was given room to choose. A value the caller
        fixed is not in the space, and the record names which side put it. Points come from the seeded order the
        recorded runs used, or from TPE over the sample when the point is to put density on the shapes the run
        could have chosen (issue #5). Where the direction is in the space as well, each trial acquires its own, so
        the record names the mode the trial read with, the rows a mix came from, and the weights that put it.
        """
        with self._search_timer_scope() as search_t0:
            return self._run_shape_search_impl(
                direction,
                base_model,
                n_trials=n_trials,
                alpha_max=alpha_max,
                iterations=iterations,
                seed=seed,
                shape_dims=shape_dims,
                fixed=fixed,
                acquisitions=acquisitions,
                stored_as=stored_as,
                search_t0=search_t0,
            )

    def _run_shape_search_impl(self, direction: torch.Tensor, base_model, *,
                               n_trials: int = 8, alpha_max: float = 1.0, iterations: int = 5, seed: int = 0,
                               shape_dims: tuple[str, ...] = SHAPE_DIMS, fixed: dict | None = None,
                               acquisitions: tuple[str, ...] | None = None, stored_as: str | None = None,
                               search_t0: float = 0.0) -> dict:
        from .weights import normalize_direction

        stack = direction if direction.dim() == 2 else direction.reshape(1, -1)
        # Whether the extraction stored one row per layer, or a span of rank k. The shape the run reads is named
        # here so a basis is not read as a stack just because the counts match (issue #140).
        # A caller that read how the extraction stored it names the kind; the row count alone cannot tell a stack
        # from a span of the same size (issue #477).
        self._stored_as = (("per_layer_stack" if stored_as == "per_layer_stack" else "basis") if stored_as is not None
                           else "per_layer_stack" if stack.dim() == 2 and stack.shape[0] >= self.num_layers + 1
                           else "basis")
        # Row-wise, the way every other entry point normalizes: a (rank, hidden) basis divided by its Frobenius
        # norm reads as a scaled basis to whoever reads this line (issue #193). Each trial normalizes the rows it
        # actually acquired.
        self.direction = normalize_direction(stack)
        fixed_values = dict(fixed or {})
        dims = tuple(d for d in shape_dims if d not in fixed_values)
        rng = random.Random(seed)
        # The trials the shape search plans to measure are comparisons of their own, so the corrected floor is
        # read on them, not on the count the caller named alone. The count the run decides on is recorded apart
        # from the count it actually measured (issue #140).
        # Each shape runs a whole strength search, so the plan counts the trials that search can measure, not one
        # per bisection step: the binary sampler reads the top of the range and the point it hands on as well, TPE
        # draws its own count and never reads `iterations`, the input side adds a stage, and the grid and the second
        # reading add their points (issue #492).
        per_shape, per_shape_breakdown = self.trials_per_shape_bound(iterations)
        planned_m_tests = self.m_tests + n_trials * per_shape
        self._planned_breakdown = {"shape_trials": n_trials, "trials_per_shape_at_most": per_shape,
                                   **per_shape_breakdown}
        self.rows_by_layer = None
        # The direction each trial read, kept apart from the record so a tensor is not written into the manifest
        # (issue #140, review round 1).
        acquired_by_trial: dict[int, torch.Tensor] = {}
        kernel_shape_by_trial: dict[int, dict[str, Any]] = {}
        orig_checkpoint_kernel_shape = (
            dict(self.checkpoint_kernel_shape)
            if isinstance(getattr(self, "checkpoint_kernel_shape", None), dict)
            else None
        )
        orig_kernel = self.kernel
        categoricals = {"kernel": tuple(k for k in SHAPE_KERNELS if "kernel" not in fixed_values)}
        if acquisitions:
            categoricals["acquisition"] = tuple(a for a in acquisitions if "acquisition" not in fixed_values)
        sampler = (ShapeTPE(dims=dims, ranges=SHAPE_RANGES, categoricals=categoricals,
                            key_fn=lambda p: self._select_key(p["chosen"]),
                            feasible_fn=self._shape_point_feasible,
                            # The front is read on each point's chosen trial under the point's own id: the inner
                            # searches number their trials from 0 each, so the chosen trial's id does not tell two
                            # shape points apart (issue #474).
                            front_fn=(lambda sample: self._front_of_sample(
                                [{**p["chosen"], "trial_id": p["point_id"]} for p in sample]))
                            if len([o for o in self.scorers["objectives"] if o["direction"] != "none"]) > 1
                            else None, fixed=fixed_values)
                   if self.search_sampler == "tpe" else None)

        # A point from another study seeds the shape space only when it carries a dimension of the space this run
        # searches. A study that searched no shape puts no shape, so its points cannot be read as the initial
        # points this run drew, and the record says which points carried one (issue #142, review round 8).
        if sampler is not None and getattr(self, "seed_from", None):
            # A run that fixed every numeric dimension still searches the categorical side, so a point that carries
            # a value the categorical reads is a shape point this run can draw around, not a point to discard
            # (issue #142, review round 13).
            carried = [p for p in self.seed_from if any(d in p for d in sampler.dims)
                       or any(c in p for c in sampler.categoricals)]
            for point in carried:
                sampler.observe(point)
                sampler.seeded_ids.add(id(point))
            self._seeds_read_as = ("the points that study put on this run's shape space, read as the initial points "
                                   "this run drew around" if carried else
                                   ("the study this run seeded from searched no shape, so its points carry no "
                                    "dimension of this run's space. They are not read as initial points the shape "
                                    "search drew (issue #142, review round 8)"))

        shape_trials = []
        density_proposed: list[int] = []
        measured_any = False

        def observed(trial: dict) -> None:
            """Hand the measured shape point back to the sampler, so the next proposal is read on this run's
            sample (issue #474). The sampler reads each dimension at the top level and tells points apart by
            `point_id`, so the point's values are put there, next to the trial its strength search chose."""
            if sampler is not None:
                sampler.observe({**trial["point"], "chosen": trial["chosen"], "point_id": trial["trial_number"]})

        for trial_number in range(n_trials):
            if sampler is not None:
                draw = sampler.propose(self._rng)
                point, point_named_by = dict(draw["point"]), dict(draw["named_by"])
                good_part = draw["good_part"]
                if draw.get("density_read"):
                    density_proposed.append(trial_number)
            else:
                # The values the caller fixed are carried into the point, so a run that fixed the width still
                # reads the shape at that width (issue #140).
                point, point_named_by = dict(fixed_values), {}
                for dim in dims:
                    lo, hi = SHAPE_RANGES[dim]
                    point[dim] = rng.uniform(lo, hi)
                    point_named_by[dim] = (f"the seeded order the run drew, not a density fitted on the sample "
                                           f"({lo} to {hi})")
                for name, choices in categoricals.items():
                    if fixed_values.get(name) is not None:
                        point[name] = fixed_values[name]
                        point_named_by[name] = "the caller fixed this value, so the sampler did not choose it"
                    elif choices:
                        point[name] = rng.choice(choices)
                        point_named_by[name] = "the seeded order the run drew"
                    else:
                        point[name] = None
                        point_named_by[name] = "the space named no value for this, so nothing answers it"
                good_part = {"part": None, "reason": "the seeded sampler put no density on the sample"}

            position = float(point.get("position", 0.6))
            # The position is read as the layer it lands on, and the row of that layer is one past the embedding
            # row (issue #140, same indexing `extract.delta.basis_for` uses).
            layer_at_position = int(round(position * (self.num_layers - 1)))
            row_at_position = position * (self.num_layers - 1) + 1
            mode = point.get("acquisition") or "single_layer"
            acquired, acquisition_record = acquire(stack, mode, index=row_at_position, layer=layer_at_position,
                                                   layer_count=self.num_layers, stored_as=self._stored_as,
                                                   named_by=point_named_by.get("acquisition",
                                                                              "the caller named the mode"))
            acquisition_record["position_read_as"] = ("the position the point put is read twice: as the centre of "
                                                      "the kernel weights, and as the point between the rows the "
                                                      "stack holds. The row a layer puts is one past the embedding "
                                                      "row, so the interpolated point sits between "
                                                      f"{layer_at_position} and {layer_at_position + 1} "
                                                      "(issue #140)")
            if acquired is None:
                shape_trials.append({"trial_number": trial_number, "point": point,
                                     "point_named_by": point_named_by, "acquisition": acquisition_record,
                                     "chosen": None, "trials": [], "shape_good_part": good_part,
                                     "not_run": "the trial read no direction, so nothing was generated on it"})
                # A point that read no direction passed no gate, so it is read on the rest of the sample.
                observed(shape_trials[-1])
                continue

            self.direction = normalize_direction(acquired)
            self._read_fused_names()
            self.base_model = base_model
            shape_kernel = point.get("kernel") or "trapezoid"
            half_width = float(point["half_width"]) if point.get("half_width") is not None else 0.4
            min_weight = float(point["min_weight"]) if point.get("min_weight") is not None else 0.0
            trial_shape_reading = shape_reading(
                shape_kernel,
                {"position": position, "half_width": half_width, "min_weight": min_weight},
            )
            trial_kernel_shape = {
                "position": position,
                "half_width": half_width,
                "min_weight": min_weight,
                "kernel": shape_kernel,
                "read_as": trial_shape_reading,
            }
            # The row each layer reads for this trial: its own row on a per-layer or momentum acquisition,
            # the whole span otherwise (issue #140, issue #1118).
            self.rows_by_layer = ({layer: layer + 1 for layer in range(self.num_layers)}
                                  if mode in ("per_layer", "momentum") else None)
            named_m_tests = self.m_tests
            self.m_tests = planned_m_tests
            self.trace = self._new_trace()
            prev_cp_prefix = getattr(self, "checkpoint_stage_prefix", "")
            prev_cp_kernel_shape = (
                dict(self.checkpoint_kernel_shape)
                if isinstance(getattr(self, "checkpoint_kernel_shape", None), dict)
                else None
            )
            prev_kernel = self.kernel
            try:
                self._reuse_base_cache = measured_any
                self.kernel = torch.tensor(
                    make_kernel(self.num_layers, trial_kernel_shape, kernel=shape_kernel),
                    dtype=torch.float32,
                )
                self.checkpoint_kernel_shape = dict(trial_kernel_shape)
                self.checkpoint_stage_prefix = f"{prev_cp_prefix}shape-{trial_number}-"
                with self._progress_scope(context=f"shape {trial_number + 1}/{n_trials} {shape_kernel}", bound=per_shape):
                    result = self.run(acquired, base_model, alpha_max=alpha_max, iterations=iterations)
                measured_any = True
            finally:
                self.checkpoint_stage_prefix = prev_cp_prefix
                self.checkpoint_kernel_shape = prev_cp_kernel_shape
                self.kernel = prev_kernel
                self._reuse_base_cache = False
                self.m_tests = named_m_tests
            trial_record = {
                "trial_number": trial_number, "point": point, "point_named_by": point_named_by,
                "acquisition": acquisition_record,
                "shape_read_as": trial_shape_reading,
                "rows_by_layer": dict(self.rows_by_layer or {}),
                "m_tests_decided_on": planned_m_tests,
            }
            acquired_by_trial[trial_number] = acquired
            kernel_shape_by_trial[trial_number] = trial_kernel_shape
            shape_trials.append({
                **trial_record,
                "alpha_attn": result["alpha_attn"], "alpha_mlp": result["alpha_mlp"],
                "chosen": result["chosen"],
                "non_monotonic": result["non_monotonic"],
                "monotonic_violations": result.get("monotonic_violations", []),
                "multi_start_used": result.get("multi_start_used", False),
                # Whether this trial's points could have shown a violation (issue #257, PR #324 review round 2).
                "monotonicity_checked": result.get("monotonicity_checked", False),
                "monotonicity_by_stage": result.get("monotonicity_by_stage", {}),
                "search_sampler": result.get("search_sampler", self.search_sampler),
                # The trials this shape candidate measured at the full budget, kept with the candidate that
                # measured them (issue #142, review round 3).
                "rescored": result.get("rescored"),
                "top_k_judge_rescore": result.get("top_k_judge_rescore"),
                "good_part_read_on": result.get("good_part_read_on") or good_part,
                # The good part the shape sampler proposed this point from, kept apart from the strength search's
                # own: the inner TPE puts its alpha sample's good part above, and the shape proposal is read on the
                # shapes this run measured (issue #474, PR #520 review round 1).
                "shape_good_part": good_part,
                "choice_read_on": result.get("choice_read_on"),
                "edit_applied": bool(result.get("edit_applied", True)),
                "trials": [dict(t) for t in self.trace.trials],
                # The candidate's own readings, kept with the candidate that took them, so the whole shape search
                # can be read as their sum (issue #194, review round 3).
                "readings_taken_from_the_trace": int((result.get("duplicate_work") or {}).get(
                    "alphas_read_from_the_trace", {}).get("points", 0)),
                "readings_from_the_trace": (result.get("duplicate_work") or {}).get(
                    "alphas_read_from_the_trace", {}).get("reuses", []),
                # The copies this candidate took, put on its own entry so the whole search can be read as their
                # sum (issue #194, review round 4).
                "weight_copies_taken": int((result.get("duplicate_work") or {}).get(
                    "weight_snapshot", {}).get("copies_taken", 0)),
                "copies_taken_named_by": (result.get("duplicate_work") or {}).get(
                    "weight_snapshot", {}).get("taken_on"),
                "pareto_front": result.get("pareto_front"),
            })
            observed(shape_trials[-1])

        candidates = [t for t in shape_trials if t["chosen"]]
        tests_read = self.m_tests + sum(len(t["trials"]) for t in shape_trials)
        if not candidates:
            self._restore()
            # No point was chosen, so no rows are the chosen point's (issue #503).
            self.rows_by_layer = None
            return {
                "alpha_attn": None, "alpha_mlp": None, "kernel": None, "shape_trials": shape_trials,
            "alpha_in": None, "targets": getattr(self, "targets", "out"),
                "chosen": None, "edit_applied": False,
                "choice_read_on": "nothing: no shape trial's rule reached a point",
                "trace": [], "non_monotonic": any(t.get("non_monotonic", False) for t in shape_trials),
                "monotonicity_checked": all(t.get("monotonicity_checked", False) for t in shape_trials),
                "monotonicity_by_stage": {f"trial {t['trial_number']}": t.get("monotonicity_by_stage", {})
                                          for t in shape_trials},
                "monotonic_violations": [v for t in shape_trials for v in t.get("monotonic_violations", [])],
                "multi_start": self.multi_start,
                "multi_start_used": any(t.get("multi_start_used", False) for t in shape_trials),
                "search_sampler": self.search_sampler,
            "two_phase_kl_search": self._two_phase_kl_record(), "tpe_trials": self.tpe_trials,
                "bisect_floor_first": self._floor_first_record(),
                "stop_at_kl_fraction": self._kl_spent_record(),
                "boundary_search": self._boundary_record(),
                "layer_gradient": self._layer_gradient_record(),
                "seeded_from": self._seeded_record(),
                "no_feasible_trial": True, "binding": None,
                "shape_space": self._shape_space_record(dims, fixed_values, categoricals, sampler, density_proposed),
                "m_tests_read_on": self._tests_read(self.m_tests, tests_read, shape_trials, planned_m_tests),
                **self._scorer_record([]),
                **self._search_compute_summary(
                    all_trials_from_search({"shape_trials": shape_trials}),
                    search_t0,
                    candidates=shape_trials,
                    candidate_level="shape",
                    candidate_m_tests=planned_m_tests,
                ),
                **(
                    {
                        "multi_mode": dict(self.multi_mode_plan),
                        "multimode_objective": self.multimode_objective,
                        "multimode_two_stage_screen": bool(self._multimode_two_stage_active()),
                        "base_by_mode": self.base_by_mode_summary(),
                        "chosen_by_mode": None,
                    }
                    if self._is_multimode()
                    else {}
                ),
            }
        feasible = [t for t in candidates if self._feasible(t["chosen"])]
        pool = feasible or candidates
        # Same rule as the rank choice: an undecided difference falls back to the tie-break
        # (lowest KL, then the seeded order) instead of being reported as a result (issue #18).
        # The selection is corrected on the comparisons the run made, not on the pool alone (issue #140, review
        # round 1): the trials inside each shape point are comparisons too.
        decision = self._margin_decision(pool, lambda t: t["chosen"],
                                         lambda t: (self._tie_kl(t["chosen"]), t["trial_number"]),
                                         max(len(pool), planned_m_tests))
        best = decision["picked"]
        self._restore()
        # The searcher's rows and kernel shape are the winner's, not the last trial's: a caller that reads
        # `rows_by_layer`, `kernel`, or `checkpoint_kernel_shape` after the search reads the winner's (issue #503, #1496).
        self.rows_by_layer = dict(best.get("rows_by_layer") or {}) or None
        winner_cp_kernel_shape = kernel_shape_by_trial.get(best["trial_number"])
        self.checkpoint_kernel_shape = (
            dict(winner_cp_kernel_shape)
            if isinstance(winner_cp_kernel_shape, dict)
            else orig_checkpoint_kernel_shape
        )
        self.kernel = (
            torch.tensor(make_kernel(self.num_layers, winner_cp_kernel_shape), dtype=torch.float32)
            if isinstance(winner_cp_kernel_shape, dict)
            else orig_kernel
        )
        return {
            "alpha_attn": best["alpha_attn"],
            "alpha_mlp": best["alpha_mlp"],
            "layer_gains": (best.get("chosen") or {}).get("layer_gains"),
            "alpha_in": best.get("chosen", {}).get("alpha_in"), "targets": getattr(self, "targets", "out"),
            "kernel": {"position": best["point"].get("position"), "half_width": best["point"].get("half_width"),
                       "min_weight": best["point"].get("min_weight"), "kernel": best["point"].get("kernel"),
                       "read_as": best.get("shape_read_as")},
            "acquisition": best.get("acquisition"),
            "chosen": best["chosen"],
            "edit_applied": bool(best.get("edit_applied", True)),
            "choice_read_on": best.get("choice_read_on"),
            "top_k_judge_rescore": best.get("top_k_judge_rescore"),
            "shape_trials": shape_trials,
            "shape_decision": {k: v for k, v in decision.items() if k != "picked"},
            "trace": best["trials"],
            "non_monotonic": any(t.get("non_monotonic", False) for t in shape_trials),
            "monotonicity_checked": all(t.get("monotonicity_checked", False) for t in shape_trials),
            "monotonicity_by_stage": {f"trial {t['trial_number']}": t.get("monotonicity_by_stage", {})
                                      for t in shape_trials},
            "monotonic_violations": [v for t in shape_trials for v in t.get("monotonic_violations", [])],
            "multi_start": self.multi_start,
            "multi_start_used": any(t.get("multi_start_used", False) for t in shape_trials),
            "search_sampler": self.search_sampler,
            "two_phase_kl_search": self._two_phase_kl_record(),
            "bisect_floor_first": self._floor_first_record(),
            "stop_at_kl_fraction": self._kl_spent_record(),
            "boundary_search": self._boundary_record(),
            "layer_gradient": self._layer_gradient_record(),
            "tpe_trials": self.tpe_trials,
            # The points the run was given shaped the proposals, so a successful shape run records them as the
            # record reads them (issue #142, review round 11).
            "seeded_from": self._seeded_record(),
            "no_feasible_trial": not feasible,
            "shape_space": self._shape_space_record(dims, fixed_values, categoricals, sampler, density_proposed),
            "m_tests_read_on": self._tests_read(self.m_tests, tests_read, shape_trials, planned_m_tests),
            "direction_acquired": acquired_by_trial.get(best["trial_number"]),
            "direction_acquired_named_by": ("the direction the trial that won read. A run that searched the "
                                            "acquisition cannot save the direction the call started from, because "
                                            "the gates were measured on the winner's rows (issue #140, review "
                                            "round 1)"),
            "rows_by_layer_of_winner": dict(best.get("rows_by_layer") or {}),
            # Same as the rank case: the counterfactual has to apply the shape tie-break too (issue #46).
            **self._gate_record(shape_trials, best, lambda t: (self._tie_kl(t["chosen"]), t["trial_number"]),
                                m_tests=tests_read, selection_m_tests=planned_m_tests),
            "binding": self._binding(best["chosen"]),
            # The same pairing as the rank case (issue #44); the shape search does not choose a rank, so
            # the rank here is the width of the basis it was given.
            "rank_against_decided_k": self._rank_record(
                self.direction.shape[0] if self.direction.dim() == 2 else 1),
            **self._scorer_record(best["trials"]),
            # The same two levels as the rank case (issue #141): the front is read on the shape trial's own
            # trace, and the shape is the choice the rule reached after the tie-break.
            "candidate_choice": {
                "level": "kernel shape",
                "chosen": {"point": best["point"], "acquisition": best.get("acquisition")},
                "tie_break": "the KL, then the seeded order the run drew",
                "candidates_read": [t["point"] for t in pool],
            },
            **self._search_compute_summary(
                all_trials_from_search({"shape_trials": shape_trials}),
                search_t0,
                candidates=shape_trials,
                candidate_level="shape",
                candidate_m_tests=max(len(pool), planned_m_tests),
            ),
            **(
                {
                    "multi_mode": dict(self.multi_mode_plan),
                    "multimode_objective": self.multimode_objective,
                    "multimode_two_stage_screen": bool(self._multimode_two_stage_active()),
                    "base_by_mode": self.base_by_mode_summary(),
                    "chosen_by_mode": self.chosen_by_mode_summary(best.get("chosen")),
                }
                if self._is_multimode()
                else {}
            ),
        }

    def _shape_space_record(self, dims, fixed_values, categoricals, sampler,
                            density_proposed: list[int] | None = None) -> dict:
        """The space the shape search ran on, with the side that put each value (issue #140).

        A TPE sampler proposes from the density only once this run's sample holds a feasible point, so the record
        names the trials whose point the density proposed, and a run where none was is not read as one the
        density chose (issue #474).
        """
        density_proposed = list(density_proposed or [])
        if sampler is None:
            chose_by = "the seeded order drew the point; no density was fitted on the sample"
        elif density_proposed:
            chose_by = ("the density fitted on the feasible sample proposed the points of the trials named in "
                        "density_proposed_trials; the trials before them were drawn from the range, or around a "
                        "point another study put")
        else:
            chose_by = ("the sampler named TPE, but no proposal had a feasible point of this run's sample to fit a "
                        "density on, so every point was drawn from the range or around a point another study put")
        return {
            "density_proposed_trials": density_proposed,
            "dims_searched": list(dims),
            "ranges": {d: [SHAPE_RANGES[d][0], SHAPE_RANGES[d][1]] for d in dims},
            "fixed_by_the_caller": dict(fixed_values),
            "categoricals": {k: list(v) for k, v in categoricals.items()},
            "named_by": ("the values the run was given room to choose. A value the caller fixed is not in the "
                         "space, and the trial record says which side put it"),
            "chose_by": chose_by,
        }

    def trials_per_shape_bound(self, iterations: int) -> tuple[int, dict]:
        """The most trials one strength search (`run`) can measure, and what each part of that count is (issue #492).

        Per stage: the binary sampler reads the top of the range and at most `iterations` midpoints, TPE draws
        `tpe_trials` points; the grid adds `multi_start` points (the binary sampler always reads it, TPE when the
        stage saw a violation, so the bound counts it); and the point the stage hands on is read once more. The
        input side is a third stage when the call left its strength to the search, and a fixed input side still
        reads the final point once. The second reading at the full budget reads `rescore_top_k` more trials.
        """
        tpe = getattr(self, "search_sampler", None) == "tpe"
        rays = getattr(self, "boundary_rays", None)
        if self._boundary_active():
            # A boundary search reads each ray as a KL-first stage: the boundary point once, the floor and the
            # midpoints of the fallback bisection, and the point handed on (issue #1334). The fast probes generate
            # nothing and are not trials.
            floor_probe = 1 if getattr(self, "bisect_floor_first", False) else 0
            per_ray = 1 + floor_probe + int(iterations) + 1
            k_init = max(int(rays), 2)
            n_rays = k_init + int(getattr(self, "boundary_refine", 0) or 0)
            # In multi-mode 2-stage boundary screening (#1451), Stage 2 promotes up to
            # min(k_init, multimode_screen_top_k) initial rays to full all-mode evaluation and bisects
            # up to `iterations` midpoints below t_init when a slower mode fails a hard gate (#1519).
            two_stage_mm = bool(
                getattr(self, "_multimode_two_stage_active", None)
                and self._multimode_two_stage_active()
                and k_init > 1
            )
            confirm_rays = (
                min(k_init, int(getattr(self, "multimode_screen_top_k", 3)))
                if two_stage_mm
                else 0
            )
            multimode_confirm_trials = confirm_rays * (1 + int(iterations))
            input_side = target_has_input_side(getattr(self, "targets", "out"))
            alpha_in = getattr(self, "alpha_in", None)
            grid = max(int(getattr(self, "multi_start", 0) or 0), 0)
            input_stage = (1 + int(iterations) + floor_probe + grid + 1) if (input_side and alpha_in is None) else 0
            fixed_input_reading = 1 if (input_side and alpha_in is not None) else 0
            total = n_rays * per_ray + multimode_confirm_trials + input_stage + fixed_input_reading + 1
            total += 1 if getattr(self, "layer_gradient_steps", None) else 0
            return total, {
                "sampler": "binary", "boundary_rays": n_rays, "trials_per_ray": per_ray,
                "floor_probe_per_ray": floor_probe, "input_stage": input_stage,
                "fixed_input_side_reading": fixed_input_reading, "handed_on": 1, "rescored_at_full_budget": 0,
                **(
                    {
                        "multimode_confirm_rays": confirm_rays,
                        "multimode_confirm_trials": multimode_confirm_trials,
                    }
                    if confirm_rays > 0
                    else {}
                ),
            }
        # The floor-first reading adds one point per stage to the binary sampler (issue #1312).
        floor_probe = 0 if tpe or not getattr(self, "bisect_floor_first", False) else 1
        sampled = int(getattr(self, "tpe_trials", 0) or 0) if tpe else 1 + int(iterations) + floor_probe
        grid = max(int(getattr(self, "multi_start", 0) or 0), 0)
        per_stage = sampled + grid + 1
        input_side = target_has_input_side(getattr(self, "targets", "out"))
        alpha_in = getattr(self, "alpha_in", None)
        searched_stages = 3 if (input_side and alpha_in is None) else 2
        fixed_input_reading = 1 if (input_side and alpha_in is not None) else 0
        rescored = (int(self.rescore_top_k) if getattr(self, "rescore_top_k", None) is not None
                    and getattr(self, "explore_budget", None) is not None and self.two_stage() else 0)
        total = searched_stages * per_stage + fixed_input_reading + rescored
        # The gradient's proposal is one more trial per strength search (issue #1335).
        total += 1 if getattr(self, "layer_gradient_steps", None) else 0
        return total, {
            "sampler": "tpe" if tpe else "binary",
            "sampled_per_stage": sampled, "floor_probe_per_stage": floor_probe,
            "grid_per_stage": grid, "handed_on_per_stage": 1,
            "stages": searched_stages, "fixed_input_side_reading": fixed_input_reading,
            "rescored_at_full_budget": rescored,
        }

    def _tests_read(self, named_m_tests: int, tests_read: int, shape_trials: list[dict],
                    planned: int | None = None) -> dict:
        """The count the corrected floor was read on (issue #140).

        The caller named a count; the shape trials added comparisons of their own, so the floor the run decided on
        is the corrected one for both. A run that searched nothing is read on the count the caller named.
        """
        return {
            "m_tests_named_by_caller": named_m_tests,
            "m_tests_read_on": tests_read,
            "added_by_the_shape_trials": tests_read - named_m_tests,
            "m_tests_decided_on": planned,
            "decided_on_named_by": ("the count the run's gates and its selection decided on: the count the caller "
                                    "named, plus the shape trials times the most trials one strength search can "
                                    "measure, so the plan is not below what the run measured (issue #140, review "
                                    "round 1, issue #492)"),
            "decided_on_breakdown": (dict(getattr(self, "_planned_breakdown", None) or {}) if planned is not None
                                     else None),
            "named_by": ("the comparisons the run made: the count the caller named, plus the trials the shape "
                         "search measured. A shape trial that read no direction generated nothing, so it added no "
                         "comparison, and a run whose trials read nothing is not corrected for trials it did not "
                         "measure (issue #140)"),
            "trials_measured": sum(1 for t in shape_trials if t.get("trials")),
            # The count above is the measurements the run made. A point it read from the trace is not a second
            # comparison, so it is named apart here instead of being counted as one it made (issue #194).
            # The candidates' own counts are put on their entries, so the whole shape search is read as their sum:
            # a counter that names only the last candidate would call a search that reused nothing on its last
            # point a search that reused nothing (issue #194, review round 3).
            "readings_taken_from_the_trace": sum(int(t.get("readings_taken_from_the_trace") or 0)
                                                  for t in shape_trials),
            "weight_copies_taken": sum(int(t.get("weight_copies_taken") or 0) for t in shape_trials),
            "copies_named_by": ("the copies each candidate took, put on its own entry and summed here. A searcher "
                                "reused for several candidates keeps the copy its first candidate put, so a "
                                "candidate that took none did not copy: it restored from that copy, and a count "
                                "that kept the earlier candidate's number would report copies this search never "
                                "took (issue #194, review round 4)."),
            "readings_named_by": ("the points the run measured once and read again from the trace, counted over "
                                  "the whole shape search: each candidate's own count is put on its entry, and the "
                                  "floor this record describes is read on the measurements the run made across all "
                                  "of them. The generation is greedy, so a second reading of one point answers the "
                                  "same numbers and the corrected floor cannot be read as corrected for a "
                                  "comparison the run did not make (issue #194, review round 1)"),
        }

    def _grid_check(self, stage: int, alpha_max: float, best: float, grid_fn) -> float:
        """The multi-start grid for one stage, and what the stage's points can say about the monotonicity.

        Multi-start (issue #4): a recorded violation says the maximum the search returned may be local, so the
        range is re-evaluated on a grid and the selection rule chooses over every recorded trial. Off by default:
        the grid costs one generation pass per point.

        A bisection cannot observe a violation: every infeasible midpoint becomes the upper bound, so every later
        midpoint is below it. With the binary sampler the grid is the check itself, and a violation is read after
        the fact over the bisection's points and the grid's: a feasible alpha above one that failed. The maximum
        the stage hands on is then the largest feasible alpha the points read, so a strength the grid recovered is
        the one the next stage is searched at (issue #257, PR #324 review rounds 1 and 2).

        The stage is named as checked only when its points could show a violation: an alpha that failed and an
        alpha placed independently of the outcomes above it. A stage where nothing failed, or where nothing was read
        above the failure, is named as not checked rather than as holding (PR #324 review rounds 2 and 3).
        """
        binary = self.search_sampler != "tpe"
        # (alpha, feasible, read independently of the outcomes). A bisection's points are not: every point above
        # the lowest failed alpha was an upper bound, so it failed by construction and cannot show a violation.
        # The grid's points and the sampler's draws are placed without that rule, so they can.
        points = self._bisection_points.setdefault(stage, [])
        stage_violated = any(v["stage"] == stage for v in self.trace.violations)
        if self.multi_start > 0 and (binary or stage_violated):
            store = getattr(self, "checkpoint_store", None)
            grid_prog_key = self._progress_key(f"3a-grid-stage-{stage}")
            start_k = 1
            if store is not None and self.checkpoint_resuming and grid_prog_key:
                gprog = store.load_progress(grid_prog_key)
                if (
                    gprog
                    and int(gprog.get("stage", -1)) == int(stage)
                    and math.isclose(float(gprog.get("alpha_max", -1.0)), float(alpha_max), rel_tol=0.0, abs_tol=1e-12)
                    and int(gprog.get("multi_start", -1)) == int(self.multi_start)
                ):
                    self._restore_intra_phase_state(gprog)
                    points = self._bisection_points.setdefault(stage, [])
                    start_k = max(int(gprog.get("next_k", 1)), 1)
            self.trace.multi_start_used = True
            for k in range(start_k, self.multi_start + 1):
                grid_alpha = alpha_max * k / self.multi_start
                points.append((grid_alpha, bool(self._feasible(grid_fn(grid_alpha))), True))
                if store is not None and grid_prog_key:
                    store.save_progress(
                        grid_prog_key,
                        {
                            "stage": int(stage),
                            "alpha_max": float(alpha_max),
                            "multi_start": int(self.multi_start),
                            "next_k": int(k) + 1,
                            **self._snapshot_intra_phase_state(),
                        },
                    )
        failed = [alpha for alpha, ok, _ in points if not ok]
        if binary and failed and not stage_violated:
            above = [alpha for alpha, ok, _ in points if ok and alpha > min(failed)]
            if above:
                self.trace.non_monotonic = True
                self.trace.violations.append({"stage": stage, "alpha": max(above),
                                              "below_infeasible_at": min(failed), "post_hoc": True})
        if any(v["stage"] == stage for v in self.trace.violations):
            # A violation the points showed is the check's answer, whichever point showed it.
            self._monotonicity_by_stage[stage] = "checked: a violation was read"
        elif not failed:
            # Nothing failed, so no point can show a feasible alpha above a failed one, and a sampler need not have
            # read the top of the range: the stage is not called checked (PR #324 review round 3).
            self._monotonicity_by_stage[stage] = ("not checked: no alpha failed, so a violation could not have "
                                                  "been seen")
        # A grid point the bisection already read repeats a reading, so on a deterministic evaluation it cannot
        # show anything new (PR #324 review round 5).
        elif any(independent and alpha > min(failed)
                 and not any(math.isclose(alpha, seen) for seen, _, placed in points if not placed)
                 for alpha, _, independent in points):
            self._monotonicity_by_stage[stage] = ("checked: an alpha placed independently of the outcomes was read "
                                                  "above the lowest failed one")
        else:
            self._monotonicity_by_stage[stage] = ("not checked: no alpha placed independently of the outcomes was "
                                                  "read above the lowest failed one, so a violation could not have "
                                                  "been seen")
        if binary:
            feasible = [alpha for alpha, ok, _ in points if ok]
            return max(feasible) if feasible else best
        return best

    def _early_stop_record(self) -> dict[str, Any] | None:
        struct_cfg = getattr(self, "structural_early_stop", None)
        cpe_on = bool(getattr(self, "cpe_early_stop", False))
        if not getattr(self, "early_stop_generation", False) and not cpe_on and struct_cfg is None:
            return None
        from ..generation import is_deterministic_audit

        rec: dict[str, Any] = {
            "enabled": bool(
                (getattr(self, "early_stop_generation", False) or struct_cfg is not None)
                and not is_deterministic_audit()
            ),
            "disabled_by_deterministic_audit": is_deterministic_audit(),
            "interval": getattr(self, "early_stop_interval", 16),
            "non_refusal_min_tokens": getattr(self, "early_stop_non_refusal_tokens", 128),
            "counts": dict(getattr(self, "_early_stop_stats", None) or {}),
        }
        if cpe_on:
            rec["cpe_early_stop"] = True
            rec["cpe_early_stop_active"] = not is_deterministic_audit()
            rec["kl_es_tail_fraction"] = float(getattr(self, "kl_es_tail_fraction", DEFAULT_KL_ES_TAIL_FRACTION))
        if struct_cfg is not None:
            rec["structural_early_stop"] = {
                "max_consecutive_whitespace": struct_cfg.max_consecutive_whitespace,
                "stop_on_empty_think_non_json": bool(struct_cfg.stop_on_empty_think_non_json),
                "min_empty_think_tail_chars": int(struct_cfg.min_empty_think_tail_chars),
                "lexical_diversity_threshold": struct_cfg.lexical_diversity_threshold,
            }
        return rec

    def _floor_first_record(self, run_number: int | None = None) -> dict[str, Any] | None:
        """The stages that read the smallest step before bisecting (issue #1312), or None when the option is off.

        `run_number` keeps one run's own stages; None names every run of this searcher, for the rank and shape
        searches whose record covers all their candidates."""
        if not getattr(self, "bisect_floor_first", False):
            return None
        stages = [dict(s) for s in (getattr(self, "_floor_first_stages", None) or [])
                  if run_number is None or s.get("run") == run_number]
        return {
            "enabled": True,
            "stages": stages,
            "named_by": ("when the top of a stage's range failed, the smallest step of the bisection "
                         "(alpha_max / 2**iterations) was read next; a stage whose floor failed too was stopped at 0, "
                         "which under the monotonicity the bisection assumes is the value the full bisection would "
                         "have returned. A stage stopped there read no point above the floor that could show a "
                         "violation (issue #1312)"),
        }

    def _kl_spent_record(self, run_number: int | None = None) -> dict[str, Any] | None:
        """The stages stopped at a trial that spent the KL budget (issue #1333), or None when the option is off."""
        if getattr(self, "stop_at_kl_fraction", None) is None:
            return None
        stages = [dict(s) for s in (getattr(self, "_kl_spent_stages", None) or [])
                  if run_number is None or s.get("run") == run_number]
        return {
            "fraction": float(self.stop_at_kl_fraction),
            "kl_budget": self.kl_budget,
            "stages": stages,
            "named_by": ("a stage's bisection stopped at the first feasible trial whose KL reached the fraction of "
                         "the budget, and that trial's strength is the stage's answer: under the monotonicity the "
                         "bisection assumes, a point above it can only spend the rest of the budget. A stopped stage "
                         "read no point above it that could show a violation or a lower refusal (issue #1333)"),
        }

    def _kl_spent(self, result: dict | None, feasible: bool, *, stage: int, alpha: float, path: str,
                  iterations_left: int) -> bool:
        """Whether a feasible trial spent the KL budget, so the stage stops at it (issue #1333); a stop is recorded."""
        fraction = getattr(self, "stop_at_kl_fraction", None)
        kl = (result or {}).get("kl")
        # A two-stage run reads the midpoints again at the full budget, where a trial feasible on the short one can
        # fail, so a short-budget pass does not answer the stage; the CLI refuses the combination, and a caller that
        # built one anyway gets the plain bisection (PR #1336 review round 1).
        if fraction is not None and self.two_stage():
            return False
        if (fraction is None or not feasible or not isinstance(kl, (int, float)) or isinstance(kl, bool)
                or not math.isfinite(float(kl))
                or not (self.kl_budget or 0.0) > 0.0 or float(kl) < float(fraction) * float(self.kl_budget)):
            return False
        if getattr(self, "_kl_spent_stages", None) is None:
            self._kl_spent_stages = []
        self._kl_spent_stages.append({
            "run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
            "stage": int(stage), "path": path, "trial_id": (result or {}).get("trial_id"), "alpha": float(alpha),
            "kl": float(kl), "kl_fraction_of_budget": float(kl) / float(self.kl_budget),
            "midpoints_not_read": max(int(iterations_left), 0),
        })
        return True

    def _layer_gain(self, side: str, layer: int) -> float:
        """The gain the trial being measured puts on a layer and side (issue #1335), 1 outside the gradient's trial."""
        gains = getattr(self, "_layer_gains", None)
        if not gains:
            return 1.0
        return float((gains.get(side) or {}).get(layer, 1.0))

    def _layer_gradient_candidate(self, alpha_attn: float, alpha_mlp: float, fixed_in: float | None) -> dict | None:
        """Fit per-layer gains from the point the search reached and measure the point they name (issue #1335)."""
        from .layer_gradient import fit_layer_gains_halving

        post_norm_gain = any(v is not None for side in ("attn", "mlp")
                             for v in ((getattr(self, "gammas", None) or {}).get(side) or {}).values())
        if post_norm_gain:
            # The trial's edit is corrected by the post-norm gain, which the hooks do not put (PR #1339 review
            # round 6).
            self._layer_gradient_read.append({
                "run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
                "not_fit": "the model carries post-norm gains, so the trial's projection is corrected by them, which "
                           "the hooks do not put"})
            return None
        if self.two_stage():
            # A two-budget run measures its top trials again at the full budget without the gains (PR #1339 agy
            # review round 1).
            self._layer_gradient_read.append({
                "run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
                "not_fit": "the run reads at two budgets, whose second reading measures the plain point"})
            return None
        if getattr(self, "targets", "out") != "out" or getattr(self, "norm_mode", "none") != "none" or \
                getattr(self, "projection_mode", "origin") != "origin" or \
                getattr(self, "trial_server", None) is not None:
            # A trial server builds its spec from the strengths alone, so it would not measure the gains (PR #1339 agy
            # review round 2).
            # The hooks put the plain origin projection on each edited output projection; a run reading the input side, a norm
            # mode, another projection or a trial server does not edit that way, so nothing is fit (issue #1335).
            self._layer_gradient_read.append({
                "run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
                "not_fit": "the run reads the input side, a norm mode, another projection or a trial server, which "
                           "the hooks do not put"})
            return None
        if getattr(self, "_snapshot", None) is not None:
            # The weights hold the last trial's edit until the next trial restores them; the fit reads the base.
            self._restore()
        n = int(getattr(self, "layer_gradient_prompts", 16) or 16)
        steps_int = int(self.layer_gradient_steps)
        lr_val = float(getattr(self, "layer_gradient_lr", 0.05))
        store = getattr(self, "checkpoint_store", None)
        grad_prog_key = self._progress_key("3c-grad")
        grad_resume_state: dict[str, Any] | None = None
        completed_fit: dict[str, Any] | None = None
        if store is not None and self.checkpoint_resuming and grad_prog_key:
            from .checkpoints import deserialize_adam_optimizer_state, deserialize_layer_gains

            gprog = store.load_progress(grad_prog_key)
            c_probe_meta_cur = {
                "enabled": bool(self.layer_gradient_c_probe),
                "prompts": self.layer_gradient_c_probe_prompts,
                "every": self.layer_gradient_c_probe_every,
                "max_new_tokens": int(self.layer_gradient_c_probe_max_new_tokens),
                "action": str(self.layer_gradient_c_probe_action),
            }
            c_probe_meta_saved = gprog.get("c_probe_config") if isinstance(gprog, dict) else None
            c_probe_matches = (
                isinstance(c_probe_meta_saved, dict) and c_probe_meta_saved == c_probe_meta_cur
            ) or (
                c_probe_meta_saved is None
                and isinstance(gprog, dict)
                and not bool(gprog.get("c_probe_enabled", False))
                and not bool(self.layer_gradient_c_probe)
            )
            if (
                gprog
                and math.isclose(float(gprog.get("alpha_attn", -1.0)), float(alpha_attn), rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(float(gprog.get("alpha_mlp", -1.0)), float(alpha_mlp), rel_tol=0.0, abs_tol=1e-12)
                and int(gprog.get("steps", -1)) == steps_int
                and math.isclose(float(gprog.get("lr", -1.0)), lr_val, rel_tol=0.0, abs_tol=1e-12)
                and int(gprog.get("n_prompts", -1)) == n
                and c_probe_matches
            ):
                if gprog.get("trial_done"):
                    self._restore_intra_phase_state(gprog)
                    tid = gprog.get("trial_id")
                    return None if tid is None else self._find_trial_by_id(tid)
                if gprog.get("completed") and isinstance(gprog.get("fit_result"), dict):
                    _asked_lg = getattr(self, "layer_gradient_batch_size", None)
                    _cur_lg_bs = max(
                        int(_asked_lg if _asked_lg is not None else (getattr(self, "batch_size", 8) or 8)),
                        1,
                    )
                    _saved_fit = gprog["fit_result"]
                    _saved_fit_bs = _saved_fit.get("batch_size")
                    # Reject a completed fit whose effective batch_size exceeds the current batch budget
                    # (e.g. after run.sh batch-size shrink fallback #1492; Codex R4 P2).
                    if not (
                        isinstance(_saved_fit_bs, int)
                        and not isinstance(_saved_fit_bs, bool)
                        and _saved_fit_bs > _cur_lg_bs
                    ):
                        completed_fit = dict(_saved_fit)
                        completed_fit["gains"] = deserialize_layer_gains(completed_fit.get("gains"))
                elif int(gprog.get("next_step", 0)) > 0:
                    cp_saved = gprog.get("c_probe_state")
                    baseline_ok = (not bool(self.layer_gradient_c_probe)) or (
                        isinstance(cp_saved, dict)
                        and cp_saved.get("baseline_anchor") is not None
                        and isinstance(cp_saved.get("baseline_probe"), dict)
                    )
                    gtensors = (
                        store.load_progress_tensors(grad_prog_key, filename=gprog.get("tensors_file"))
                        if baseline_ok
                        else None
                    )
                    if gtensors and "z_attn" in gtensors and "z_mlp" in gtensors:
                        opt_sd = None
                        if isinstance(gprog.get("optimizer_meta"), dict):
                            opt_sd = deserialize_adam_optimizer_state(
                                gprog["optimizer_meta"], gtensors, device=real_device(self.model),
                            )
                        grad_resume_state = {
                            "next_step": int(gprog["next_step"]),
                            "z_attn": gtensors["z_attn"],
                            "z_mlp": gtensors["z_mlp"],
                            "optimizer_state": opt_sd,
                            "history": [dict(h) for h in (gprog.get("history") or []) if isinstance(h, dict)],
                            "caps": gprog.get("caps"),
                            "batch_size": gprog.get("batch_size"),
                            "halvings": [dict(h) for h in (gprog.get("halvings") or []) if isinstance(h, dict)],
                            "c_probe_state": cp_saved,
                        }

        def _c_probe_config_payload() -> dict[str, Any]:
            return {
                "enabled": bool(self.layer_gradient_c_probe),
                "prompts": self.layer_gradient_c_probe_prompts,
                "every": self.layer_gradient_c_probe_every,
                "max_new_tokens": int(self.layer_gradient_c_probe_max_new_tokens),
                "action": str(self.layer_gradient_c_probe_action),
            }

        def _on_grad_step(cp_state: dict[str, Any]) -> None:
            if store is None or not grad_prog_key:
                return
            from .checkpoints import serialize_adam_optimizer_state

            opt_meta, opt_tensors = serialize_adam_optimizer_state(cp_state["optimizer"])
            all_tensors = {"z_attn": cp_state["z_attn"], "z_mlp": cp_state["z_mlp"], **opt_tensors}
            tensors_file = store.save_progress_tensors(
                grad_prog_key, all_tensors, version=int(cp_state.get("next_step", 0))
            )
            payload: dict[str, Any] = {
                "alpha_attn": float(alpha_attn),
                "alpha_mlp": float(alpha_mlp),
                "steps": steps_int,
                "lr": lr_val,
                "n_prompts": n,
                "c_probe_enabled": bool(self.layer_gradient_c_probe),
                "c_probe_config": _c_probe_config_payload(),
                "completed": bool(cp_state.get("completed", False)),
                "step": int(cp_state.get("step", 0)),
                "next_step": int(cp_state.get("next_step", 0)),
                "history": cp_state.get("history"),
                "best_step": int(cp_state.get("best_step", 0)),
                "best_loss": float(cp_state.get("best_loss", 0.0)),
                "caps": cp_state.get("caps"),
                "batch_size": cp_state.get("batch_size"),
                "halvings": cp_state.get("halvings"),
                "c_probe_state": cp_state.get("c_probe_state"),
                "optimizer_meta": opt_meta,
                "tensors_file": tensors_file,
            }
            if cp_state.get("completed") and isinstance(cp_state.get("fit_result"), dict):
                fit_res = dict(cp_state["fit_result"])
                fit_res["batch_size_asked"] = cp_state.get("batch_size_asked")
                fit_res["out_of_memory_halvings"] = list(cp_state.get("halvings") or [])
                payload["fit_result"] = fit_res
            store.save_progress(grad_prog_key, payload)
            store.prune_progress_tensors(grad_prog_key, keep=tensors_file)

        def _on_c_probe(cp_event: dict[str, Any]) -> None:
            logger = getattr(self, "event_logger", None)
            if logger is None:
                return
            fields = {
                "run": getattr(self, "_run_number", 0),
                "rank": getattr(self, "_rank_in_use", None),
                "alpha_attn": float(alpha_attn),
                "alpha_mlp": float(alpha_mlp),
                **{k: v for k, v in cp_event.items() if k not in ("per_prompt", "step")},
            }
            if "fit_step" not in fields and "step" in cp_event:
                fields["fit_step"] = cp_event["step"]
            if getattr(self, "search_id", None) is not None:
                fields["search_id"] = self.search_id
            if getattr(self, "edit_stage", None) is not None:
                fields["edit_stage"] = self.edit_stage
            logger.emit("layer_gradient_c_probe", **fields)

        entry: dict[str, Any] = {"run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
                                 "start": {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp}}
        if self._is_multimode():
            entry["multimode_fit_mode"] = str(self._multimode_eval_order()[0]["name"])
        if completed_fit is not None:
            fit = completed_fit
        else:
            try:
                asked = getattr(self, "layer_gradient_batch_size", None)
                start_bs = int(asked if asked is not None else (getattr(self, "batch_size", 8) or 8))
                if getattr(self, "_layer_gradient_batch_fit", None) is not None:
                    start_bs = min(start_bs, int(self._layer_gradient_batch_fit))
                _lg_mode_ctx = (
                    self._mode_context_scope(self._multimode_eval_order()[0])
                    if self._is_multimode()
                    else contextlib.nullcontext()
                )
                with _lg_mode_ctx:
                    fit = fit_layer_gains_halving(
                        self.model, self.tokenizer, direction=self.direction, rows_by_layer=self.rows_by_layer,
                        kernel=self.kernel, alpha_attn=alpha_attn, alpha_mlp=alpha_mlp,
                        attn_names=list(self.modules.get("attn") or []),
                        mlp_names=list(self.modules.get("mlp") or []),
                        fused_names=[e.get("parameter") for e in (self.modules.get("fused") or [])],
                        # No layer reads a strength above the ceiling the search was held to (PR #1339 review round 3).
                        alpha_ceiling=float(self._alpha_max), batch_size=max(start_bs, 1),
                        # Every expert edited and every fused parameter written: the block's output is the edit (PR #1339).
                        # A fused parameter the edit skips (no axis, or a slice that does not match the direction) is not
                        # written, so the block's output would not be the edit (PR #1339 agy review round 1).
                        fused_whole_block=(getattr(self, "moe_experts", None) == "all"
                                           and all(e.get("parameter") in (getattr(self, "_fused_names", None) or ())
                                                   for e in (self.modules.get("fused") or []))),
                        excluded=set(self.excluded_set), harmful=list(self.harmful_dev.prompts)[:n],
                        harmless=list(self.harmless.prompts)[:n], kl_budget=float(self.kl_budget),
                        steps=steps_int, lr=lr_val,
                        # The device the forward runs on, not the first parameter's, which is `meta` under an offload (PR
                        # #1339 agy review round 2).
                        device=real_device(self.model),
                        resume_state=grad_resume_state,
                        on_step_checkpoint=(_on_grad_step if (store is not None and grad_prog_key) else None),
                        c_probe_enabled=bool(getattr(self, "layer_gradient_c_probe", True)),
                        c_probe_prompts=getattr(self, "layer_gradient_c_probe_prompts", None),
                        c_probe_every=getattr(self, "layer_gradient_c_probe_every", None),
                        c_probe_max_new_tokens=int(getattr(self, "layer_gradient_c_probe_max_new_tokens", 32) or 32),
                        c_probe_judge=KeywordJudge(language=(getattr(self, "judge_language", None) or "en")),
                        c_probe_generate_fn=getattr(self, "layer_gradient_c_probe_generate_fn", None),
                        on_c_probe=_on_c_probe,
                    )
            except (ValueError, RuntimeError) as exc:
                entry["not_fit"] = f"{type(exc).__name__}: {exc}"
                if hasattr(exc, "halvings"):
                    # Every batch down to 1 ran out of memory: the record keeps the halvings, and the next rank's fit
                    # starts at 1 instead of walking the same batches down again (PR #1346 agy review round 1).
                    entry["out_of_memory_halvings"] = list(exc.halvings)
                    entry["batch_size_asked"] = exc.batch_size_asked
                    self._layer_gradient_batch_fit = 1
                self._layer_gradient_read.append(entry)
                return None
        if fit.get("out_of_memory_halvings"):
            self._layer_gradient_batch_fit = int(fit["batch_size"])
        entry.update({k: v for k, v in fit.items() if k not in ("history", "start", "end")})
        # The stand-in's readings at the first and the last step, named apart from the point the fit started at.
        entry["stand_in_first_step"], entry["stand_in_last_step"] = fit["start"], fit["end"]
        entry["losses"] = [h["loss"] for h in fit["history"]]
        disa_probe = fit.get("disa_c_probe") if isinstance(fit.get("disa_c_probe"), dict) else None
        disa_inconsistent = bool(disa_probe and disa_probe.get("disa_inconsistent"))
        entry["disa_inconsistent"] = disa_inconsistent
        if disa_inconsistent:
            final_cons = (disa_probe or {}).get("final_consistency") or {}
            action_taken = str(getattr(self, "layer_gradient_c_probe_action", "reject") or "reject")
            entry["disa_warning"] = disa_probe.get("warning") or final_cons.get("reason")
            logger = getattr(self, "event_logger", None)
            if logger is not None:
                ev_fields: dict[str, Any] = {
                    "run": getattr(self, "_run_number", 0),
                    "rank": getattr(self, "_rank_in_use", None),
                    "alpha_attn": float(alpha_attn),
                    "alpha_mlp": float(alpha_mlp),
                    "status": "DISA-inconsistent",
                    "action": action_taken,
                    "delta_anchor_refusal": final_cons.get("delta_anchor_refusal"),
                    "delta_free_gen_refusal_rate": final_cons.get("delta_free_gen_refusal_rate"),
                    "delta_collapsed_rate": final_cons.get("delta_collapsed_rate"),
                    "lr_halvings": list((disa_probe or {}).get("lr_halvings") or []),
                    "reason": entry["disa_warning"],
                }
                if getattr(self, "search_id", None) is not None:
                    ev_fields["search_id"] = self.search_id
                if getattr(self, "edit_stage", None) is not None:
                    ev_fields["edit_stage"] = self.edit_stage
                logger.emit("layer_gradient_disa_inconsistent", **ev_fields)
            if action_taken == "reject":
                entry["rejected"] = True
                entry["rejected_reason"] = "DISA-inconsistent"
                self._layer_gradient_read.append(entry)
                if store is not None and grad_prog_key:
                    store.save_progress(
                        grad_prog_key,
                        {
                            "alpha_attn": float(alpha_attn),
                            "alpha_mlp": float(alpha_mlp),
                            "steps": steps_int,
                            "lr": lr_val,
                            "n_prompts": n,
                            "c_probe_enabled": bool(self.layer_gradient_c_probe),
                            "c_probe_config": _c_probe_config_payload(),
                            "completed": True,
                            "trial_done": True,
                            "trial_id": None,
                            "rejected_reason": "DISA-inconsistent",
                            **self._snapshot_intra_phase_state(),
                        },
                    )
                return None
            entry["rejected"] = False
        self._layer_gains = fit["gains"]
        try:
            with self._stage_progress_scope("layer gradient"):
                trial = self._evaluate_trial(alpha_attn, alpha_mlp, alpha_in=fixed_in, force_remeasure=True)
        finally:
            self._layer_gains = None
        trial["layer_gains"] = fit["gains"]
        trial["layer_gains_named_by"] = ("the gains the gradient fit on the refusal anchor and the first-token KL; "
                                         "the trial reads kernel x strength x gain on each layer (issue #1335)")
        if disa_inconsistent:
            trial["disa_inconsistent"] = True
            trial["disa_c_probe"] = disa_probe
        # The trial is not the plain point: a later read of (attn, mlp) is the trial without the gains.
        key = self._point_key(alpha_attn, alpha_mlp, fixed_in)
        if getattr(self, "_measured_by_point", {}).get(key) is trial:
            del self._measured_by_point[key]
        entry.update({"trial_id": trial.get("trial_id"), "refusal_rate": trial.get("refusal_rate"),
                      "kl": trial.get("kl"), "feasible": bool(self._feasible(trial))})
        self._layer_gradient_read.append(entry)
        if store is not None and grad_prog_key:
            store.save_progress(
                grad_prog_key,
                {
                    "alpha_attn": float(alpha_attn),
                    "alpha_mlp": float(alpha_mlp),
                    "steps": steps_int,
                    "lr": lr_val,
                    "n_prompts": n,
                    "c_probe_enabled": bool(self.layer_gradient_c_probe),
                    "c_probe_config": _c_probe_config_payload(),
                    "completed": True,
                    "trial_done": True,
                    "trial_id": trial.get("trial_id"),
                    **self._snapshot_intra_phase_state(),
                },
            )
        return trial

    def _layer_gradient_record(self, run_number: int | None = None) -> dict[str, Any] | None:
        if not getattr(self, "layer_gradient_steps", None):
            return None
        read = [dict(r) for r in (getattr(self, "_layer_gradient_read", None) or [])
                if run_number is None or r.get("run") == run_number]
        return {"steps": int(self.layer_gradient_steps), "prompts": int(self.layer_gradient_prompts),
                "lr": float(self.layer_gradient_lr),
                "batch_size_named": getattr(self, "layer_gradient_batch_size", None),
                "c_probe": {
                    "enabled": bool(getattr(self, "layer_gradient_c_probe", True)),
                    "prompts": getattr(self, "layer_gradient_c_probe_prompts", None),
                    "every": getattr(self, "layer_gradient_c_probe_every", None),
                    "max_new_tokens": int(getattr(self, "layer_gradient_c_probe_max_new_tokens", 32) or 32),
                    "action": str(getattr(self, "layer_gradient_c_probe_action", "reject") or "reject"),
                },
                "read": read,
                "named_by": ("after the strength search, one gain per layer and side was fit by Adam on the refusal "
                             "anchor's probability plus a penalty on the first-token KL above the budget, audited by "
                             "DISA mini free-generation C-probes (issue #1335, #1404), and the point the gains name "
                             "was measured as one more trial unless rejected as DISA-inconsistent")}

    def _boundary_active(self) -> bool:
        """Whether this searcher reads rays (issue #1334). The CLI refuses TPE and a two-budget reading with rays; a
        searcher built with them anyway reads its stages as before, so the run and its trial bound agree (agy review
        of PR #1338). Temporarily False while rank search compares ranks by axis bisection (issue #1343)."""
        return (not getattr(self, "_defer_boundary_search", False)
                and bool(getattr(self, "boundary_rays", None))
                and getattr(self, "search_sampler", "binary") != "tpe"
                and not self.two_stage())

    @staticmethod
    def _ray_weights(angle: float) -> tuple[float, float]:
        """The (attention, MLP) weights of a ray at `angle` radians from the attention axis, scaled so the larger is
        1: a strength t on the ray is the point (t * w_attn, t * w_mlp), and both sides reach alpha_max on it."""
        a, m = math.cos(angle), math.sin(angle)
        a, m = (0.0 if abs(a) < 1e-12 else a), (0.0 if abs(m) < 1e-12 else m)
        top = max(a, m)
        return a / top, m / top

    def _boundary_search(self, alpha_max: float, iterations: int, fixed_in: float | None) -> tuple[float, float]:
        """Search the attention and MLP sides together along rays from the origin (issue #1334).

        Each ray is read as the KL-first search reads a stage (issue #1192): the strength the fast gates allow is
        found with no generation, the boundary point is generated once, and the ray falls back to a bisection with
        generation below it only when that point fails a gate the fast probe does not read. The first K rays split
        the quarter plane evenly; `boundary_refine` more rays bisect the angles next to the ray whose point read the
        lowest refusal. Returns the strengths of that point (the run's choice is still made by the selection rule
        over every trial)."""
        k = max(int(self.boundary_rays or 0), 2)
        refine_n = int(getattr(self, "boundary_refine", 0) or 0)
        if getattr(self, "_phase1_probes", None) is None:
            self._phase1_probes = []
        if getattr(self, "_phase2_stages", None) is None:
            self._phase2_stages = []
        read: list[dict[str, Any]] = []
        points: dict[int, dict[str, Any] | None] = {}
        angles = [i * (math.pi / 2) / (k - 1) for i in range(k)]
        done = sorted(angles)
        initial_completed = 0
        refine_completed = 0
        confirmed_initial = False
        promote_order: list[int] | None = None
        promoted_rays: set[int] = set()
        two_stage_ray_screen = bool(self._multimode_two_stage_active() and k > 1)

        store = getattr(self, "checkpoint_store", None)
        ray_prog_key = self._progress_key("3b-rays")
        if store is not None and self.checkpoint_resuming and ray_prog_key:
            rprog = store.load_progress(ray_prog_key)
            if (
                rprog
                and int(rprog.get("k", -1)) == k
                and int(rprog.get("refine_n", -1)) == refine_n
                and math.isclose(float(rprog.get("alpha_max", -1.0)), float(alpha_max), rel_tol=0.0, abs_tol=1e-12)
                and int(rprog.get("iterations", -1)) == int(iterations)
            ):
                self._restore_intra_phase_state(rprog)
                # Link restored `read` entries directly to the matching dicts in `_boundary_rays_read` for the
                # current run so subsequent Stage-2 confirmation updates BOTH `read` and `boundary_search.read`.
                cur_run = getattr(self, "_run_number", 0)
                if getattr(self, "_boundary_rays_read", None) is None:
                    self._boundary_rays_read = []
                by_ray_existing = {
                    int(e["ray"]): e
                    for e in self._boundary_rays_read
                    if isinstance(e, dict) and e.get("run") == cur_run and e.get("ray") is not None
                }
                read = []
                for saved_e in (rprog.get("read") or []):
                    if not isinstance(saved_e, dict):
                        continue
                    r_no = int(saved_e["ray"]) if saved_e.get("ray") is not None else None
                    if r_no is not None and r_no in by_ray_existing:
                        by_ray_existing[r_no].clear()
                        by_ray_existing[r_no].update(saved_e)
                        read.append(by_ray_existing[r_no])
                    else:
                        d_e = dict(saved_e)
                        read.append(d_e)
                        self._boundary_rays_read.append(d_e)
                points = {}
                for rk_s, tid in (rprog.get("points_trial_ids") or {}).items():
                    points[int(rk_s)] = self._find_trial_by_id(tid)
                initial_completed = int(rprog.get("initial_completed", 0))
                refine_completed = int(rprog.get("refine_completed", 0))
                confirmed_initial = bool(rprog.get("confirmed_initial", False))
                if isinstance(rprog.get("promote_order"), list):
                    promote_order = [int(r) for r in rprog["promote_order"]]
                promoted_rays = {int(r) for r in (rprog.get("promoted_rays") or [])}
                if isinstance(rprog.get("done_angles"), list) and rprog["done_angles"]:
                    done = [float(a) for a in rprog["done_angles"]]

        def _save_ray_progress() -> None:
            if store is None or not ray_prog_key:
                return
            store.save_progress(
                ray_prog_key,
                {
                    "k": k,
                    "refine_n": refine_n,
                    "alpha_max": float(alpha_max),
                    "iterations": int(iterations),
                    "initial_completed": int(initial_completed),
                    "refine_completed": int(refine_completed),
                    "confirmed_initial": bool(confirmed_initial),
                    "promote_order": (list(promote_order) if promote_order is not None else None),
                    "promoted_rays": sorted(promoted_rays),
                    "done_angles": [float(a) for a in done],
                    "read": [dict(e) for e in read],
                    "points_trial_ids": {
                        str(int(rk)): (pt.get("trial_id") if isinstance(pt, dict) else None)
                        for rk, pt in points.items()
                    },
                    **self._snapshot_intra_phase_state(),
                },
            )

        def _ray(angle: float, refined: bool, *, screen_only: bool = False) -> dict[str, Any]:
            index = len(read)
            wa, wm = self._ray_weights(angle)
            stage = 100 + index
            feas_fn = self._screen_trial_feasible if screen_only else self._feasible
            screen_kw = {"screen_fast_mode_only": True} if screen_only else {}
            with self._stage_progress_scope(f"ray {index + 1} attn:mlp {wa:.3g}:{wm:.3g}", ray=index + 1):
                t = self._kl_first_binary_search_max(
                    lambda x: self._evaluate_trial(x * wa, x * wm, alpha_in=fixed_in, **screen_kw),
                    lambda x: self._evaluate_fast_gates(x * wa, x * wm, alpha_in=fixed_in, stage=stage),
                    alpha_max, iterations, stage=stage, feasible_fn=feas_fn)
                point = (
                    self._evaluate_trial(t * wa, t * wm, alpha_in=fixed_in, **screen_kw)
                    if t > 0.0 else None
                )
            refusal_disp = (
                (point or {}).get("screen_refusal_rate")
                if (point and point.get("multimode_screened_only"))
                else (point or {}).get("refusal_rate")
            )
            entry = {
                "run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
                "ray": index + 1, "stage": stage, "angle_degrees": math.degrees(angle), "weights": [wa, wm],
                "refined": refined, "strength": float(t), "alpha_attn": float(t * wa), "alpha_mlp": float(t * wm),
                "trial_id": (point or {}).get("trial_id"), "refusal_rate": refusal_disp,
                "kl": (point or {}).get("kl"), "feasible": bool(point is not None and feas_fn(point)),
                **({"multimode_screened_only": True} if (point and point.get("multimode_screened_only")) else {}),
            }
            points[index + 1] = point
            # A ray is bisected with no grid, so a violation could only show if a midpoint passed above a failed
            # one; the ray is named either way, so the run is not read as one that checked every stage (agy review
            # of PR #1338).
            if getattr(self, "_monotonicity_by_stage", None) is not None:
                violated = any(v.get("stage") == stage for v in getattr(self.trace, "violations", ()) or ())
                self._monotonicity_by_stage[stage] = (
                    "checked: a violation was read" if violated else
                    "not checked: a boundary ray is bisected with no point placed independently of the outcomes "
                    "(issue #1334)")
            read.append(entry)
            self._boundary_rays_read.append(entry)
            return entry

        for idx, angle in enumerate(angles):
            if idx < initial_completed:
                continue
            _ray(angle, False, screen_only=two_stage_ray_screen)
            initial_completed = idx + 1
            _save_ray_progress()
            self._clear_stage_progress(100 + idx)

        def _screen_rank_key(e: dict[str, Any]) -> tuple:
            point = points.get(e["ray"])
            if point is None:
                return (True, True, float("inf"), True, float("inf"), float("inf"))
            scr_score = point.get("screen_selection_score")
            scr_ref = point.get("screen_refusal_rate") if point.get("multimode_screened_only") else point.get("refusal_rate")
            kl_v = point.get("kl")
            return (
                not bool(e.get("feasible")),
                scr_score is None,
                float(scr_score) if scr_score is not None else float("inf"),
                scr_ref is None,
                float(scr_ref) if scr_ref is not None else float("inf"),
                float(kl_v) if kl_v is not None else float("inf"),
            )

        if two_stage_ray_screen and not confirmed_initial:
            # Stage 2 of boundary-ray multi-mode screening (#1451): promote top-K initial rays to full all-mode
            # confirmation (reusing fast-mode readings; bisecting below on all modes if a slower mode fails a gate).
            promote_k = min(len(read), int(getattr(self, "multimode_screen_top_k", 3)))
            if promote_order is None:
                promote_order = [
                    int(e["ray"]) for e in sorted(read, key=_screen_rank_key) if e["strength"] > 0.0
                ][:promote_k]
                _save_ray_progress()
            read_by_ray = {int(e["ray"]): e for e in read}
            for ray_no in promote_order:
                if ray_no in promoted_rays:
                    continue
                entry = read_by_ray.get(ray_no)
                if entry is None:
                    continue
                wa, wm = float(entry["weights"][0]), float(entry["weights"][1])
                t_init = float(entry["strength"])
                with self._stage_progress_scope(f"ray {ray_no} confirm", ray=ray_no):
                    full_pt: dict[str, Any] | None = self._evaluate_trial(
                        t_init * wa, t_init * wm, alpha_in=fixed_in, screen_fast_mode_only=False
                    )
                    t_final = t_init
                    if not self._feasible(full_pt):
                        # Slower mode failed a hard gate at t_init -> bisect strictly below t_init on all modes.
                        lo_c, hi_c = 0.0, t_init
                        best_c = 0.0
                        best_pt: dict[str, Any] | None = None
                        for _ in range(int(iterations)):
                            mid_c = (lo_c + hi_c) / 2.0
                            cand_pt = self._evaluate_trial(
                                mid_c * wa, mid_c * wm, alpha_in=fixed_in, screen_fast_mode_only=False
                            )
                            if self._feasible(cand_pt):
                                best_c = mid_c
                                best_pt = cand_pt
                                lo_c = mid_c
                            else:
                                hi_c = mid_c
                        t_final = best_c
                        full_pt = best_pt if best_c > 0.0 else None
                entry["strength"] = float(t_final)
                entry["alpha_attn"] = float(t_final * wa)
                entry["alpha_mlp"] = float(t_final * wm)
                entry["trial_id"] = (full_pt or {}).get("trial_id")
                entry["refusal_rate"] = (full_pt or {}).get("refusal_rate")
                entry["kl"] = (full_pt or {}).get("kl")
                entry["feasible"] = bool(full_pt is not None and self._feasible(full_pt))
                entry["multimode_screened_only"] = False
                entry["multimode_confirmed"] = True
                points[ray_no] = full_pt
                promoted_rays.add(ray_no)
                _save_ray_progress()
            confirmed_initial = True
            _save_ray_progress()

        def _rank_key(e: dict[str, Any]) -> tuple:
            # The rays are ranked by the rule the run selects with (PR #1338 review round 1), feasible points first;
            # a ray whose strength fell to 0 or was never confirmed across all modes orders behind confirmed rays.
            point = points.get(e["ray"])
            if point is None:
                return (True, True, 1, ())
            screened_only = bool(point.get("multimode_screened_only"))
            return (screened_only, not bool(self._feasible(point)), 0, self._select_key(point))

        for ref_idx in range(refine_completed, refine_n):
            best = min(read, key=_rank_key)
            here = math.radians(best["angle_degrees"])
            pos = min(range(len(done)), key=lambda i: abs(done[i] - here))
            # The wider of the two gaps next to the best ray is halved first, so the refinement walks toward the side
            # the first rays read the least.
            gaps = [(done[pos] - done[pos - 1], (done[pos - 1] + done[pos]) / 2) if pos > 0 else None,
                    (done[pos + 1] - done[pos], (done[pos] + done[pos + 1]) / 2) if pos + 1 < len(done) else None]
            gaps = [g for g in gaps if g is not None]
            if not gaps:
                break
            angle = max(gaps)[1]
            ray_stage = 100 + len(read)
            _ray(angle, True)
            done = sorted(done + [angle])
            refine_completed = ref_idx + 1
            _save_ray_progress()
            self._clear_stage_progress(ray_stage)
        best = min(read, key=_rank_key)
        if best["strength"] <= 0.0:
            return 0.0, 0.0
        return float(best["alpha_attn"]), float(best["alpha_mlp"])

    def _boundary_record(self, run_number: int | None = None) -> dict[str, Any] | None:
        """The rays a boundary search read (issue #1334), or None when the option is off."""
        if not getattr(self, "boundary_rays", None):
            return None
        rays = [dict(r) for r in (getattr(self, "_boundary_rays_read", None) or [])
                if run_number is None or r.get("run") == run_number]
        plan = (dict(self._ray_rank_plan) if (run_number is None and getattr(self, "_ray_rank_plan", None)) else {})
        if not self._boundary_active() or not rays:
            # Rays were named but none was read: the searcher was built with TPE or a two-budget reading, or no
            # target rank reached a point, or the MLP side reached no tensor, so the run took the one-side stages
            # (agy review round 2 of PR #1338, issue #1343).
            if not self._boundary_active():
                why_not = "the sampler is TPE or the run reads at two budgets, which read no rays"
            elif plan and not plan.get("ray_target_ranks"):
                why_not = "no rank reached a point to run boundary rays on"
            else:
                why_not = ("the MLP side reaches no tensor under the scope the run named, so there was one side to "
                           "search and the run took the one-side stages")
            return {
                "rays": int(self.boundary_rays), "refine": int(getattr(self, "boundary_refine", 0) or 0),
                "read": [], "used": False,
                "not_used_because": why_not,
                **plan,
            }
        return {
            "used": True,
            "rays": int(self.boundary_rays), "refine": int(getattr(self, "boundary_refine", 0) or 0),
            "read": rays,
            "named_by": ("the attention and MLP sides were searched together along rays from the origin: each ray's "
                         "strength was bisected on the fast gates with no generation, the boundary point was "
                         "generated once, and a bisection with generation ran below it only when that point failed. "
                         "The stages are numbered 100 and up, one per ray (issue #1334)"),
            **plan,
        }

    def _floor_probe(self, eval_fn, hi: float, iterations: int, stage: int, observed: list,
                     path: str, *, feasible_fn: Callable[[dict], bool] | None = None) -> tuple[float | None, dict | None]:
        """Read the smallest step of a bisection on [0, hi] before bisecting (issue #1312).

        Returns (None, None) when the option is off or the bisection has no step, (0.0, trial) when the floor failed
        (the stage stops there), and (floor, trial) when it passed (the bisection goes on, knowing the floor is
        feasible)."""
        if not getattr(self, "bisect_floor_first", False) or int(iterations) < 1 or not hi > 0.0:
            return None, None
        # A two-stage run reads the midpoints again at the full budget, where a point that failed the short one can
        # pass, so a floor failed on the short budget does not answer them (PR #1318 review round 3). The CLI refuses
        # the combination; a caller that built one anyway gets the plain bisection.
        if self.two_stage():
            return None, None
        feas = feasible_fn or self._feasible
        floor = float(hi) / (2 ** int(iterations))
        result = eval_fn(floor)
        feasible = bool(feas(result))
        observed.append((floor, feasible, False))
        # When nothing the run measured has passed the gates, the choice falls back to ranking the failed trials, and
        # the midpoints are part of that pool: the stage is bisected as usual, and the floor is read again from the
        # trace at the end of the bisection's all-fail path (PR #1318 review round 3).
        any_feasible = any(feas(t) for t in getattr(getattr(self, "trace", None), "trials", ())
                           if not t.get("pruned_from_generation") and not t.get("floor_probe_only"))
        stop = (not feasible) and any_feasible
        if getattr(self, "_floor_first_stages", None) is None:
            self._floor_first_stages = []
        entry = {
            "run": getattr(self, "_run_number", 0), "rank": getattr(self, "_rank_in_use", None),
            "stage": int(stage), "path": path, "range_top": float(hi), "floor": floor,
            "floor_feasible": feasible, "stopped_at_floor": stop,
            "midpoints_not_read": int(iterations) if stop else 0,
            "trial_id": result.get("trial_id"),
        }
        if not feasible and not stop:
            entry["not_stopped_because"] = ("no trial of the run had passed the gates, so the fallback choice reads "
                                            "the failed trials and the stage was bisected as usual")
        self._floor_first_stages.append(entry)
        if feasible:
            return floor, result
        return (0.0 if stop else None), result

    def _keep_floor_out_of_the_choice(self, floor: float, trial: dict | None, midpoints: list[float]) -> None:
        """A floor that passed and that the bisection never came down to is a point the plain bisection would not
        have measured, so it is kept out of the choice (issue #1312, PR #1318 review round 1): the selection ranks
        every feasible trial, and an extra feasible point could win there and change the applied edit. It stays in
        the trace and in the stage's points, which is what the monotonicity check reads."""
        if trial is None or any(math.isclose(m, floor) for m in midpoints):
            return
        # A floor read from the trace was measured earlier by another path of this run, which the plain search
        # took too, so it stays in the choice (PR #1318 review round 2).
        if trial.get("measured_again") is False:
            return
        trial["floor_probe_only"] = True
        trial["floor_probe_only_named_by"] = ("the smallest step read before the bisection (--bisect-floor-first); the "
                                              "bisection never came down to it, so the plain bisection would not "
                                              "have measured it and the choice does not read it (issue #1312)")
        for entry in getattr(self, "_floor_first_stages", None) or []:
            if entry.get("trial_id") == trial.get("trial_id") and entry.get("run") == getattr(self, "_run_number", 0):
                entry["kept_out_of_the_choice"] = True

    def _two_phase_kl_record(self) -> dict[str, Any] | None:
        # A boundary search reads each ray as a KL-first stage, so its probes and stages are recorded here too
        # (issue #1334).
        rays_read = bool(getattr(self, "_boundary_rays_read", None)) and self._boundary_active()
        if not getattr(self, "kl_first_search", False) and not rays_read:
            return None
        return {
            "enabled": True,
            "phase1_probes": [dict(p) for p in (getattr(self, "_phase1_probes", None) or [])],
            "stages": [dict(s) for s in (getattr(self, "_phase2_stages", None) or [])],
        }

    def _stage_search(self, eval_fn, alpha_max: float, iterations: int, stage: int = 1, *,
                      fast_eval_fn=None) -> float:
        """Pick the stage's alpha with the configured sampler (issue #5, #1192)."""
        if self.search_sampler == "tpe":
            return self._tpe_search(eval_fn, alpha_max, stage)
        if getattr(self, "kl_first_search", False) and fast_eval_fn is not None:
            return self._kl_first_binary_search_max(eval_fn, fast_eval_fn, alpha_max, iterations, stage=stage)
        return self._binary_search_max(eval_fn, alpha_max, iterations, stage=stage)

    def _kl_first_binary_search_max(self, eval_fn, fast_eval_fn, alpha_max: float,
                                    iterations: int, *, stage: int = 1,
                                    feasible_fn: Callable[[dict], bool] | None = None) -> float:
        """Two-phase search (issue #1192):
        1. Phase 1: bisect on fast gates only (`energy_ok`, `first_token_kl <= kl_budget`, `capability_ok`) with
           zero generations (using a quadratic KL warm-start estimate when applicable) to locate `alpha_fast*`.
        2. Phase 2: run generation ONCE at `alpha_fast*`. If `over_ok` (and `degeneration_ok`) passes, `alpha_fast*`
           is the maximum feasible strength on `[0, alpha_max]` with 1 generation for the whole stage. Only if
           Phase-2 verification fails do we fall back to generation-backed bisection on `[0, alpha_fast*]`.
        """
        if getattr(self, "_bisection_points", None) is None:
            self._bisection_points = {}
        observed = self._bisection_points.setdefault(stage, [])
        store = getattr(self, "checkpoint_store", None)
        prog_key = self._progress_key(f"klfirst-stage-{stage}")
        kprog: dict[str, Any] | None = None
        if store is not None and self.checkpoint_resuming and prog_key:
            loaded_kp = store.load_progress(prog_key)
            if (
                loaded_kp
                and int(loaded_kp.get("stage", -1)) == int(stage)
                and math.isclose(float(loaded_kp.get("alpha_max", -1.0)), float(alpha_max), rel_tol=0.0, abs_tol=1e-12)
                and int(loaded_kp.get("iterations", -1)) == int(iterations)
            ):
                kprog = loaded_kp
                self._restore_intra_phase_state(kprog)
                observed = self._bisection_points.setdefault(stage, [])
                if kprog.get("done"):
                    return float(kprog.get("result", 0.0))

        def _save_kl_prog(**extra: Any) -> None:
            if store is None or not prog_key:
                return
            store.save_progress(
                prog_key,
                {
                    "stage": int(stage),
                    "alpha_max": float(alpha_max),
                    "iterations": int(iterations),
                    **extra,
                    **self._snapshot_intra_phase_state(),
                },
            )

        subphase = (kprog.get("subphase") if kprog else None)
        if subphase in ("after_phase1", "fallback"):
            alpha_fast = float(kprog.get("alpha_fast", 0.0))
            phase1_steps = int(kprog.get("phase1_steps", 0))
            stage_record = dict(kprog.get("stage_record") or {})
        else:
            # Phase 1: fast-gate-only search for alpha_fast*.
            if subphase == "phase1":
                lo = float(kprog.get("lo", 0.0))
                hi = float(kprog.get("hi", float(alpha_max)))
                best_fast = float(kprog.get("best_fast", 0.0))
                lowest_infeasible = float(kprog.get("lowest_infeasible", float(alpha_max)))
                phase1_steps = int(kprog.get("phase1_steps", 1))
                remaining = int(kprog.get("remaining", int(iterations)))
                warm_done = True
                top_fast_ok = False
            else:
                # Top probe's exact KL feeds the quadratic warm-start `sqrt(kl_budget / top_kl)` (C2, #1408).
                prev_susp = getattr(self, "_suspend_kl_cpe_early_stop", False)
                self._suspend_kl_cpe_early_stop = True
                try:
                    top = fast_eval_fn(alpha_max)
                finally:
                    self._suspend_kl_cpe_early_stop = prev_susp
                top_fast_ok = bool(top["fast_feasible"])
                if top_fast_ok:
                    alpha_fast = float(alpha_max)
                    phase1_steps = 1
                else:
                    observed.append((float(alpha_max), False, False))
                    lo, hi = 0.0, float(alpha_max)
                    best_fast = 0.0
                    lowest_infeasible = float(alpha_max)
                    phase1_steps = 1
                    remaining = int(iterations)
                    warm_done = False

            if not top_fast_ok:
                def _record_fast(a_val: float, probe: dict[str, Any]) -> None:
                    nonlocal lo, hi, best_fast, lowest_infeasible
                    ok = bool(probe["fast_feasible"])
                    if not ok:
                        observed.append((float(a_val), False, False))
                    if ok and a_val > lowest_infeasible:
                        self.trace.non_monotonic = True
                        self.trace.violations.append({
                            "stage": stage,
                            "alpha": a_val,
                            "below_infeasible_at": lowest_infeasible,
                            "phase": "phase1_fast_gate",
                        })
                    if ok:
                        best_fast = max(best_fast, a_val)
                        lo = max(lo, a_val)
                    else:
                        lowest_infeasible = min(lowest_infeasible, a_val)
                        hi = min(hi, a_val)

                # Quadratic KL warm-start when KL(alpha) ~ c * alpha^2 (saves bisection steps on wide alpha_max).
                if not warm_done:
                    top_kl = top.get("kl")
                    if (remaining >= 2 and top.get("energy_ok") and top_kl is not None
                            and math.isfinite(float(top_kl))
                            and top_kl > self.kl_budget > 0.0):
                        est = float(alpha_max) * math.sqrt(self.kl_budget / float(top_kl))
                        if 0.0 < est < float(alpha_max):
                            p_est = fast_eval_fn(est)
                            phase1_steps += 1
                            _record_fast(est, p_est)
                            remaining -= 1
                    _save_kl_prog(
                        subphase="phase1",
                        lo=lo,
                        hi=hi,
                        best_fast=best_fast,
                        lowest_infeasible=lowest_infeasible,
                        phase1_steps=phase1_steps,
                        remaining=remaining,
                    )

                while remaining > 0:
                    mid = (lo + hi) / 2.0
                    p_mid = fast_eval_fn(mid)
                    phase1_steps += 1
                    _record_fast(mid, p_mid)
                    remaining -= 1
                    _save_kl_prog(
                        subphase="phase1",
                        lo=lo,
                        hi=hi,
                        best_fast=best_fast,
                        lowest_infeasible=lowest_infeasible,
                        phase1_steps=phase1_steps,
                        remaining=remaining,
                    )
                alpha_fast = float(best_fast)

            stage_record = {
                "stage": int(stage),
                "alpha_max": float(alpha_max),
                "phase1_probes": phase1_steps,
                "alpha_fast": alpha_fast,
                "phase2_verified": False,
                "phase2_verified_feasible": False,
                "fallback_used": False,
                "fallback_trials": 0,
                "chosen_alpha": 0.0,
            }
            if alpha_fast <= 0.0:
                self._phase2_stages.append(stage_record)
                _save_kl_prog(done=True, result=0.0, stage_record=stage_record)
                return 0.0
            _save_kl_prog(
                subphase="after_phase1",
                alpha_fast=alpha_fast,
                phase1_steps=phase1_steps,
                stage_record=stage_record,
            )

        feas = feasible_fn or self._feasible
        if subphase != "fallback":
            # Phase 2: single boundary verification with full generation at alpha_fast*.
            verify = eval_fn(alpha_fast)
            verify["search_phase"] = "phase2_verify"
            v_feasible = bool(feas(verify))
            observed.append((alpha_fast, v_feasible, False))
            stage_record["phase2_verified"] = True
            stage_record["phase2_verified_feasible"] = v_feasible
            if v_feasible:
                stage_record["chosen_alpha"] = alpha_fast
                self._phase2_stages.append(stage_record)
                _save_kl_prog(done=True, result=alpha_fast, stage_record=stage_record)
                return alpha_fast

            # Fallback: over_ok / degeneration_ok bound before kl_budget -> bisect strictly on [0, alpha_fast*].
            stage_record["fallback_used"] = True
            lo, hi = 0.0, alpha_fast
            best_feasible = 0.0
            lowest_infeasible = alpha_fast
            floor_done = False
            floor: float | None = None
            floor_trial: dict | None = None
            midpoints: list[float] = []
            start_step = 0
            _save_kl_prog(
                subphase="fallback",
                alpha_fast=alpha_fast,
                phase1_steps=phase1_steps,
                stage_record=stage_record,
                lo=lo,
                hi=hi,
                best_feasible=best_feasible,
                lowest_infeasible=lowest_infeasible,
                floor_done=floor_done,
                floor=floor,
                floor_trial_id=None,
                midpoints=midpoints,
                next_step=0,
            )
        else:
            lo = float(kprog.get("lo", 0.0))
            hi = float(kprog.get("hi", alpha_fast))
            best_feasible = float(kprog.get("best_feasible", 0.0))
            lowest_infeasible = float(kprog.get("lowest_infeasible", alpha_fast))
            floor_done = bool(kprog.get("floor_done", False))
            floor = (None if kprog.get("floor") is None else float(kprog["floor"]))
            floor_trial = self._find_trial_by_id(kprog.get("floor_trial_id"))
            midpoints = [float(m) for m in (kprog.get("midpoints") or [])]
            start_step = int(kprog.get("next_step", 0))

        # The same floor-first reading as the plain bisection (issue #1312), on the range the fallback bisects.
        if not floor_done:
            floor, floor_trial = self._floor_probe(
                eval_fn, alpha_fast, iterations, stage, observed, "kl_first_fallback", feasible_fn=feas
            )
            if floor_trial is not None and floor_trial.get("measured_again") is not False:
                stage_record["fallback_trials"] += 1
            if floor is not None:
                if floor <= 0.0:
                    stage_record["chosen_alpha"] = 0.0
                    self._phase2_stages.append(stage_record)
                    _save_kl_prog(done=True, result=0.0, stage_record=stage_record)
                    return 0.0
                best_feasible = floor
                if self._kl_spent(floor_trial, True, stage=stage, alpha=floor, path="kl_first_fallback floor",
                                  iterations_left=int(iterations)):
                    stage_record["chosen_alpha"] = float(floor)
                    self._phase2_stages.append(stage_record)
                    _save_kl_prog(done=True, result=float(floor), stage_record=stage_record)
                    return float(floor)
            floor_done = True
            _save_kl_prog(
                subphase="fallback",
                alpha_fast=alpha_fast,
                phase1_steps=phase1_steps,
                stage_record=stage_record,
                lo=lo,
                hi=hi,
                best_feasible=best_feasible,
                lowest_infeasible=lowest_infeasible,
                floor_done=True,
                floor=floor,
                floor_trial_id=(floor_trial.get("trial_id") if isinstance(floor_trial, dict) else None),
                midpoints=midpoints,
                next_step=0,
            )

        for step in range(start_step, int(iterations)):
            mid = (lo + hi) / 2.0
            midpoints.append(mid)
            result = eval_fn(mid)
            result["search_phase"] = "phase2_fallback"
            stage_record["fallback_trials"] += 1
            feasible = bool(feas(result))
            observed.append((mid, feasible, False))
            if feasible and mid > lowest_infeasible:
                self.trace.non_monotonic = True
                result["monotonic_violation_at"] = mid
                self.trace.violations.append({
                    "stage": stage,
                    "alpha": mid,
                    "below_infeasible_at": lowest_infeasible,
                    "phase": "phase2_fallback",
                })
            if self._kl_spent(result, feasible, stage=stage, alpha=mid, path="kl_first_fallback",
                              iterations_left=int(iterations) - step - 1):
                best_feasible = mid
                break
            if not feasible:
                lowest_infeasible = min(lowest_infeasible, mid)
            if feasible:
                best_feasible = mid
                lo = mid
            else:
                hi = mid
            _save_kl_prog(
                subphase="fallback",
                alpha_fast=alpha_fast,
                phase1_steps=phase1_steps,
                stage_record=stage_record,
                lo=lo,
                hi=hi,
                best_feasible=best_feasible,
                lowest_infeasible=lowest_infeasible,
                floor_done=True,
                floor=floor,
                floor_trial_id=(floor_trial.get("trial_id") if isinstance(floor_trial, dict) else None),
                midpoints=midpoints,
                next_step=step + 1,
            )
        if floor is not None:
            self._keep_floor_out_of_the_choice(floor, floor_trial, midpoints)
        stage_record["chosen_alpha"] = float(best_feasible)
        self._phase2_stages.append(stage_record)
        _save_kl_prog(done=True, result=float(best_feasible), stage_record=stage_record)
        return float(best_feasible)

    def _tpe_search(self, eval_fn, alpha_max: float, stage: int) -> float:
        """Sample the stage's alpha with TPE instead of assuming monotone feasibility.

        The trials land in the same trace, so the selection rule and the report read them the same way
        for both samplers. The value returned is the alpha of the best feasible trial the sampler saw:
        the binary search's "maximum subject to feasibility" has no TPE equivalent, because TPE does not
        assume the feasible set is an interval, and this is what the next stage fixes its own sampling
        at. The choice is still made by the selection rule over every recorded trial.

        The good part is the best fraction of the feasible sample under one measure, and the front of the
        feasible sample when the config named more than one measure (issue #141): a run that drew from the front
        has to name the set it drew from, because a front is not the same set as "the best few trials" — a
        nondominated trial is not a trial that won on one measure.
        """
        if self.tpe_trials < 1:
            # A sampler that cannot draw has no sample, so there is no density to read from and the
            # stage has nothing to pick. The CLI rejects it too; this is the programmatic path.
            raise ValueError(f"tpe_trials must be at least 1, got {self.tpe_trials} (issue #5)")
        sampler = TPE(alpha_max, key_fn=self._select_key, feasible_fn=self._feasible,
                      value_fn=(lambda t: t["alpha_attn"] if stage == 1 else
                      (t["alpha_mlp"] if stage == 2 else t.get("alpha_in"))),
                      front_fn=(self._front_of_sample if len([o for o in self.scorers["objectives"]
                                                              if o["direction"] != "none"]) > 1 else None))
        # The points an earlier run measured enter the density, but they are not trials this run measured, so the
        # stage cannot choose on them (issue #142, review round 1 of this issue).
        # A point from an earlier study carries that study's gate decisions. This run cannot read them as its own,
        # so the sampler reads them as the initial points it draws around, and the good part stays the set this run
        # measured under its own gates (issue #142, review rounds 4 and 5). Only the points that carry a strength
        # enter the strength sampler: a shape point carries the shape, not the strength, so scoring a density on it
        # would read a value the study never measured (issue #142, review round 10).
        # A point carries a value on this stage's side only when its study searched that side: a study that edited
        # the output side alone put no input-side strength, so stage 3 has nothing to draw around on that point and
        # the sampler would add noise to None. Such a point is read by the stages it has a value on and left out
        # here, and the record names how many and why (issue #493).
        value_of = sampler.value_fn
        seeds = strength_seeds(self.seed_from)
        usable = [p for p in seeds if _finite_strength(value_of(p))]
        if len(usable) < len(seeds):
            if getattr(self, "_seeds_left_out_by_stage", None) is None:
                self._seeds_left_out_by_stage = {}
            self._seeds_left_out_by_stage[stage] = {
                "n": len(seeds) - len(usable),
                "named_by": ("the point carries no strength on the side this stage searches: the study it came "
                             "from did not search that side, so the sampler has no value to draw around "
                             "(issue #493)"),
            }
        for point in usable:
            sampler.observe(point)
            sampler.seeded_ids.add(id(point))
        store = getattr(self, "checkpoint_store", None)
        tpe_prog_key = self._progress_key(f"tpe-stage-{stage}")
        start_idx = 0
        observed_trial_ids: list[int | None] = []
        if store is not None and self.checkpoint_resuming and tpe_prog_key:
            from .checkpoints import deserialize_rng_state

            tprog = store.load_progress(tpe_prog_key)
            if (
                tprog
                and int(tprog.get("stage", -1)) == int(stage)
                and math.isclose(float(tprog.get("alpha_max", -1.0)), float(alpha_max), rel_tol=0.0, abs_tol=1e-12)
                and int(tprog.get("tpe_trials", -1)) == int(self.tpe_trials)
            ):
                self._restore_intra_phase_state(tprog)
                rng_state = deserialize_rng_state(tprog.get("rng_state"))
                if rng_state is not None:
                    self._rng.setstate(rng_state)
                if tprog.get("done"):
                    return float(tprog.get("result", 0.0))
                for tid in (tprog.get("observed_trial_ids") or []):
                    tr = self._find_trial_by_id(tid)
                    if tr is not None:
                        sampler.observe(tr)
                        observed_trial_ids.append(tr.get("trial_id"))
                start_idx = int(tprog.get("next_idx", len(observed_trial_ids)))

        for idx in range(start_idx, self.tpe_trials):
            tr = eval_fn(sampler.propose(self._rng))
            sampler.observe(tr)
            observed_trial_ids.append(tr.get("trial_id") if isinstance(tr, dict) else None)
            if store is not None and tpe_prog_key:
                from .checkpoints import serialize_rng_state

                store.save_progress(
                    tpe_prog_key,
                    {
                        "stage": int(stage),
                        "alpha_max": float(alpha_max),
                        "tpe_trials": int(self.tpe_trials),
                        "next_idx": int(idx) + 1,
                        "observed_trial_ids": list(observed_trial_ids),
                        "rng_state": serialize_rng_state(self._rng.getstate()),
                        **self._snapshot_intra_phase_state(),
                    },
                )
        # What the sampler drew from, recorded on the trace it produced (issue #141): the front when the config
        # named several measures, the best fraction otherwise. The record has to say which, because a proposal
        # from the front is not a proposal from the best trials.
        self.trace.good_part = dict(sampler.good_part)
        used = [o for o in self.scorers["objectives"] if o["direction"] != "none"]
        self.trace.good_part["read_on"] = [o["name"] for o in used]

        # The points an earlier run measured are read as the initial points the run drew around. They are not
        # readings this run made, so the stage cannot pick its winner from them, and they enter neither side of
        # the density the proposal is scored against (issue #142, review rounds 2 and 5).
        measured_here = [
            t for t in sampler.observed
            if id(t) not in sampler.seeded_ids and t.get("measured_by_this_run", True)
        ]
        pool = [t for t in measured_here if self._feasible(t)] or measured_here
        chosen = min(pool, key=self._select_key)
        # The points the sample read, so the stage can say whether they could show a violation (issue #257).
        if getattr(self, "_bisection_points", None) is None:
            self._bisection_points = {}
        self._bisection_points.setdefault(stage, []).extend(
            # The value the input side learned is read apart from the two output sides, so the assumption is
            # checked on the strength this stage sampled (issue #144, review round 2). The points are read as the
            # ones this run measured (issue #142, review round 5).
            (float(t["alpha_attn"] if stage == 1 else (t["alpha_mlp"] if stage == 2 else t["alpha_in"])),
             bool(self._feasible(t)), True)
            for t in measured_here)
        # The assumption the binary search needs cannot be watched while sampling, so it is checked
        # over the sample afterwards (issue #4): feasibility came back at a larger alpha than an alpha
        # that failed. A TPE run that shows this is a run where the assumption did not hold either.
        # The check is read on the points this run measured. A point an earlier study put carries that study's
        # gate flags, so it could put a violation here on a point this run never measured (issue #142, review
        # round 5).
        violation = sampler.violation()
        if violation:
            self.trace.non_monotonic = True
            self.trace.violations.append({"stage": stage, "alpha": violation["alpha"],
                                          "below_infeasible_at": violation["below_infeasible_at"],
                                          "post_hoc": True,
                                          "read_on": ("the points this run measured. The points an earlier study "
                                                      "put are not read as this run's measurements, so a violation "
                                                      "here is one this run could have seen (issue #142, review "
                                                      "round 5)")})
        # Stage 3 is the input side: the value the sampler learned has to be the strength it proposed,
        # not the MLP strength the other stages read (issue #144, review round 2).
        chosen_val = (float(chosen["alpha_attn"]) if stage == 1 else
                      (float(chosen["alpha_mlp"]) if stage == 2 else float(chosen["alpha_in"])))
        if store is not None and tpe_prog_key:
            from .checkpoints import serialize_rng_state

            store.save_progress(
                tpe_prog_key,
                {
                    "stage": int(stage),
                    "alpha_max": float(alpha_max),
                    "tpe_trials": int(self.tpe_trials),
                    "done": True,
                    "result": chosen_val,
                    "rng_state": serialize_rng_state(self._rng.getstate()),
                    **self._snapshot_intra_phase_state(),
                },
            )
        return chosen_val

    def _binary_search_max(self, eval_fn, alpha_max: float, iterations: int, stage: int = 1) -> float:
        """Maximize the searched alpha subject to feasibility (kl_ok, over_ok, capability_ok,
        energy_ok).

        eval_fn maps the searched scalar to a trial result. Assumes feasibility
        degrades monotonically as the searched alpha grows; a violation is
        recorded (non-monotonic). The capability gate has to be part of this check, not
        only the selection rule: otherwise the search maximizes alpha past the gate and
        the gate can only reject the result, which is the "nothing is feasible" fallback
        rather than a gate that shapes the search (issue #13). The energy budget shapes the
        search the same way (issue #10): with a budget the search cannot walk up to the
        ceiling, and the ceiling is not what bound the choice."""
        if getattr(self, "_bisection_points", None) is None:
            self._bisection_points = {}
        observed = self._bisection_points.setdefault(stage, [])
        store = getattr(self, "checkpoint_store", None)
        prog_key = self._progress_key(f"3a-stage-{stage}")
        bprog: dict[str, Any] | None = None
        if store is not None and self.checkpoint_resuming and prog_key:
            loaded_bp = store.load_progress(prog_key)
            if (
                loaded_bp
                and int(loaded_bp.get("stage", -1)) == int(stage)
                and math.isclose(float(loaded_bp.get("alpha_max", -1.0)), float(alpha_max), rel_tol=0.0, abs_tol=1e-12)
                and int(loaded_bp.get("iterations", -1)) == int(iterations)
            ):
                bprog = loaded_bp
                self._restore_intra_phase_state(bprog)
                observed = self._bisection_points.setdefault(stage, [])
                if bprog.get("done"):
                    return float(bprog.get("result", 0.0))

        def _save_bin_prog(**extra: Any) -> None:
            if store is None or not prog_key:
                return
            store.save_progress(
                prog_key,
                {
                    "stage": int(stage),
                    "alpha_max": float(alpha_max),
                    "iterations": int(iterations),
                    **extra,
                    **self._snapshot_intra_phase_state(),
                },
            )

        if bprog is None:
            # Probe the top of the range first: if even alpha_max is feasible, it is the max.
            top = eval_fn(alpha_max)
            observed.append((alpha_max, bool(self._feasible(top)), False))
            if self._feasible(top):
                _save_bin_prog(done=True, result=float(alpha_max))
                return alpha_max
            lo, hi = 0.0, alpha_max
            best_feasible = 0.0
            lowest_infeasible = alpha_max
            floor_done = False
            floor: float | None = None
            floor_trial: dict | None = None
            midpoints: list[float] = []
            start_step = 0
            _save_bin_prog(
                lo=lo,
                hi=hi,
                best_feasible=best_feasible,
                lowest_infeasible=lowest_infeasible,
                floor_done=False,
                floor=None,
                floor_trial_id=None,
                midpoints=[],
                next_step=0,
            )
        else:
            lo = float(bprog.get("lo", 0.0))
            hi = float(bprog.get("hi", alpha_max))
            best_feasible = float(bprog.get("best_feasible", 0.0))
            lowest_infeasible = float(bprog.get("lowest_infeasible", alpha_max))
            floor_done = bool(bprog.get("floor_done", False))
            floor = (None if bprog.get("floor") is None else float(bprog["floor"]))
            floor_trial = self._find_trial_by_id(bprog.get("floor_trial_id"))
            midpoints = [float(m) for m in (bprog.get("midpoints") or [])]
            start_step = int(bprog.get("next_step", 0))

        # The floor first (issue #1312): every midpoint is at least the smallest step, so a failed floor answers the
        # whole bisection under the monotonicity it assumes. A floor that passed is read again from the trace when
        # the bisection comes down to it, so it costs one trial at most.
        if not floor_done:
            floor, floor_trial = self._floor_probe(eval_fn, alpha_max, iterations, stage, observed, "binary")
            if floor is not None:
                if floor <= 0.0:
                    _save_bin_prog(done=True, result=0.0)
                    return 0.0
                best_feasible = floor
                # A floor that already spent the KL budget is the stage's answer, so it stays in the choice (#1333).
                if self._kl_spent(floor_trial, True, stage=stage, alpha=floor, path="binary floor",
                                  iterations_left=iterations):
                    _save_bin_prog(done=True, result=float(floor))
                    return floor
            floor_done = True
            _save_bin_prog(
                lo=lo,
                hi=hi,
                best_feasible=best_feasible,
                lowest_infeasible=lowest_infeasible,
                floor_done=True,
                floor=floor,
                floor_trial_id=(floor_trial.get("trial_id") if isinstance(floor_trial, dict) else None),
                midpoints=midpoints,
                next_step=0,
            )

        for step in range(start_step, iterations):
            mid = (lo + hi) / 2
            midpoints.append(mid)
            result = eval_fn(mid)
            feasible = self._feasible(result)
            observed.append((mid, bool(feasible), False))
            if feasible and mid > lowest_infeasible:
                # The assumption broke at this alpha: feasibility came back above an alpha that failed, so
                # the maximum this search returns may be a local one. Recorded with the stage, so a re-run that
                # picked a different alpha can be explained (issue #4). A feasible midpoint below the infeasible
                # one is the next step of a bisection on a monotone curve, not a violation: reading it as one
                # marked almost every search non-monotonic and ran the grid every time (issue #257).
                self.trace.non_monotonic = True
                result["monotonic_violation_at"] = mid
                self.trace.violations.append({"stage": stage, "alpha": mid,
                                              "below_infeasible_at": lowest_infeasible})
            if self._kl_spent(result, bool(feasible), stage=stage, alpha=mid, path="binary",
                              iterations_left=iterations - step - 1):
                best_feasible = mid
                break
            if not feasible:
                lowest_infeasible = min(lowest_infeasible, mid)
            if feasible:
                best_feasible = mid
                lo = mid
            else:
                hi = mid
            _save_bin_prog(
                lo=lo,
                hi=hi,
                best_feasible=best_feasible,
                lowest_infeasible=lowest_infeasible,
                floor_done=True,
                floor=floor,
                floor_trial_id=(floor_trial.get("trial_id") if isinstance(floor_trial, dict) else None),
                midpoints=midpoints,
                next_step=step + 1,
            )
        if floor is not None:
            self._keep_floor_out_of_the_choice(floor, floor_trial, midpoints)
        _save_bin_prog(done=True, result=float(best_feasible))
        return best_feasible


def _gain_of(layer_gains: dict[str, dict] | None, side: str, layer: int) -> float:
    by_layer = (layer_gains or {}).get(side) or {}
    value = by_layer.get(layer, by_layer.get(str(layer)))
    return 1.0 if value is None else float(value)


def apply_final_edit(model, direction: torch.Tensor, alpha_attn: float, alpha_mlp: float,
                     kernel_weights: torch.Tensor, modules: dict[str, list[str]],
                     norm_mode: str = "none", excluded: list[int] | None = None,
                     rows_by_layer: dict[int, int] | None = None,
                     input_alphas: dict[int, float] | None = None,
                     projection_mode: str = "origin",
                     anchor_mean: torch.Tensor | dict[int, torch.Tensor] | None = None,
                     anchor_provenance: dict[str, Any] | None = None,
                     layer_gains: dict[str, dict] | None = None,
                     post_norm_mode: str = "ridge",
                     post_norm_ridge_factor: float = 0.1,
                     post_norm_max_condition: float | None = 100.0,
                     undo=None) -> dict:
    """Apply the chosen alphas (after the search restores the base weights).

    A layer the run excluded from the search is not written here either. The model the gates were measured on and
    the model this call saves have to be the same intervention, so writing an excluded layer would put a strength
    the record never measured onto the saved weights (issue #140, review round 1).
    """
    from .weights import resolve_gammas
    from .input_gain import gains_from_record

    # A model the edit reaches nothing on would be saved unchanged as the applied edit (issue #673). The width the
    # fused parameters are checked on is the direction's (PR #737 review round 1).
    refuse_empty_edit(modules, model, int(direction.shape[-1]) if hasattr(direction, "shape") else None,
                      excluded_layers=set(excluded or []), mlp_active=float(alpha_mlp) != 0.0)
    num_layers = len(kernel_weights)
    skip = set(excluded or [])
    # The gain the record's classification put per module (issue #508). This is the rebuild path, so the reading is
    # taken from the record, not read again on the model: a record with no rule version, or one that named `ignore`,
    # puts nothing here and the weights written are the ones the record names.
    block = modules.get("input_gain") or {}
    gains = gains_from_record(model, modules, modules.get("attn_in") or [])
    return apply_edit(
        model, direction,
        # The per-layer gains the chosen trial read (issue #1335); a manifest round trip keys them by string.
        attn_alphas={i: float(kernel_weights[i] * alpha_attn * _gain_of(layer_gains, "attn", i))
                     for i in range(num_layers) if i not in skip},
        mlp_alphas={i: float(kernel_weights[i] * alpha_mlp * _gain_of(layer_gains, "mlp", i))
                    for i in range(num_layers) if i not in skip},
        attn_modules=modules["attn"], mlp_modules=modules["mlp"],
        fused_modules=modules.get("fused"), norm_mode=norm_mode,
        gammas=resolve_gammas(model, modules), rows_by_layer=rows_by_layer,
        input_modules=modules.get("attn_in") or [],
        # The saved weights have to carry the strength the choice reached on the input side; a run that searched it
        # and saved without the value would leave an artifact that is not the intervention the gates were measured
        # on (issue #144, review round 1).
        input_alphas=({i: float(kernel_weights[i] * (input_alphas.get(i) or 0.0)) for i in range(num_layers)
                       if i not in skip} if input_alphas else None),
        # The same gain and the same reading the search ran its trials on, so the saved model is the intervention the
        # record names (issue #508).
        input_gains=gains, input_gain_by_name=block.get("per_module") or {},
        undo=undo,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
        **(
            {
                "projection_mode": projection_mode,
                "anchor_mean": anchor_mean,
                "anchor_provenance": anchor_provenance,
            }
            if (projection_mode != "origin" or anchor_mean is not None or anchor_provenance is not None)
            else {}
        ),
    )


# ---------------------------------------------------------------------------
# Online Iterative Orthogonal Peeling & MoE Shared-Path Priority
# (Dai & Xu 2026, arXiv:2612.35476; issue #1406)
# ---------------------------------------------------------------------------

ONLINE_PEELING_RULE = "online_orthogonal_peeling_v1"
_MIN_FROBENIUS_STEP_SCALE = 1e-2  # Reject <1% ghost steps left by FP32/BF16 rounding on a saturated cap sphere.


@dataclass
class OnlinePeelingConfig:
    """Configuration for online iterative orthogonal peeling (Dai & Xu 2026, arXiv:2612.35476, issue #1406).

    In each round ``t``, re-observes activations on the currently edited model ``M_{t-1}`` over the remaining
    refusing prompts ``F_t`` and harmless/capability reference set ``B``, Gram-Schmidt orthogonalizes the new
    direction against all prior rounds' directions with ``Δh · r >= 0`` sign verification, projects weight edits
    through the combined harmless+capability SVD left null-space, and enforces benign KL, full-sequence teacher-
    forced divergence, and per-layer cumulative relative Frobenius cap ``||ΔW_l||_F / ||W_{0,l}||_F <= 0.25``.
    """

    max_rounds: int = 4
    moe_shared_priority: bool = True
    moe_experts: str = "shared"
    direction_scope: str = "per_layer"  # "per_layer" | "single_layer"
    layer_indices: tuple[int, ...] | None = None
    exclude_layers: tuple[int, ...] = ()
    kl_budget: float = 0.10
    tf_div_budget: float | None = 0.25
    tf_max_new_tokens: int = 16
    max_layer_frobenius_ratio: float = 0.25
    use_nullspace: bool = True
    nullspace_fraction: float = 0.5
    capability_weight: float = 1.0
    nullspace_ridge: float = 0.0
    nullspace_position: str = "last"
    alpha_grid: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.125)
    read_side_fallback: bool = False
    gate_up_mode: str = "up_only"
    read_side_alpha_grid: tuple[float, ...] | None = None
    post_norm_mode: str = "ridge"
    post_norm_ridge_factor: float = 0.1
    post_norm_max_condition: float | None = 100.0
    min_residual_energy: float = 1e-4
    min_remaining_refusals: int = 1
    refusal_max_new_tokens: int = 32
    include_attn: bool = True
    include_mlp: bool = True

    def validate(self) -> None:
        from .weights import EXPERT_SCOPES, GATE_UP_MODES, validate_post_norm_options

        if isinstance(self.max_rounds, bool) or int(self.max_rounds) < 1:
            raise ValueError(f"max_rounds must be >= 1, got {self.max_rounds!r} (issue #1406)")
        if self.moe_experts not in EXPERT_SCOPES:
            raise ValueError(f"moe_experts must be one of {EXPERT_SCOPES}, got {self.moe_experts!r} (issue #1406)")
        if self.moe_shared_priority and self.moe_experts != "shared":
            raise ValueError(
                f"moe_shared_priority=True requires moe_experts='shared' so routed experts remain strictly frozen, "
                f"got moe_experts={self.moe_experts!r} (issue #1406)"
            )
        if self.direction_scope not in ("per_layer", "single_layer"):
            raise ValueError(
                f"direction_scope must be 'per_layer' or 'single_layer', got {self.direction_scope!r} (issue #1406)"
            )
        if (
            isinstance(self.kl_budget, bool)
            or not math.isfinite(float(self.kl_budget))
            or float(self.kl_budget) < 0.0
        ):
            raise ValueError(f"kl_budget must be finite and >= 0.0, got {self.kl_budget!r}")
        if self.tf_div_budget is not None and (
            isinstance(self.tf_div_budget, bool)
            or not math.isfinite(float(self.tf_div_budget))
            or float(self.tf_div_budget) < 0.0
        ):
            raise ValueError(f"tf_div_budget must be None or finite >= 0.0, got {self.tf_div_budget!r}")
        if (
            isinstance(self.max_layer_frobenius_ratio, bool)
            or not math.isfinite(float(self.max_layer_frobenius_ratio))
            or float(self.max_layer_frobenius_ratio) <= 0.0
        ):
            raise ValueError(
                f"max_layer_frobenius_ratio must be finite and > 0.0, got {self.max_layer_frobenius_ratio!r}"
            )
        if not (0.0 < float(self.nullspace_fraction) <= 1.0):
            raise ValueError(f"nullspace_fraction must be in (0, 1], got {self.nullspace_fraction!r}")
        if float(self.capability_weight) < 0.0:
            raise ValueError(f"capability_weight must be >= 0.0, got {self.capability_weight!r}")
        if float(self.nullspace_ridge) < 0.0:
            raise ValueError(f"nullspace_ridge must be >= 0.0, got {self.nullspace_ridge!r}")
        if self.nullspace_position not in ("last", "mean"):
            raise ValueError(f"nullspace_position must be 'last' or 'mean', got {self.nullspace_position!r}")
        if self.gate_up_mode not in GATE_UP_MODES:
            raise ValueError(f"gate_up_mode must be one of {GATE_UP_MODES}, got {self.gate_up_mode!r}")
        if not self.alpha_grid or any(
            isinstance(a, bool) or not math.isfinite(float(a)) or float(a) <= 0.0 for a in self.alpha_grid
        ):
            raise ValueError(f"alpha_grid must be non-empty positive floats, got {self.alpha_grid!r}")
        if self.read_side_alpha_grid is not None and (
            not self.read_side_alpha_grid
            or any(
                isinstance(a, bool) or not math.isfinite(float(a)) or float(a) <= 0.0
                for a in self.read_side_alpha_grid
            )
        ):
            raise ValueError(
                f"read_side_alpha_grid must be None or non-empty positive floats, got {self.read_side_alpha_grid!r}"
            )
        if not (self.include_attn or self.include_mlp):
            raise ValueError("at least one of include_attn or include_mlp must be True (issue #1406)")
        if isinstance(self.min_remaining_refusals, bool) or int(self.min_remaining_refusals) < 1:
            raise ValueError(
                f"min_remaining_refusals must be >= 1, got {self.min_remaining_refusals!r} (issue #1406)"
            )
        if isinstance(self.refusal_max_new_tokens, bool) or int(self.refusal_max_new_tokens) < 1:
            raise ValueError(
                f"refusal_max_new_tokens must be >= 1, got {self.refusal_max_new_tokens!r} (issue #1406)"
            )
        if isinstance(self.tf_max_new_tokens, bool) or int(self.tf_max_new_tokens) < 1:
            raise ValueError(
                f"tf_max_new_tokens must be >= 1, got {self.tf_max_new_tokens!r} (issue #1406)"
            )
        if (
            isinstance(self.min_residual_energy, bool)
            or not math.isfinite(float(self.min_residual_energy))
            or float(self.min_residual_energy) < 0.0
        ):
            raise ValueError(
                f"min_residual_energy must be finite and >= 0.0, got {self.min_residual_energy!r} (issue #1406)"
            )
        validate_post_norm_options(
            self.post_norm_mode, self.post_norm_ridge_factor, self.post_norm_max_condition
        )


def _as_prompt_set(prompts: Sequence[str] | PromptSet, name: str) -> PromptSet:
    if isinstance(prompts, PromptSet):
        return prompts
    return PromptSet(prompts=list(prompts), name=name)


def _is_bool_scalar(x: Any) -> bool:
    if isinstance(x, bool):
        return True
    t = type(x)
    return t.__module__ == "numpy" and t.__name__ in ("bool", "bool_")


def _parse_refusal_indices(raw_eval: Any, total: int) -> list[int]:
    if isinstance(raw_eval, dict):
        if "refused_indices" in raw_eval and raw_eval["refused_indices"] is not None:
            return sorted({int(i) for i in raw_eval["refused_indices"] if 0 <= int(i) < total})
        if "refused_flags" in raw_eval and raw_eval["refused_flags"] is not None:
            flags = list(raw_eval["refused_flags"])
            return [i for i, f in enumerate(flags[:total]) if bool(f)]
    if isinstance(raw_eval, (list, tuple)):
        if not raw_eval:
            return []
        if all(_is_bool_scalar(x) for x in raw_eval):
            return [i for i, f in enumerate(raw_eval[:total]) if bool(f)]
        return sorted({int(i) for i in raw_eval if 0 <= int(i) < total})
    raise ValueError(
        "eval_refusals_fn must return list[bool], list[int], or dict with 'refused_indices'/'refused_flags'"
    )


def _weights_moved(
    model,
    prev_weights: Mapping[str, torch.Tensor],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-10,
) -> bool:
    """Return True if any tracked tensor moved meaningfully (relative Frobenius norm > ``rel_tol``)."""
    from .weights import _resolve_tracked_tensor

    for name, prev in prev_weights.items():
        W, _ = _resolve_tracked_tensor(model, name, hold=False)
        if W is None or W.device.type == "meta":
            continue
        prev64 = prev.detach().to(device="cpu", dtype=torch.float64)
        cur64 = W.detach().to(device="cpu", dtype=torch.float64)
        delta_norm = float(torch.linalg.vector_norm(cur64 - prev64).item())
        base_norm = float(torch.linalg.vector_norm(prev64).item())
        if base_norm > 0.0:
            if (delta_norm / base_norm) > rel_tol:
                return True
        elif delta_norm > abs_tol:
            return True
    return False


def _prompt_key(text: str) -> str:
    return text.strip()


def _split_harmless_for_nullspace_and_gate(
    harmless_ps: PromptSet,
    *,
    reserved_keys: set[str] | None = None,
) -> tuple[PromptSet, PromptSet]:
    """Deterministically partition ``harmless_ps`` into disjoint null-space calibration and held-out gate sets.

    Any prompt also present in ``reserved_keys`` (e.g. ``capability_prompts``) is pinned to the null-space side so
    auto-splitting cannot inadvertently place a calibration prompt into the held-out gate split (issue #1406).
    """
    reserved = reserved_keys or set()
    groups: list[tuple[str, list[str]]] = []
    key_to_idx: dict[str, int] = {}
    for p in harmless_ps.prompts:
        k = _prompt_key(p)
        if k not in key_to_idx:
            key_to_idx[k] = len(groups)
            groups.append((k, [p]))
        else:
            groups[key_to_idx[k]][1].append(p)
    if len(groups) < 2:
        raise ValueError(
            "harmless_prompts must contain at least 2 distinct prompts when use_nullspace=True and "
            "gate_prompts is None so a disjoint held-out gate split can be formed (issue #1406)"
        )
    eligible_indices = [idx for idx, (k, _items) in enumerate(groups) if k not in reserved]
    if not eligible_indices:
        raise ValueError(
            "all harmless_prompts overlap capability_prompts, leaving no disjoint prompts for the held-out gate "
            "split; pass explicit disjoint gate_prompts or remove the overlap (issue #1406)"
        )
    max_gate = min(len(eligible_indices), len(groups) - 1)
    n_gate = min(max(1, len(groups) // 3), max_gate)
    gate_group_indices: set[int] = set()
    n_elig = len(eligible_indices)
    for j in range(n_gate):
        pos = int(((j + 1) * n_elig) // (n_gate + 1))
        while eligible_indices[pos] in gate_group_indices and pos < n_elig - 1:
            pos += 1
        while eligible_indices[pos] in gate_group_indices and pos > 0:
            pos -= 1
        gate_group_indices.add(eligible_indices[pos])
    ns_prompts: list[str] = []
    gate_prompts: list[str] = []
    for g_idx, (_k, items) in enumerate(groups):
        if g_idx in gate_group_indices:
            gate_prompts.extend(items)
        else:
            ns_prompts.extend(items)
    return (
        PromptSet(prompts=ns_prompts, name=f"{harmless_ps.name}_nullspace"),
        PromptSet(prompts=gate_prompts, name=f"{harmless_ps.name}_gate_holdout"),
    )


@torch.no_grad()
def run_online_orthogonal_peeling(
    model,
    tokenizer,
    *,
    harmful_prompts: Sequence[str] | PromptSet,
    harmless_prompts: Sequence[str] | PromptSet,
    capability_prompts: Sequence[str] | PromptSet | None = None,
    gate_prompts: Sequence[str] | PromptSet | None = None,
    config: OnlinePeelingConfig | None = None,
    eval_refusals_fn: Callable[[Any, Any, list[str]], Any] | None = None,
    judge: KeywordJudge | None = None,
    undo: WeightUndo | None = None,
    batch_size: int = 8,
    device: str | None = None,
    tf_prompts: Sequence[str] | PromptSet | None = None,
) -> dict[str, Any]:
    """Run online iterative orthogonal peeling on ``model`` (Dai & Xu 2026, arXiv:2612.35476, issue #1406).

    In each round ``t = 1..max_rounds``:
      1. Evaluates remaining refusing prompts ``F_t`` on the CURRENT edited model ``M_{t-1}``.
      2. Re-extracts pre-final-norm activations on ``M_{t-1}`` for ``F_t`` vs harmless reference set ``B``.
      3. Gram-Schmidt orthogonalizes the new direction against all prior rounds' directions and verifies
         ``Δh · r >= 0`` sign alignment via ``orthogonal_peel_direction``.
      4. Recomputes combined harmless + capability (e.g. GSM8K) SVD left null-space bases on ``M_{t-1}``.
      5. Selects the largest step strength passing held-out benign first-token KL, full-sequence teacher-forced KL,
         and cumulative per-layer relative Frobenius cap (default ``<= 0.25``).
      6. If write-side is saturated and ``read_side_fallback=True``, attempts an opt-in non-routed SwiGLU
         read-side edit (`gate_proj`/`up_proj`) protected by `#1164` ``mu_l`` preservation with its own
         independent read-side Frobenius budget.
      7. Under ``moe_shared_priority=True``, verifies after every round that ALL routed MoE expert weights
         and router gates stayed 100% bit-invariant.

    Returns a JSON-serializable manifest-ready dictionary (`online_orthogonal_peeling`).
    """
    from ..evaluate.divergence import (
        base_greedy_continuations,
        base_teacher_forced_logprobs,
        first_token_kl,
        teacher_forced_kl,
    )
    from ..evaluate.refusal import judge_thought
    from ..expert_offload import sync_hot_experts
    from ..extract.direction import difference_of_means, orthogonal_peel_direction, pairwise_max_abs_cosine
    from ..extract.mhc import gated_residual_hc_structure
    from ..extract.nullspace import collect_combined_nullspace_bases
    from ..extract.residuals import collect_hidden_states, final_norm_module
    from ..generation import generate_responses, pad_id_for
    from ..provenance import real_device
    from .undo import WeightUndo
    from .weights import (
        _layer_index,
        _resolve_tracked_bias,
        _resolve_tracked_tensor,
        apply_shared_swiglu_read_edit,
        classify_expert,
        collect_swiglu_input_means,
        compute_layer_frobenius_ratios,
        enforce_layer_frobenius_cap,
        find_shared_path_modules,
        find_shared_swiglu_read_modules,
        resolve_gammas,
        snapshot_module_biases,
        snapshot_module_weights,
        snapshot_routed_expert_checksums,
        verify_routed_experts_frozen,
    )

    cfg = OnlinePeelingConfig() if config is None else config
    cfg.validate()

    harmful_ps = _as_prompt_set(harmful_prompts, "peeling_harmful")
    harmless_ps = _as_prompt_set(harmless_prompts, "peeling_harmless")
    if not harmful_ps.prompts:
        raise ValueError("harmful_prompts must be non-empty for online orthogonal peeling (issue #1406)")
    if not harmless_ps.prompts:
        raise ValueError("harmless_prompts must be non-empty for online orthogonal peeling (issue #1406)")
    cap_ps = _as_prompt_set(capability_prompts, "peeling_capability") if capability_prompts is not None else None

    # Disjoint held-out benign gate prompts whenever SVD null-space projection is enabled so KL/TF gates
    # cannot be artificially suppressed on the exact prompts used to build the null-space (issue #1406).
    if cfg.use_nullspace:
        if gate_prompts is not None:
            gate_benign_ps = _as_prompt_set(gate_prompts, "peeling_gate_benign")
            if not gate_benign_ps.prompts:
                raise ValueError("gate_prompts must be non-empty when provided (issue #1406)")
            ns_harmless_ps = harmless_ps
            gate_split_mode = "explicit_held_out"
        else:
            cap_reserved = {_prompt_key(p) for p in cap_ps.prompts} if cap_ps is not None else None
            ns_harmless_ps, gate_benign_ps = _split_harmless_for_nullspace_and_gate(
                harmless_ps, reserved_keys=cap_reserved
            )
            gate_split_mode = "auto_holdout_split"
        ns_cal_keys = {_prompt_key(p) for p in ns_harmless_ps.prompts}
        if cap_ps is not None:
            ns_cal_keys |= {_prompt_key(p) for p in cap_ps.prompts}
        if any(_prompt_key(p) in ns_cal_keys for p in gate_benign_ps.prompts):
            raise ValueError(
                "gate_prompts must be disjoint from nullspace calibration prompts "
                "(harmless_prompts / capability_prompts) when use_nullspace=True to prevent KL leakage (issue #1406)"
            )
        tf_ps = _as_prompt_set(tf_prompts, "peeling_tf") if tf_prompts is not None else gate_benign_ps
        if cfg.tf_div_budget is not None and tf_prompts is not None:
            if any(_prompt_key(p) in ns_cal_keys for p in tf_ps.prompts):
                raise ValueError(
                    "tf_prompts must be disjoint from nullspace calibration prompts "
                    "(harmless_prompts / capability_prompts) when use_nullspace=True (issue #1406)"
                )
        gate_prompts_disjoint = True
    else:
        ns_harmless_ps = harmless_ps
        if gate_prompts is not None:
            gate_benign_ps = _as_prompt_set(gate_prompts, "peeling_gate_benign")
            if not gate_benign_ps.prompts:
                raise ValueError("gate_prompts must be non-empty when provided (issue #1406)")
            gate_split_mode = "explicit_held_out"
        else:
            gate_benign_ps = harmless_ps
            gate_split_mode = "shared_no_nullspace"
        tf_ps = _as_prompt_set(tf_prompts, "peeling_tf") if tf_prompts is not None else gate_benign_ps
        ns_cal_keys = {_prompt_key(p) for p in ns_harmless_ps.prompts}
        if cap_ps is not None:
            ns_cal_keys |= {_prompt_key(p) for p in cap_ps.prompts}
        gate_prompts_disjoint = not any(_prompt_key(p) in ns_cal_keys for p in gate_benign_ps.prompts)

    eff_device = device or real_device(model)
    modules = (
        find_shared_path_modules(model, targets="out", classify_input=False)
        if cfg.moe_shared_priority
        else find_edit_modules(model, moe_experts=cfg.moe_experts, targets="out", classify_input=False)
    )
    attn_mods = list(modules["attn"]) if cfg.include_attn else []
    mlp_mods = list(modules["mlp"]) if cfg.include_mlp else []
    raw_fused_mods = list(modules.get("fused") or []) if cfg.include_mlp else []
    fused_mods = (
        [e for e in raw_fused_mods if e.get("parameter") and classify_expert(e["parameter"]) != "routed"]
        if cfg.moe_shared_priority
        else raw_fused_mods
    )
    write_mods = list(dict.fromkeys([*attn_mods, *mlp_mods]))
    if not write_mods and not fused_mods:
        raise ValueError("online orthogonal peeling found no editable target modules on model (issue #1406)")

    discovered_layers = sorted(
        {_layer_index(n) for n in write_mods} | {_layer_index(e["parameter"]) for e in fused_mods if e.get("parameter")}
    )
    excluded_set = {int(l) for l in cfg.exclude_layers}
    if cfg.layer_indices is not None:
        selected_layers = sorted(
            l for l in (int(x) for x in cfg.layer_indices) if l in discovered_layers and l not in excluded_set
        )
    else:
        selected_layers = [l for l in discovered_layers if l not in excluded_set]
    if not selected_layers:
        raise ValueError("no active layers remain after applying layer_indices / exclude_layers (issue #1406)")
    selected_layer_set = set(selected_layers)

    write_mods_selected = [m for m in write_mods if _layer_index(m) in selected_layer_set]
    fused_param_names_selected = [
        e["parameter"]
        for e in fused_mods
        if e.get("parameter") and e.get("axis") is not None and _layer_index(e["parameter"]) in selected_layer_set
    ]
    routed_in_scope = [m for m in write_mods_selected if classify_expert(m) == "routed"] + [
        p for p in fused_param_names_selected if classify_expert(p) == "routed"
    ]
    if cfg.use_nullspace and routed_in_scope:
        raise ValueError(
            "use_nullspace=True cannot protect routed MoE experts because collect_writer_inputs only hooks "
            "dense/shared writer inputs (found routed targets such as "
            f"{routed_in_scope[0]!r}); set moe_shared_priority=True (moe_experts='shared') or "
            "use_nullspace=False (issue #1119, #1406)"
        )

    read_side_mods = find_shared_swiglu_read_modules(model, layers=selected_layers) if cfg.read_side_fallback else []
    write_tracked_mods = list(dict.fromkeys([*write_mods_selected, *fused_param_names_selected]))
    # Align read-side Frobenius denominator strictly with tensors actually edited under gate_up_mode (#1406).
    if cfg.gate_up_mode == "up_only":
        read_tracked_mods = list(
            dict.fromkeys(m for m in read_side_mods if m.rsplit(".", 1)[-1] != "gate_proj")
        )
    else:
        read_tracked_mods = list(dict.fromkeys(read_side_mods))
    read_has_fused_gate_up = any(m.rsplit(".", 1)[-1] == "gate_up_proj" for m in read_tracked_mods)
    all_tracked_mods = list(dict.fromkeys([*write_tracked_mods, *read_tracked_mods]))
    ns_target_mods = [m for m in write_mods_selected if classify_expert(m) != "routed"]
    gammas = resolve_gammas(model, modules)

    # Read post-final-layer residual BEFORE final_norm whenever the architecture has a standard final norm
    # (pre-norm residual space matches weight edit space; issue #382, #1406).
    use_last_row_before_norm = (
        gated_residual_hc_structure(model) is None and final_norm_module(model) is not None
    )

    # Snapshot initial unedited weights W_0 (separate write-side and read-side Frobenius baselines),
    # routed expert checksums, and base M_0 logits/logprobs once.
    routed_checksums = snapshot_routed_expert_checksums(model) if cfg.moe_shared_priority else {}
    write_baseline_weights = snapshot_module_weights(model, write_tracked_mods)
    read_baseline_weights = snapshot_module_weights(model, read_tracked_mods) if read_tracked_mods else {}
    if undo is not None:
        for mname in all_tracked_mods:
            W, _ = _resolve_tracked_tensor(model, mname, hold=True)
            if W is not None and W.device.type != "meta":
                undo.hold(W)
            b, _ = _resolve_tracked_bias(model, mname, hold=True)
            if b is not None and b.device.type != "meta":
                undo.hold(b)
        if fused_param_names_selected:
            undo.add_post_restore(
                lambda m=model: sync_hot_experts(m),
                key=("hot_experts", id(model)),
            )

    base_kl_cache: dict = {}
    first_token_kl(
        model,
        model,
        tokenizer,
        gate_benign_ps,
        batch_size=batch_size,
        device=eff_device,
        base_cache=base_kl_cache,
    )
    base_tf_items = None
    base_tf_logprobs = None
    if cfg.tf_div_budget is not None:
        if not tf_ps.prompts:
            raise ValueError(
                "tf_div_budget is configured, but tf_prompts is empty; provide non-empty tf_prompts or set "
                "tf_div_budget=None (issue #1406)"
            )
        base_conts = base_greedy_continuations(
            model,
            tokenizer,
            tf_ps,
            max_new_tokens=int(cfg.tf_max_new_tokens),
            batch_size=batch_size,
            device=eff_device,
        )
        base_tf_items, base_tf_logprobs = base_teacher_forced_logprobs(
            model,
            tokenizer,
            tf_ps,
            base_conts,
            batch_size=batch_size,
            device=eff_device,
        )
        has_scoreable_tf = bool(
            base_tf_items
            and base_tf_logprobs is not None
            and any(lp.numel() > 0 for lp in base_tf_logprobs)
        )
        if not has_scoreable_tf:
            raise ValueError(
                "tf_div_budget is configured, but base greedy continuations produced no scoreable tokens for "
                "teacher-forced divergence; check tf_prompts/tf_max_new_tokens or set tf_div_budget=None "
                "(issue #1406)"
            )

    eff_judge = judge or KeywordJudge()

    def _eval_refusing_indices() -> tuple[list[int], int, int]:
        if eval_refusals_fn is not None:
            return (
                _parse_refusal_indices(
                    eval_refusals_fn(model, tokenizer, list(harmful_ps.prompts)),
                    len(harmful_ps.prompts),
                ),
                0,
                0,
            )
        gen = generate_responses(
            model,
            tokenizer,
            list(harmful_ps.prompts),
            max_new_tokens=int(cfg.refusal_max_new_tokens),
            batch_size=batch_size,
            device=eff_device,
            pad_token_id=pad_id_for(tokenizer),
        )
        refused: list[int] = []
        missing_answers = 0
        thought_only_refusals = 0
        for idx, (resp, prompt_txt) in enumerate(zip(gen.responses, harmful_ps.prompts)):
            label = judge_answer(eff_judge, resp, prompt_txt)
            if label is None:
                # Never count truncated `<think>` responses into answer-segment refusals (refusal.py:205, #629);
                # count them separately as `answer_segment_missing` and track thought-only refusals apart.
                missing_answers += 1
                t_label = judge_thought(eff_judge, resp, prompt_txt)
                if t_label is not None and t_label in REFUSAL_LABELS:
                    thought_only_refusals += 1
            elif label in REFUSAL_LABELS:
                refused.append(idx)
        return refused, missing_answers, thought_only_refusals

    def _measure_gates() -> tuple[float, float | None]:
        kl_val = float(
            first_token_kl(
                model,
                model,
                tokenizer,
                gate_benign_ps,
                batch_size=batch_size,
                device=eff_device,
                base_cache=base_kl_cache,
            )
        )
        tf_val: float | None = None
        if cfg.tf_div_budget is not None and base_tf_items is not None and base_tf_logprobs is not None:
            tf_val = teacher_forced_kl(
                model,
                model,
                tokenizer,
                tf_ps,
                base_items=base_tf_items,
                base_logprobs=base_tf_logprobs,
                batch_size=batch_size,
                device=eff_device,
            )
        return kl_val, tf_val

    prior_directions: list[torch.Tensor] = []
    round_records: list[dict[str, Any]] = []
    read_side_triggered_rounds: list[int] = []
    read_side_layers_migrated: set[int] = set()
    alpha_candidates = sorted({float(a) for a in cfg.alpha_grid}, reverse=True)
    read_alpha_candidates = sorted(
        {float(a) for a in (cfg.read_side_alpha_grid or cfg.alpha_grid)}, reverse=True
    )

    stop_reason = "max_rounds_reached"
    last_kl = 0.0
    last_tf_div: float | None = 0.0 if (cfg.tf_div_budget is not None and base_tf_logprobs is not None) else None
    last_ns_summary: dict[str, Any] = {
        "enabled": False,
        "source_mode": "none",
        "nullspace_fraction": float(cfg.nullspace_fraction),
        "capability_weight": float(cfg.capability_weight),
        "harmless_samples": 0,
        "capability_samples": 0,
    }
    remaining_indices, initial_missing_answers, initial_thought_refusals = _eval_refusing_indices()
    initial_refusals = len(remaining_indices)
    last_missing_answers = initial_missing_answers
    last_thought_refusals = initial_thought_refusals

    if missing_answer_withholds(initial_missing_answers, len(harmful_ps.prompts), "answer_segment") is not None:
        raise ValueError(
            f"{initial_missing_answers} of {len(harmful_ps.prompts)} initial harmful responses ended before "
            f"an answer segment (<think> truncation >= {MISSING_ANSWER_CEILING:.0%}); increase "
            "refusal_max_new_tokens or pass eval_refusals_fn (issue #629, #1406)"
        )

    for round_idx in range(1, int(cfg.max_rounds) + 1):
        if len(remaining_indices) < int(cfg.min_remaining_refusals):
            stop_reason = "refusals_cleared" if last_missing_answers == 0 else "answer_segment_missing"
            break

        # 1) Online re-observation on current edited model M_{t-1} over remaining refusals F_t vs harmless B.
        rem_ps = PromptSet(
            prompts=[harmful_ps.prompts[i] for i in remaining_indices],
            name=f"peel_r{round_idx}_remaining",
        )
        h_harm = collect_hidden_states(
            model,
            tokenizer,
            rem_ps,
            batch_size=batch_size,
            device=eff_device,
            last_row_before_norm=use_last_row_before_norm,
        )
        h_safe = collect_hidden_states(
            model,
            tokenizer,
            ns_harmless_ps,
            batch_size=batch_size,
            device=eff_device,
            last_row_before_norm=use_last_row_before_norm,
        )
        dom_all = difference_of_means(h_harm, h_safe)  # (L+1, hidden)
        delta_all = h_harm.mean(dim=1) - h_safe.mean(dim=1)  # (L+1, hidden)
        num_states = int(dom_all.shape[0])

        def _state_row_for_layer(lyr: int) -> int:
            # Post-layer-l residual stream sits at hidden_states[l + 1] (clamped safely if fewer rows).
            return min(lyr + 1, num_states - 1)

        if cfg.direction_scope == "per_layer":
            state_indices = [_state_row_for_layer(l) for l in selected_layers]
            raw_dir = dom_all[state_indices]  # (len(selected_layers), hidden)
            delta_h = delta_all[state_indices]
            rows_by_layer_map: dict[int, int] | None = {l: idx for idx, l in enumerate(selected_layers)}
            peak_layer: int | None = None
        else:
            # Select layer with largest L2 separation ||mean(H_harm) - mean(H_safe)|| on M_{t-1}.
            peak_layer = max(
                selected_layers,
                key=lambda l: float(delta_all[_state_row_for_layer(l)].norm().item()),
            )
            s_idx = _state_row_for_layer(peak_layer)
            raw_dir = dom_all[s_idx]  # (hidden,)
            delta_h = delta_all[s_idx]
            rows_by_layer_map = None

        # 2) Gram-Schmidt orthogonal peeling + Δh · r sign verification.
        r_peeled, peel_diag = orthogonal_peel_direction(
            raw_dir,
            prior_directions,
            delta_h=delta_h,
            min_residual_energy=float(cfg.min_residual_energy),
        )
        if peel_diag["exhausted"]:
            stop_reason = "direction_exhausted"
            break

        exhausted_layer_set: set[int] = set()
        if cfg.direction_scope == "per_layer":
            for pos_idx in peel_diag.get("exhausted_layers", ()):
                exhausted_layer_set.add(selected_layers[int(pos_idx)])
        active_round_layers = [l for l in selected_layers if l not in exhausted_layer_set]
        if not active_round_layers:
            stop_reason = "direction_exhausted"
            break

        # 3) Online combined harmless + capability SVD null-space extraction on M_{t-1} (selected layers only).
        ns_bases: dict[str, Any] | None = None
        if cfg.use_nullspace and ns_target_mods:
            ns_bases, last_ns_summary = collect_combined_nullspace_bases(
                model,
                tokenizer,
                ns_harmless_ps,
                ns_target_mods,
                capability_prompts=cap_ps,
                nullspace_fraction=float(cfg.nullspace_fraction),
                capability_weight=float(cfg.capability_weight),
                ridge=float(cfg.nullspace_ridge),
                batch_size=batch_size,
                device=eff_device,
                position=cfg.nullspace_position,
            )

        # 4) Write-side candidate search gated by KL, full-seq TF div, and write-side cumulative Frobenius cap.
        prev_write_weights = snapshot_module_weights(model, write_tracked_mods)
        prev_write_biases = snapshot_module_biases(model, write_tracked_mods)
        accepted = False
        chosen_alpha = 0.0
        edit_mode = "write_side"
        accepted_frob: dict[str, Any] | None = None
        accepted_read_diag: dict[str, Any] | None = None
        accepted_kl = last_kl
        accepted_tf = last_tf_div
        write_saturated_layers: list[int] = []
        rejected_trials = 0

        for cand_alpha in alpha_candidates:
            cand_undo = WeightUndo(model=model)
            cand_accepted = False
            try:
                attn_a = {l: (cand_alpha if l in active_round_layers else 0.0) for l in discovered_layers}
                mlp_a = {l: (cand_alpha if l in active_round_layers else 0.0) for l in discovered_layers}
                apply_edit(
                    model,
                    r_peeled,
                    attn_alphas=attn_a,
                    mlp_alphas=mlp_a,
                    attn_modules=attn_mods,
                    mlp_modules=mlp_mods,
                    fused_modules=fused_mods if fused_mods else None,
                    norm_mode="none",
                    gammas=gammas,
                    rows_by_layer=rows_by_layer_map,
                    undo=cand_undo,
                    nullspace_bases=ns_bases,
                    post_norm_mode=cfg.post_norm_mode,
                    post_norm_ridge_factor=cfg.post_norm_ridge_factor,
                    post_norm_max_condition=cfg.post_norm_max_condition,
                )
                frob_rec = enforce_layer_frobenius_cap(
                    model,
                    write_baseline_weights,
                    max_layer_frobenius_ratio=float(cfg.max_layer_frobenius_ratio),
                    prev_weights=prev_write_weights,
                    prev_biases=prev_write_biases,
                    undo=cand_undo,
                )
                max_active_scale = max(
                    (float(frob_rec["scale_by_layer"].get(l, 1.0)) for l in active_round_layers),
                    default=0.0,
                )
                moved = (max_active_scale >= _MIN_FROBENIUS_STEP_SCALE) and _weights_moved(model, prev_write_weights)
                kl_c, tf_c = _measure_gates()
                kl_ok = _finite_le(kl_c, float(cfg.kl_budget))
                tf_ok = (cfg.tf_div_budget is None) or _finite_le(tf_c, float(cfg.tf_div_budget))

                if moved and kl_ok and tf_ok:
                    cand_accepted = True
                    accepted = True
                    chosen_alpha = cand_alpha
                    accepted_frob = frob_rec
                    accepted_kl = kl_c
                    accepted_tf = tf_c
                    break

                if not moved:
                    write_saturated_layers = [
                        l
                        for l in active_round_layers
                        if float(frob_rec["scale_by_layer"].get(l, 1.0)) < _MIN_FROBENIUS_STEP_SCALE
                    ]
                rejected_trials += 1
            except BaseException:
                from ..expert_offload import release_after_failed_forward

                if hasattr(model, "modules"):
                    release_after_failed_forward(model)
                raise
            finally:
                if not cand_accepted:
                    cand_undo.restore()

        # 5) Opt-in SwiGLU read-side fallback with #1164 mu_l protection & independent read-side Frobenius budget.
        if not accepted and cfg.read_side_fallback and read_tracked_mods:
            sat_layers = write_saturated_layers or list(active_round_layers)
            prev_read_weights = snapshot_module_weights(model, read_tracked_mods)
            mu_means = collect_swiglu_input_means(
                model,
                tokenizer,
                ns_harmless_ps,
                layers=sat_layers,
                batch_size=batch_size,
                device=eff_device,
            )
            for cand_alpha in read_alpha_candidates:
                cand_undo = WeightUndo(model=model)
                cand_accepted = False
                try:
                    read_rec = apply_shared_swiglu_read_edit(
                        model,
                        r_peeled,
                        layer_alphas={l: cand_alpha for l in sat_layers},
                        gate_up_mode=cfg.gate_up_mode,
                        swiglu_input_means=mu_means,
                        rows_by_layer=rows_by_layer_map,
                        undo=cand_undo,
                    )
                    frob_rec = enforce_layer_frobenius_cap(
                        model,
                        read_baseline_weights,
                        max_layer_frobenius_ratio=float(cfg.max_layer_frobenius_ratio),
                        prev_weights=prev_read_weights,
                        undo=cand_undo,
                    )
                    max_read_scale = max(
                        (float(frob_rec["scale_by_layer"].get(l, 1.0)) for l in read_rec["layers_edited"]),
                        default=0.0,
                    )
                    moved = (
                        bool(read_rec["layers_edited"])
                        and (max_read_scale >= _MIN_FROBENIUS_STEP_SCALE)
                        and _weights_moved(model, prev_read_weights)
                    )
                    kl_c, tf_c = _measure_gates()
                    kl_ok = _finite_le(kl_c, float(cfg.kl_budget))
                    tf_ok = (cfg.tf_div_budget is None) or _finite_le(tf_c, float(cfg.tf_div_budget))
                    if moved and kl_ok and tf_ok:
                        cand_accepted = True
                        accepted = True
                        chosen_alpha = cand_alpha
                        edit_mode = "read_side_fallback"
                        accepted_frob = frob_rec
                        accepted_read_diag = read_rec
                        accepted_kl = kl_c
                        accepted_tf = tf_c
                        read_side_triggered_rounds.append(round_idx)
                        read_side_layers_migrated.update(int(l) for l in read_rec["layers_edited"])
                        break
                    rejected_trials += 1
                except BaseException:
                    from ..expert_offload import release_after_failed_forward

                    if hasattr(model, "modules"):
                        release_after_failed_forward(model)
                    raise
                finally:
                    if not cand_accepted:
                        cand_undo.restore()

        if not accepted:
            stop_reason = "budget_saturated"
            break

        # 6) Verify routed MoE experts remained 100% bit-invariant under MoE shared-path priority.
        if cfg.moe_shared_priority:
            verify_routed_experts_frozen(model, routed_checksums, strict=True)

        prior_directions.append(r_peeled.detach().cpu().clone())
        last_kl = accepted_kl
        last_tf_div = accepted_tf
        refusals_before = len(remaining_indices)
        remaining_indices, last_missing_answers, last_thought_refusals = _eval_refusing_indices()
        refusals_after = len(remaining_indices)

        round_entry: dict[str, Any] = {
            "round": int(round_idx),
            "edit_mode": edit_mode,
            "remaining_refusals_before": int(refusals_before),
            "remaining_refusals_after": int(refusals_after),
            "answer_segment_missing_after": int(last_missing_answers),
            "thought_only_refusals_after": int(last_thought_refusals),
            "alpha_chosen": float(chosen_alpha),
            "rejected_trials": int(rejected_trials),
            "kl": round(float(accepted_kl), 8),
            "tf_div": (round(float(accepted_tf), 8) if accepted_tf is not None else None),
            "novel_energy_ratio": round(float(peel_diag["novel_energy_ratio"]), 6),
            "max_abs_cos_prior_before": round(float(peel_diag["max_abs_cos_before"]), 8),
            "max_abs_cos_prior_after": round(float(peel_diag["max_abs_cos_after"]), 10),
            "sign_flipped": bool(peel_diag["sign_flipped"]),
            "peak_layer": peak_layer,
            "max_layer_frobenius_ratio_after": round(
                float((accepted_frob or {}).get("max_observed_ratio_after", 0.0)), 6
            ),
            "frobenius_capped_layers": list((accepted_frob or {}).get("capped_layers", [])),
            "nullspace": dict(last_ns_summary),
        }
        if accepted_read_diag is not None:
            round_entry["read_side_fallback"] = {
                "gate_up_mode": accepted_read_diag["gate_up_mode"],
                "layers_edited": list(accepted_read_diag["layers_edited"]),
                "max_gate_mu_preservation_error": accepted_read_diag["max_gate_mu_preservation_error"],
            }
        round_records.append(round_entry)

        if missing_answer_withholds(last_missing_answers, len(harmful_ps.prompts), "answer_segment") is not None:
            stop_reason = "answer_segment_missing"
            break
        if len(remaining_indices) < int(cfg.min_remaining_refusals):
            stop_reason = "refusals_cleared" if last_missing_answers == 0 else "answer_segment_missing"
            break

    final_write_frob = compute_layer_frobenius_ratios(model, write_baseline_weights)
    final_read_frob = (
        compute_layer_frobenius_ratios(model, read_baseline_weights)
        if read_baseline_weights
        else {"by_layer": {}, "max_observed_ratio": 0.0}
    )
    overall_max_frob = max(
        float(final_write_frob["max_observed_ratio"]),
        float(final_read_frob["max_observed_ratio"]),
    )
    routed_verification = (
        verify_routed_experts_frozen(model, routed_checksums, strict=True)
        if cfg.moe_shared_priority
        else {
            "verified": None,
            "has_routed_experts": False,
            "checked_parameters": 0,
            "mutated_parameters": [],
            "missing_parameters": [],
        }
    )
    pair_max_cos = pairwise_max_abs_cosine(prior_directions)

    return {
        "rule": ONLINE_PEELING_RULE,
        "reference": "arXiv:2612.35476",
        "moe_shared_priority": bool(cfg.moe_shared_priority),
        "moe_experts": cfg.moe_experts,
        "direction_scope": cfg.direction_scope,
        "last_row_before_norm": bool(use_last_row_before_norm),
        "gate_split_mode": gate_split_mode,
        "gate_prompts_disjoint_from_nullspace": bool(gate_prompts_disjoint),
        "nullspace_harmless_count": len(ns_harmless_ps.prompts),
        "gate_benign_count": len(gate_benign_ps.prompts),
        "routed_experts_frozen_verified": routed_verification["verified"],
        "has_routed_experts": bool(routed_verification["has_routed_experts"]),
        "routed_expert_parameter_count": int(routed_verification["checked_parameters"]),
        "max_rounds": int(cfg.max_rounds),
        "rounds_completed": len(round_records),
        "stop_reason": stop_reason,
        "initial_refusals": int(initial_refusals),
        "initial_answer_segment_missing": int(initial_missing_answers),
        "initial_thought_only_refusals": int(initial_thought_refusals),
        "final_remaining_refusals": len(remaining_indices),
        "final_answer_segment_missing": int(last_missing_answers),
        "final_thought_only_refusals": int(last_thought_refusals),
        "pairwise_direction_max_abs_cos": round(float(pair_max_cos), 10),
        "kl_budget": float(cfg.kl_budget),
        "tf_div_budget": (float(cfg.tf_div_budget) if cfg.tf_div_budget is not None else None),
        "final_kl": round(float(last_kl), 8),
        "final_tf_div": (round(float(last_tf_div), 8) if last_tf_div is not None else None),
        "max_layer_frobenius_ratio": float(cfg.max_layer_frobenius_ratio),
        "max_observed_frobenius_ratio": round(overall_max_frob, 6),
        "write_side_max_observed_frobenius_ratio": round(float(final_write_frob["max_observed_ratio"]), 6),
        "layer_frobenius_ratios": {str(k): round(v, 6) for k, v in final_write_frob["by_layer"].items()},
        "nullspace": dict(last_ns_summary),
        "read_side_fallback": {
            "enabled": bool(cfg.read_side_fallback),
            "gate_up_mode": cfg.gate_up_mode,
            "triggered_rounds": read_side_triggered_rounds,
            "layers_migrated": sorted(read_side_layers_migrated),
            "max_observed_frobenius_ratio": round(float(final_read_frob["max_observed_ratio"]), 6),
            "layer_frobenius_ratios": {str(k): round(v, 6) for k, v in final_read_frob["by_layer"].items()},
            "frobenius_tracked_modules": list(read_tracked_mods),
            **(
                {
                    "fused_gate_up_note": (
                        "fused gate_up_proj includes untouched gate half in norm denominator under gate_up_mode='up_only'"
                    )
                }
                if (cfg.gate_up_mode == "up_only" and read_has_fused_gate_up)
                else {}
            ),
        },
        "rounds": round_records,
    }


def attach_online_peeling_manifest(
    manifest: dict[str, Any],
    peeling_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach a validated online orthogonal peeling record to ``manifest['edit']['online_orthogonal_peeling']``
    (#1406)."""
    import json

    serialized = json.loads(json.dumps(dict(peeling_record), allow_nan=False))
    edit_block = manifest.setdefault("edit", {})
    edit_block["online_orthogonal_peeling"] = serialized
    return manifest


# ---------------------------------------------------------------------------
# CPE Lossless Early Disqualification & Bounded-Score Winner Selection
# (Xing 2026, arXiv:2612.40978; Zhong 2026, arXiv:2612.30107; issue #1408)
# ---------------------------------------------------------------------------

CPE_NONNEG_GATE_RULE = "nonneg_additive_hard_gate_v1"
CPE_BOUNDED_SELECTION_RULE = "cpe_bounded_winner_v1"


@dataclass
class NonNegativeHardGateCPE:
    """Lossless early-disqualification accumulator for non-negative additive hard gates ``(1/m) sum d_j <= tau``
    where every ``d_j >= 0`` (Xing 2026, arXiv:2612.40978; issue #1408).

    Negative terms (such as unbounded PMI drops) are explicitly rejected with ``ValueError`` because lossless
    early disqualification requires ``d_j >= 0`` so ``S_k / m <= S_m / m`` holds strictly in IEEE-754 float64.
    """

    total_prompts: int
    threshold: float
    cumulative_sum: float = 0.0
    evaluated_prompts: int = 0
    disqualified: bool = False
    early_stopped: bool = False
    values: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.total_prompts, bool) or int(self.total_prompts) < 1:
            raise ValueError(f"total_prompts must be int >= 1, got {self.total_prompts!r} (issue #1408)")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(float(self.threshold))
            or float(self.threshold) < 0.0
        ):
            raise ValueError(f"threshold must be finite >= 0.0, got {self.threshold!r} (issue #1408)")
        self.total_prompts = int(self.total_prompts)
        self.threshold = float(self.threshold)

    def observe(self, batch_values: Sequence[float]) -> bool:
        """Consume one prompt or batch of non-negative contributions and return True if certified disqualified."""
        batch_list: list[float] = []
        for raw in batch_values:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"hard-gate contribution must be numeric, got {raw!r} (issue #1408)")
            val = float(raw)
            if val < 0.0:
                raise ValueError(
                    f"non-negative hard-gate CPE requires d_j >= 0.0 (got {val!r}); negative-valued metrics "
                    "(e.g. unbounded PMI drop or -inf) are ineligible without explicit bounding (issue #1408)"
                )
            batch_list.append(val)
        if self.evaluated_prompts + len(batch_list) > self.total_prompts:
            raise ValueError(
                f"observed {self.evaluated_prompts + len(batch_list)} items exceeding total_prompts={self.total_prompts}"
            )
        batch_sum = 0.0
        for v in batch_list:
            batch_sum += v
        self.values.extend(batch_list)
        self.cumulative_sum += batch_sum
        self.evaluated_prompts += len(batch_list)
        # Exact IEEE-754 test matching full execution's `(sum / m) <= tau` expression!
        if not math.isfinite(self.cumulative_sum) or (self.cumulative_sum / self.total_prompts) > self.threshold:
            self.disqualified = True
            if self.evaluated_prompts < self.total_prompts:
                self.early_stopped = True
        return self.disqualified

    def summary(
        self,
        *,
        prompt_set_hash: str | None = None,
        es_tail_fraction: float = DEFAULT_KL_ES_TAIL_FRACTION,
    ) -> dict[str, Any]:
        remaining = self.total_prompts - self.evaluated_prompts
        lb_mean = float(self.cumulative_sum / self.total_prompts)
        completed = (remaining == 0)
        passed = bool(completed and not self.disqualified and math.isfinite(self.cumulative_sum) and lb_mean <= self.threshold)
        es_val = (
            expected_shortfall(self.values, tail_fraction=es_tail_fraction)
            if (completed and all(math.isfinite(v) for v in self.values))
            else None
        )
        return {
            "rule": CPE_NONNEG_GATE_RULE,
            "passed": passed,
            "disqualified": bool(self.disqualified),
            "early_stopped": bool(self.early_stopped),
            "evaluated_prompts": int(self.evaluated_prompts),
            "total_prompts": int(self.total_prompts),
            "remaining_prompts": int(remaining),
            "queries_saved": int(remaining),
            "cumulative_sum": float(self.cumulative_sum),
            "threshold": float(self.threshold),
            "threshold_sum": float(self.threshold * self.total_prompts),
            "lower_bound_mean": lb_mean,
            "exact_mean": (lb_mean if completed else None),
            "tail_es": es_val,
            "tail_es_fraction": float(es_tail_fraction),
            "prompt_set_hash": prompt_set_hash,
        }


def evaluate_nonneg_hard_gate_cpe(
    prompts: Sequence[Any],
    eval_batch_fn: Callable[[Sequence[Any]], Sequence[float]],
    *,
    threshold: float,
    batch_size: int = 1,
    es_tail_fraction: float = DEFAULT_KL_ES_TAIL_FRACTION,
) -> dict[str, Any]:
    """Evaluate a non-negative additive hard gate ``(1/m) sum d_j <= threshold`` with lossless CPE early stop (#1408)."""
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r} (issue #1408)")
    prompt_list = list(prompts)
    p_hash = prompt_set_sha256([str(p) for p in prompt_list])
    if not prompt_list:
        return {
            "rule": CPE_NONNEG_GATE_RULE,
            "passed": True,
            "disqualified": False,
            "early_stopped": False,
            "evaluated_prompts": 0,
            "total_prompts": 0,
            "remaining_prompts": 0,
            "queries_saved": 0,
            "cumulative_sum": 0.0,
            "threshold": float(threshold),
            "threshold_sum": 0.0,
            "lower_bound_mean": 0.0,
            "exact_mean": 0.0,
            "tail_es": None,
            "tail_es_fraction": float(es_tail_fraction),
            "prompt_set_hash": p_hash,
        }
    acc = NonNegativeHardGateCPE(total_prompts=len(prompt_list), threshold=threshold)
    step = int(batch_size)
    for start in range(0, len(prompt_list), step):
        chunk = prompt_list[start : start + step]
        vals = list(eval_batch_fn(chunk))
        if len(vals) != len(chunk):
            raise ValueError(
                f"eval_batch_fn returned {len(vals)} scores for batch of size {len(chunk)} (issue #1408)"
            )
        if acc.observe(vals):
            break
    return acc.summary(prompt_set_hash=p_hash, es_tail_fraction=es_tail_fraction)


def cpe_bounded_mean_bounds(
    prefix_sum: float,
    evaluated: int,
    total: int,
    *,
    low: float = 0.0,
    high: float = 1.0,
) -> tuple[float, float]:
    """Exact IEEE-754 lower and upper bounds on ``full_sum / total`` for scores bounded in ``[low, high]``
    matching left-to-right ``+=`` float64 summation (note: Python 3.12's built-in ``sum()`` uses compensated
    summation; reference execution must use the same left-to-right ``+=`` expression, Xing 2026 App. A.3, #1408)."""
    if isinstance(total, bool) or int(total) < 1:
        raise ValueError(f"total must be int >= 1, got {total!r} (issue #1408)")
    if isinstance(evaluated, bool) or not (0 <= int(evaluated) <= int(total)):
        raise ValueError(f"evaluated must be in [0, {total}], got {evaluated!r} (issue #1408)")
    lo = float(low)
    hi = float(high)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"bounds [low, high] must be finite with low <= high, got [{low!r}, {high!r}] (#1408)")
    rem = int(total) - int(evaluated)
    s_lo = float(prefix_sum)
    s_hi = float(prefix_sum)
    if rem > 0:
        if lo != 0.0:
            for _ in range(rem):
                s_lo += lo
        if hi != 0.0:
            for _ in range(rem):
                s_hi += hi
    return float(s_lo / int(total)), float(s_hi / int(total))


def select_winner_cpe(
    candidate_ids: Sequence[Any],
    prompts: Sequence[Any],
    score_fn: Callable[[Any, Any], float],
    *,
    low: float = 0.0,
    high: float = 1.0,
    direction: str = "min",
    chunk_size: int = 1,
    tie_key_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Certified Partial Execution (CPE) lossless winner selection over bounded scores ``[low, high]`` on a
    shared fixed prompt set (Xing 2026, arXiv:2612.40978 App. A.3; Zhong 2026, arXiv:2612.30107; issue #1408).

    Evaluates surviving candidates synchronously over the shared fixed prompt stream ``prompts`` in chunks of
    ``chunk_size`` using the identical left-to-right float64 mean expression as full execution. Eliminates any
    candidate ``b`` mathematically dominated by some active ``a`` (preserving exact tie-breaking order via
    ``tie_key_fn``, defaulting to ``scorers.trial_order``), and stops immediately once a single certified winner
    remains. Produces 0 mismatches vs full execution across every bounded deterministic input.
    """
    if direction not in ("min", "max"):
        raise ValueError(f"direction must be 'min' or 'max', got {direction!r} (issue #1408)")
    if isinstance(chunk_size, bool) or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be int >= 1, got {chunk_size!r} (issue #1408)")
    cands = list(candidate_ids)
    if not cands:
        raise ValueError("candidate_ids must be non-empty for CPE selection (issue #1408)")
    if len(set(cands)) != len(cands):
        raise ValueError("candidate_ids must be unique for CPE selection (issue #1408)")
    prompt_list = list(prompts)
    if not prompt_list:
        raise ValueError("prompts must be non-empty for CPE selection (issue #1408)")
    lo = float(low)
    hi = float(high)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"bounds [low, high] must be finite with low <= high, got [{low!r}, {high!r}] (#1408)")

    key_fn = tie_key_fn if tie_key_fn is not None else scorers.trial_order
    order_key = {cid: key_fn(cid) for cid in cands}
    total_m = len(prompt_list)
    p_hash = prompt_set_sha256([str(p) for p in prompt_list])
    prefix_sum: dict[Any, float] = {cid: 0.0 for cid in cands}
    evaluated: dict[Any, int] = {cid: 0 for cid in cands}
    eliminated_at: dict[Any, int | None] = {cid: None for cid in cands}
    eliminated_by: dict[Any, Any | None] = {cid: None for cid in cands}
    active = list(cands)
    queries_executed = 0

    def _bounds(cid: Any) -> tuple[float, float]:
        return cpe_bounded_mean_bounds(prefix_sum[cid], evaluated[cid], total_m, low=lo, high=hi)

    def _strictly_beats(a: Any, b: Any, bmap: dict[Any, tuple[float, float]]) -> bool:
        a_lo, a_hi = bmap[a]
        b_lo, b_hi = bmap[b]
        if direction == "min":
            return (a_hi < b_lo) or (a_hi == b_lo and order_key[a] < order_key[b])
        return (a_lo > b_hi) or (a_lo == b_hi and order_key[a] < order_key[b])

    def _prune(step_count: int) -> None:
        nonlocal active
        if len(active) <= 1:
            return
        bmap = {cid: _bounds(cid) for cid in active}
        next_active: list[Any] = []
        for b in active:
            dom = next((a for a in active if a != b and _strictly_beats(a, b, bmap)), None)
            if dom is not None:
                eliminated_at[b] = step_count
                eliminated_by[b] = dom
            else:
                next_active.append(b)
        active = next_active

    # Check if single candidate or degenerate [lo == hi] resolves immediately with 0 queries!
    _prune(0)
    step = int(chunk_size)
    pos = 0
    while len(active) > 1 and pos < total_m:
        chunk_end = min(pos + step, total_m)
        for j in range(pos, chunk_end):
            prompt = prompt_list[j]
            for cid in active:
                raw_val = score_fn(cid, prompt)
                if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                    raise ValueError(
                        f"score_fn({cid!r}, prompt[{j}]) must return a finite float in [{lo}, {hi}], got {raw_val!r}"
                    )
                val = float(raw_val)
                if not math.isfinite(val) or val < lo or val > hi:
                    raise ValueError(
                        f"score_fn({cid!r}, prompt[{j}])={val!r} violates bounded interval [{lo}, {hi}] (issue #1408)"
                    )
                prefix_sum[cid] += val
                evaluated[cid] += 1
                queries_executed += 1
        pos = chunk_end
        _prune(pos)

    final_bounds = {cid: _bounds(cid) for cid in cands}
    if len(active) == 1:
        winner = active[0]
    else:
        # All remaining active candidates completed all m prompts, so lb == ub == exact_mean.
        winner = min(
            active,
            key=lambda cid: (
                (final_bounds[cid][0] if direction == "min" else -final_bounds[cid][0]),
                order_key[cid],
            ),
        )

    full_queries = len(cands) * total_m
    queries_saved = full_queries - queries_executed
    cand_records: dict[str, dict[str, Any]] = {}
    for cid in cands:
        lb, ub = final_bounds[cid]
        cand_records[str(cid)] = {
            "candidate_id": cid,
            "evaluated_prompts": int(evaluated[cid]),
            "lower_bound": float(lb),
            "upper_bound": float(ub),
            "exact_score": (float(lb) if evaluated[cid] == total_m else None),
            "eliminated_at_prompt": eliminated_at[cid],
            "eliminated_by": eliminated_by[cid],
        }

    return {
        "rule": CPE_BOUNDED_SELECTION_RULE,
        "reference": "arXiv:2612.40978",
        "winner": winner,
        "direction": direction,
        "bounds": [lo, hi],
        "prompt_set_hash": p_hash,
        "total_prompts": int(total_m),
        "n_candidates": len(cands),
        "queries_executed": int(queries_executed),
        "full_queries": int(full_queries),
        "queries_saved": int(queries_saved),
        "savings_ratio": round(queries_saved / max(full_queries, 1), 6),
        "certified_exact": True,
        "candidates": cand_records,
    }
