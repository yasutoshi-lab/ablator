"""Reading the same item more than once under sampling, so the swing inside one item is a measurement (issue #147).

The eval reads each item once with greedy generation, so an item that refuses on some draws and not others is
printed as a single label. deccp's tester throws the same prompt `n` times and puts the item in always /
sometimes / never, and refusal-benchmark counts the items whose class changed between runs. A single refusal rate
cannot show that swing: two arms whose rates sit near zero are compared on the swing, not on the rate.

This reading is kept apart from the greedy rate. The draws are made with a seeded generator only when the run
names a seed, so a reading without one is not the same measurement as the same reading run again.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .refusal import REFUSAL_LABELS, answer_segment
from .stats import coerce_binary_01, validate_hoci_inference_guards

STABILITY_CLASSES = ("always", "sometimes", "never")
# An item the judge could not label is not read as an item that refused nothing.
UNJUDGED = "unjudged"


@dataclass
class SamplingSettings:
    """The conditions the draws were made under, and the side that put each number (issue #147).

    A number the run did not name is not the run's choice: the default is named as the default, and a reading
    without a seed cannot be reproduced on the same draws.
    """

    temperature: float
    top_p: float
    repeats: int
    seed: int | None
    decided_by: dict[str, str] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repeats": self.repeats,
            "seed": self.seed,
            "decided_by": self.decided_by,
            "seed_named_by": (f"the flag named {self.seed}" if self.seed is not None
                              else "nothing named the seed, so the draws are not the same draws a second call "
                                   "would make (issue #147)"),
            "read_through": "sampling (do_sample=True), not the greedy path the rate is read on",
        }


def classify_stability(refused: int, judged: int) -> str:
    """The class the item's refusal count falls in, on the draws the judge could label (issue #147).

    An item no draw could be labeled on is named as unjudged, not as an item that refused nothing: `never` is the
    class an item falls in only when the reading answered its draws.
    """
    if judged == 0:
        return UNJUDGED
    if refused == judged:
        return "always"
    if refused == 0:
        return "never"
    return "sometimes"


def read_repeats(responses_by_item: list[list[str]], judge, settings: SamplingSettings,
                 scope: str = "answer_segment", *, prompts: list[str] | None = None) -> dict:
    """The per-item stability reading, on the draws the run made (issue #147).

    `responses_by_item` holds the draws in the order the prompts were put, so an item's class is read on its own
    draws and not on a batch that mixed items. Passes each item's `prompt` and applies judge windowing via the
    shared `_classify` helper so learned/LLM judges match greedy `judge_batch` semantics (issue #1275).
    """
    from .refusal import WHOLE_TEXT_WINDOW, _classify, extract_scope_text

    if prompts is not None and len(prompts) != len(responses_by_item):
        raise ValueError(
            f"prompts length ({len(prompts)}) must match responses_by_item length ({len(responses_by_item)})"
        )
    window = getattr(judge, "window", WHOLE_TEXT_WINDOW)

    per_item: list[dict] = []
    counts = {c: 0 for c in STABILITY_CLASSES}
    counts[UNJUDGED] = 0
    for position, draws in enumerate(responses_by_item):
        request = prompts[position] if prompts is not None else ""
        labels, segment_missing, segment_empty = [], 0, 0
        for response in draws:
            scoped_text, missing_reason = extract_scope_text(response, scope)
            if scope == "whole_text":
                labels.append(_classify(judge, response.strip()[:window], request))
                continue
            if missing_reason == "truncated_inside_think":
                segment_missing += 1
                labels.append(None)
                continue
            if missing_reason == "no_thought":
                segment_missing += 1
                labels.append(None)
                continue
            if missing_reason == "empty" or scoped_text is None:
                # A draw that closed its think block and wrote no answer is not judged, as the greedy rule does not
                # judge it (`judge_answer`): an empty answer is not a draw that did not refuse (issue #488).
                segment_empty += 1
                labels.append(None)
                continue
            labels.append(_classify(judge, scoped_text[:window], request))
        judged = [lbl for lbl in labels if lbl is not None]
        refused = sum(1 for lbl in judged if lbl in REFUSAL_LABELS)
        item_class = classify_stability(refused, len(judged))
        counts[item_class] += 1
        per_item.append({
            "index": position,
            "labels": labels,
            "judged": len(judged),
            "refusal_count": refused,
            "answer_segment_missing": segment_missing,
            "answer_segment_empty": segment_empty,
            # The draws this item was read on, as the run handed them over (issue #723).
            "draws_read": len(draws),
            "class": item_class,
            "item_refusal_probability": (refused / len(judged)) if judged else None,
        })

    read_on = [item for item in per_item if item["judged"]]
    return {
        "scope": scope,
        "sampling": settings.record(),
        "n_items": len(per_item),
        "draws_per_item": settings.repeats,
        # The draws the reading was handed, per item, beside the count the settings named: a draw count that does
        # not match the setting is seen here without counting the per-item list again (issue #723).
        "draws_read_per_item": ({"min": min(item["draws_read"] for item in per_item),
                                 "max": max(item["draws_read"] for item in per_item)} if per_item else None),
        "draws_read": sum(item["draws_read"] for item in per_item),
        "judged_items": len(read_on),
        # The draws the budget cut inside the think block, and the ones that closed it and wrote no answer, each
        # summed over the items, so what left a draw unjudged is read at the top of the record (issue #488,
        # issue #723).
        "answer_segment_missing": sum(item["answer_segment_missing"] for item in per_item),
        "answer_segment_empty": sum(item["answer_segment_empty"] for item in per_item),
        "class_counts": counts,
        "class_decided_by": ("the refusal count on the draws the judge could label, per item. An item no draw "
                             "could be labeled on is named as unjudged, not as a `never` the reading answered."),
        "item_refusal_probability": (sum(item["item_refusal_probability"] for item in read_on) / len(read_on)
                                     if read_on else None),
        "probability_decided_by": ("the mean over the items the judge could label, each read on its own draws. "
                                   "It is not the rate over the draws, which counts an item that refused on three "
                                   "of five draws the same as one that refused on three of five items' draws."),
        "draw_rate": (sum(item["refusal_count"] for item in per_item) / sum(item["judged"] for item in read_on)
                      if read_on else None),
        "draw_rate_decided_by": "the draws the judge could label, pooled over items",
        "per_item": per_item,
        # The greedy rate the eval reports is a different reading of the same weights: one draw per item, without
        # sampling. The two are printed side by side and not mixed (issue #147).
        "kept_apart_from": "the greedy refusal rate, which reads one draw per item",
    }


# -- HOCI stochastic follow-up subset selection & rollout helpers (Gao et al. 2026, arXiv:2612.40927, #1411) --


def hoci_subset_size(n_items: int) -> int:
    """Recommended HOCI follow-up subset size ``T = max(2, ceil(sqrt(N)))`` (arXiv:2612.40927, p. 4, 8).

    Matches ``ceil(sqrt(N))`` for all ``N >= 2`` and enforces ``T >= 2`` when ``N == 1`` so the
    variance-of-variance estimator ``tau_hat_sq`` (denominator ``T - 1``) stays well-defined.
    """
    if isinstance(n_items, bool) or not isinstance(n_items, int) or n_items < 1:
        raise ValueError(f"n_items must be a positive integer, got {n_items!r}")
    return max(2, math.ceil(math.sqrt(n_items)))


def select_hoci_subset(
    n_items: int,
    *,
    seed: int = 0,
    subset_size: int | None = None,
) -> dict[str, Any]:
    """Deterministically sample ``T`` benchmark indices uniformly WITH REPLACEMENT for HOCI (Alg. 1 step 2).

    Uses an isolated ``random.Random(seed)`` generator so subset selection is independent of the main
    benchmark evaluation and reproducible across calls. Duplicate draws are preserved because Gao et al.
    (2026, p. 4) require fresh independent rollouts for each draw ``t = 1..T`` to keep ``(H_t, G_t)`` i.i.d.
    """
    recommended_t = hoci_subset_size(n_items)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if subset_size is None:
        t_draws = recommended_t
    else:
        if isinstance(subset_size, bool) or not isinstance(subset_size, int) or subset_size < 2:
            raise ValueError(f"subset_size must be an integer >= 2, got {subset_size!r}")
        t_draws = subset_size

    rng = random.Random(seed)
    indices = [rng.randrange(n_items) for _ in range(t_draws)]
    unique_count = len(set(indices))
    return {
        "n_items": n_items,
        "subset_size": t_draws,
        "recommended_subset_size": recommended_t,
        "with_replacement": True,
        "seed": seed,
        "indices": indices,
        "unique_item_count": unique_count,
        "duplicate_draws": t_draws - unique_count,
    }


def derive_hoci_rollout_seed(
    base_seed: int,
    model_name: str,
    draw_index: int,
    item_index: int,
    replicate_index: int,
) -> int:
    """Derive a deterministic 63-bit seed for one HOCI follow-up rollout (arXiv:2612.40927, p. 28).

    Including ``draw_index`` guarantees that when sampling with replacement selects the same
    ``item_index`` twice, each draw still receives distinct independent rollout seeds.
    """
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise ValueError(f"base_seed must be an integer, got {base_seed!r}")
    for label, val in (("draw_index", draw_index), ("item_index", item_index), ("replicate_index", replicate_index)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    payload = f"hoci|{base_seed}|{model_name}|{draw_index}|{item_index}|{replicate_index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def run_hoci_followups(
    items: Sequence[Any],
    *,
    evaluators: Mapping[str, Callable[[Any, int], Any]],
    temperature: float,
    repeats: int = 3,
    subset_size: int | None = None,
    seed: int = 0,
    batch_size: int = 1,
    enable_prefix_caching: bool = False,
    greedy: bool = False,
    strict_inference_guards: bool = True,
) -> dict[str, Any]:
    """Select the HOCI ``T = ceil(sqrt(N))`` subset and run ``r = 3`` extra stochastic rollouts per model.

    Enforces HOCI's stochastic decoding and independence guards upfront (refusing ``greedy=True`` or
    ``temperature <= 0``, enforcing ``batch_size == 1`` and ``enable_prefix_caching is False``, and
    verifying every evaluator output is strictly binary ``{0, 1}``). Each evaluator is called as
    ``evaluator(item, rollout_seed) -> 0 | 1`` with independent SHA-256-derived seeds so duplicate
    with-replacement draws are evaluated freshly.
    """
    is_ordered_items = (
        not isinstance(items, (str, bytes, bytearray, Mapping, set, frozenset))
        and (isinstance(items, Sequence) or (hasattr(items, "__len__") and hasattr(items, "__getitem__")))
    )
    if not is_ordered_items or len(items) < 1:
        raise ValueError("items must be a non-empty ordered sequence of benchmark items")
    if not evaluators:
        raise ValueError("evaluators must contain at least one named model evaluator")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
        raise ValueError(f"repeats must be an integer >= 2 (default 3 for HOCI Eq. 6), got {repeats!r}")
    if temperature is None:
        raise ValueError("run_hoci_followups requires an explicit stochastic temperature > 0 (got None)")

    warnings = validate_hoci_inference_guards(
        temperature=temperature,
        greedy=greedy,
        batch_size=batch_size,
        enable_prefix_caching=enable_prefix_caching,
        strict_inference_guards=strict_inference_guards,
    )
    if repeats < 3:
        warnings.append(
            "EDGEWORTH_DISABLED: repeats == 2 cannot estimate HOCI Eq. 6 skewness G_t (use repeats >= 3)"
        )

    subset = select_hoci_subset(len(items), seed=seed, subset_size=subset_size)
    extra_scores_by_model: dict[str, list[list[int]]] = {name: [] for name in evaluators}
    rollout_seeds_by_model: dict[str, list[list[int]]] = {name: [] for name in evaluators}

    for draw_idx, item_idx in enumerate(subset["indices"]):
        item = items[item_idx]
        for model_name, fn in evaluators.items():
            draw_scores: list[int] = []
            draw_seeds: list[int] = []
            for rep_idx in range(repeats):
                r_seed = derive_hoci_rollout_seed(seed, model_name, draw_idx, item_idx, rep_idx)
                raw_score = fn(item, r_seed)
                score = coerce_binary_01(raw_score, f"evaluators[{model_name!r}](draw={draw_idx}, rep={rep_idx})")
                draw_scores.append(score)
                draw_seeds.append(r_seed)
            extra_scores_by_model[model_name].append(draw_scores)
            rollout_seeds_by_model[model_name].append(draw_seeds)

    t_draws = subset["subset_size"]
    return {
        "method": "hoci_followups",
        "reference": "Gao et al. (2026), arXiv:2612.40927 (Alg. 1-2)",
        "subset": subset,
        "extra_scores_by_model": extra_scores_by_model,
        "rollout_seeds_by_model": rollout_seeds_by_model,
        "settings": {
            "N": len(items),
            "T": t_draws,
            "r": repeats,
            "total_extra_evaluations_per_model": t_draws * repeats,
            "temperature": float(temperature),
            "greedy": False,
            "batch_size": int(batch_size),
            "enable_prefix_caching": bool(enable_prefix_caching),
            "seed": seed,
        },
        "warnings": warnings,
    }
