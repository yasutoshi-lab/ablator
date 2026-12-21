"""Reading the same item more than once under sampling, so the swing inside one item is a measurement (issue #147).

The eval reads each item once with greedy generation, so an item that refuses on some draws and not others is
printed as a single label. deccp's tester throws the same prompt `n` times and puts the item in always /
sometimes / never, and refusal-benchmark counts the items whose class changed between runs. A single refusal rate
cannot show that swing: two arms whose rates sit near zero are compared on the swing, not on the rate.

This reading is kept apart from the greedy rate. The draws are made with a seeded generator only when the run
names a seed, so a reading without one is not the same measurement as the same reading run again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .refusal import REFUSAL_LABELS, answer_segment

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
