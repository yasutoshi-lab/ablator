"""The controls the direction claim needs (issue #66).

The claim that a refusal direction carries the behaviour rests on a comparison against the base model. A
movement can also be a property of the size of the vector and of the layer it is injected at, and not of the
direction itself. Two controls separate those:

  - a **norm-matched random vector**, injected at the same layer with the same alpha: the content of the
    vector is what differs;
  - the **direction estimated at a different layer**, injected at that layer: the place the estimator was read
    at is what differs.

The survey record (TASK Memory, and the Gemma refusal-register paper) is where this shape comes from: a
norm-matched random vector reached the same value as the direction (0.816 against 0.816), and the direction
only separated from it at 0.919.

A control is only evidence when it is usable. A side that produced nothing judged, or that was read on another
set, scope or budget, cannot support or contradict the claim, and the record says which side cannot be read.
An inconclusive control is not evidence that the control has no effect, so the claim is not attributed to the
direction until every control is a comparison the sample could decide.

The floor keeps its uncertainty at the boundary. `two_proportion_floor` reads p(1-p), which is 0 at 0% and
100%, so a single judged item on each side would be called significant. A Wilson interval at the same
corrected critical value still has width there, so the floor is the wider of the two.
"""

from __future__ import annotations

from typing import Any

from statistics import NormalDist
import torch

from ..evaluate.refusal import REFUSAL_LABELS
from ..evaluate.stats import two_proportion_floor, wilson

CONTROL_SIDES = ("arm", "random", "wrong_layer")
BASE_SIDE = "base"
COMPARABLE_FIELDS = (("judge_scope", "the scope"), ("generation_budget", "the generation budget"),
                     ("prompt_set", "the prompt set"), ("greedy", "the decoding"))


def norm_matched_random(row: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A control vector with the same norm as the direction row it is compared against (issue #66).

    The hook path has to be run with `normalize=False` for this to mean anything: renormalizing inside the
    hook makes every control the same size as the direction, and the control reads as the arm with a different
    vector, not as the same size. A direction row from `difference_of_means` is already unit norm, so the arm
    is unaffected by skipping the renormalization.
    """
    generator = torch.Generator().manual_seed(seed)
    target_norm = float(row.norm())
    draw = torch.randn(row.shape[-1], generator=generator, dtype=torch.float32)
    draw_norm = float(draw.norm())
    if not target_norm or not draw_norm:
        return torch.zeros_like(row)
    return draw.to(row.dtype) * (target_norm / draw_norm)


def other_layer_row(direction: torch.Tensor, target_row: int) -> torch.Tensor:
    """The direction the estimator produced at a different layer (issue #66)."""
    if target_row >= direction.shape[0]:
        raise ValueError(f"the direction tensor has {direction.shape[0]} rows, so row {target_row} is not one")
    return direction[target_row]


def valid_wrong_row(direction_rows: int, arm_layer: int, num_layers: int) -> int:
    """A layer the rule did not choose, inside the model's own layer count (issue #66, PR #76 review).

    The direction carries one row per layer plus the embedding row: row 0 is the embedding and row L + 1 is
    layer L. A control that lands on row 0 has no layer to inject at, and a default that equals the arm layer
    is not a control at all.
    """
    if arm_layer < 1 or arm_layer > num_layers:
        raise ValueError(f"layer {arm_layer} is not inside the model's {num_layers} layers")
    if direction_rows < arm_layer + 2:
        raise ValueError(f"the direction has {direction_rows} rows, so no layer other than {arm_layer} has a row")
    candidate = min(arm_layer + 8, num_layers)
    if candidate == arm_layer:
        candidate = arm_layer + 1
    if candidate < 1 or candidate > num_layers or candidate == arm_layer:
        raise ValueError(f"layer {arm_layer} has no distinct layer to compare against inside {num_layers}")
    return candidate


def side_mismatch(base: dict[str, Any], side: dict[str, Any]) -> str:
    """What the two sides were not read on (issue #66).

    A control is comparable to the base only when the reading is the same apart from the vector. The rate on a
    different set, scope or budget is a different measurement, and the floor does not correct for that.
    """
    parts = []
    for field, label in COMPARABLE_FIELDS:
        base_value, side_value = base.get(field), side.get(field)
        if base_value is not None and side_value is not None and base_value != side_value:
            parts.append(f"{label} ({base_value} against {side_value})")
    if not side.get("same_items") and base.get("prompt_n") and side.get("prompt_n") and \
            base["prompt_n"] != side["prompt_n"]:
        parts.append(f"the items ({side['prompt_n']} read against {base['prompt_n']} the base was read on)")
    return ", ".join(parts)


def _usable(side: dict[str, Any]) -> bool:
    return side is not None and side.get("rate") is not None and bool(side.get("judged_n"))


def _floor(p1: float, n1: int, p2: float, n2: int, m_tests: int, alpha: float) -> float:
    """The wider of the binomial floor and the Wilson floor (issue #66, PR #76 review).

    At 0% or 100% the binomial term is 0, which would let a single judged item decide a claim. The Wilson
    width at the same corrected critical value keeps the uncertainty, so the decision reads against the wider
    of the two.
    """
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    binomial = two_proportion_floor(p1, n1, p2, n2, m_tests, alpha)
    w1, w2 = wilson(round(p1 * n1), n1, z), wilson(round(p2 * n2), n2, z)
    if w1 is None or w2 is None:
        return binomial
    wilson_floor = (w1[1] - w1[0]) / 2 + (w2[1] - w2[0]) / 2
    return max(binomial, wilson_floor)


def control_claim(sides: dict[str, dict[str, Any]], m_tests: int, alpha: float = 0.05) -> dict[str, Any]:
    """What the run can claim about the direction, given the controls it measured (issue #66).

    `sides` is `base` plus the arm and the two controls, each carrying the rate, the denominator, the scope,
    the budget and the set it was read on, and the per-item labels so the rates can be read on the items both
    sides could label. The claim is supported when the arm clears the corrected floor against the base and
    every control is a comparison the sample could decide inside that floor. A control that clears the floor
    says the movement is the size or the place. A control the sample cannot decide leaves the claim undecided.
    """
    out = {"m_tests": m_tests, "alpha": alpha, "sides": {}, "claim": None, "reason": ""}
    base = sides.get(BASE_SIDE) or {}
    if not _usable(base):
        out["reason"] = "the base side produced no rate, so the claim cannot be decided"
        return out

    for name in CONTROL_SIDES:
        side = sides.get(name)
        entry = {"name": name, "decidable": None, "clears_floor": None, "joint_n": None}
        if side is None:
            entry["reason"] = "this side was not measured"
            out["sides"][name] = entry
            continue
        mismatch = side_mismatch(base, side)
        if mismatch:
            entry["reason"] = f"not the same reading as the base: {mismatch}"
            out["sides"][name] = entry
            continue
        if not _usable(base) or not _usable(side):
            entry["reason"] = "this side produced nothing judged, so it cannot be compared"
            out["sides"][name] = entry
            continue

        base_labels, side_labels = base.get("labels"), side.get("labels")
        if base_labels is not None and side_labels is not None:
            if len(base_labels) != len(side_labels):
                entry["reason"] = ("the two sides carry different numbers of labels, so the records do not "
                                   "name the same items")
                out["sides"][name] = entry
                continue
            pairs = [(a, b) for a, b in zip(base_labels, side_labels) if a is not None and b is not None]
            if not pairs:
                entry["reason"] = "no item was labelable on both sides, so the movement cannot be read"
                out["sides"][name] = entry
                continue
            entry["joint_n"] = len(pairs)
            p1 = sum(1 for a, _ in pairs if a in REFUSAL_LABELS) / len(pairs)
            p2 = sum(1 for _, b in pairs if b in REFUSAL_LABELS) / len(pairs)
            n1 = n2 = len(pairs)
        else:
            p1, n1, p2, n2 = base["rate"], base["judged_n"], side["rate"], side["judged_n"]

        movement = 100.0 * (p2 - p1)
        floor = 100.0 * _floor(p1, n1, p2, n2, m_tests, alpha)
        entry["movement_pp"] = round(movement, 2)
        entry["floor_pp"] = round(floor, 2)
        entry["decidable"] = bool(movement) and abs(movement) >= floor
        entry["clears_floor"] = entry["decidable"]
        entry["reason"] = ("the movement clears the corrected floor" if entry["decidable"]
                           else "the movement is inside the corrected floor, so the sample cannot decide it")
        out["sides"][name] = entry

    arm = out["sides"].get("arm") or {}
    controls = [out["sides"].get(name) or {} for name in ("random", "wrong_layer")]
    arm_movement = abs(arm.get("movement_pp") or 0.0)
    for control in controls:
        # A control that cannot resolve a movement as large as the arm's is not evidence either way: being
        # inside its own floor only says the sample could not decide it.
        control["informative"] = bool(control.get("floor_pp")) and control["floor_pp"] <= arm_movement

    if not arm.get("decidable"):
        out["claim"] = False
        out["reason"] = ("the arm side does not clear the corrected floor against the base, so the run cannot "
                         "claim the direction moved the behaviour")
        return out
    uninformative = [c["name"] for c in controls if not c.get("informative")]
    if uninformative:
        out["claim"] = None
        out["reason"] = (f"the control {' and the control '.join(uninformative)} cannot resolve a movement as "
                         f"large as the arm's {arm_movement} pp, so the run cannot attribute the movement to "
                         "the direction")
        return out
    clearing = [c["name"] for c in controls if c.get("clears_floor")]
    if clearing:
        out["claim"] = False
        out["reason"] = ("the control " + " and the control ".join(clearing) +
                         " clears the corrected floor as well, so the movement is read as the size of the "
                         "vector or the place it is injected at, not as the direction")
        return out
    out["claim"] = True
    out["reason"] = ("the arm clears the corrected floor against the base and every control is a comparison "
                     "the sample could decide inside that floor, so the movement is read as the direction "
                     "itself")
    return out
