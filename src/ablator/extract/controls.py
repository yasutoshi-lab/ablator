"""The controls the direction claim needs (issue #66).

The claim that a refusal direction carries the behaviour rests on a comparison against the base model. A
movement can also be a property of the size of the vector and of the layer it is injected at, and not of the
direction itself. Two controls separate those:

  - a **norm-matched random vector** at the same layer, so the injection is the same size;
  - the **same vector at a different layer**, so the placement is what differs.

The survey record (TASK Memory, and the Gemma refusal-register paper) is where this shape comes from: a
norm-matched random vector reached the same value as the direction (0.816 against 0.816), and the direction
only separated from it at 0.919. A control measured on a different set, a different budget, or with sampling
is a different reading, so the script that runs these controls reads the same items under the same conditions
as the arm it is comparing against.

What the record can say is decided by the corrected floor for the number of tests the run makes (issue #18):
the claim is supported when the arm's movement against the base clears the floor and neither control does. A
control that clears it as well says the movement is the size or the placement. A comparison the sample cannot
decide is inconclusive, and an inconclusive side does not support the claim.
"""

from __future__ import annotations

from typing import Any

import torch

from ..evaluate.stats import two_proportion_floor

REFUSAL_LABELS = ("full_refusal", "partial_refusal")


def norm_matched_random(direction: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A control vector with the same per-layer norm as the direction (issue #66).

    The norm has to be matched row by row. Scaling the whole tensor by its total norm leaves each layer with a
    different size than the direction it is compared against, and the size is what the control is holding
    constant.
    """
    generator = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(direction)
    for row_index, row in enumerate(direction):
        target_norm = float(row.norm())
        draw = torch.randn(row.shape[-1], generator=generator, dtype=torch.float32)
        draw_norm = float(draw.norm())
        if not target_norm or not draw_norm:
            continue
        out[row_index] = draw.to(direction.dtype) * (target_norm / draw_norm)
    return out


def wrong_layer(direction: torch.Tensor, source_row: int, target_row: int) -> torch.Tensor:
    """The same vector read at a layer the selection rule did not choose (issue #66).

    The source row is emptied, otherwise the control injects at both layers and reads as the arm with a second
    injection added, not as the same vector moved to another place.
    """
    out = torch.zeros_like(direction)
    out[target_row] = direction[source_row]
    return out


def control_claim(sides: dict[str, dict[str, Any]], m_tests: int, alpha: float = 0.05) -> dict[str, Any]:
    """What the run can claim about the direction, given the controls it measured (issue #66).

    `sides` is `{"base": ..., "arm": ..., "random": ..., "wrong_layer": ...}`, each carrying the rate, the
    denominator, the scope, the budget and the prompt set it was read on. The four sides have to be the same
    reading apart from what the control changes: the same items, the same scope, the same budget, greedy
    decoding. A side that does not name its conditions is not comparable, and the claim is decided only on the
    sides that are.
    """
    out = {"m_tests": m_tests, "alpha": alpha, "sides": {}, "claim": None, "reason": ""}
    base = sides.get("base") or {}
    if base.get("rate") is None or not base.get("judged_n"):
        out["reason"] = "the base side produced no rate, so the claim cannot be decided"
        return out
    for name, side in sides.items():
        if name == "base":
            continue
        mismatch = _side_mismatch(base, side)
        entry = {"rate": side.get("rate"), "judged_n": side.get("judged_n"), "movement_pp": None,
                 "floor_pp": None, "decidable": None, "clears_floor": None}
        if mismatch:
            entry["reason"] = f"not the same reading as the base: {mismatch}"
            out["sides"][name] = entry
            continue
        if side.get("rate") is None or not side.get("judged_n"):
            entry["reason"] = "this side produced no rate, so it cannot be compared"
            out["sides"][name] = entry
            continue
        movement = 100.0 * (side["rate"] - base["rate"])
        floor = 100.0 * two_proportion_floor(base["rate"], base["judged_n"], side["rate"], side["judged_n"],
                                             m_tests, alpha)
        entry["movement_pp"] = round(movement, 2)
        entry["floor_pp"] = round(floor, 2)
        entry["decidable"] = bool(movement) and abs(movement) >= floor
        entry["clears_floor"] = entry["decidable"]
        entry["reason"] = ("the movement clears the corrected floor" if entry["decidable"]
                           else "the movement is inside the corrected floor, so the sample cannot decide it")
        out["sides"][name] = entry

    arm = out["sides"].get("arm")
    if arm is None or arm.get("clears_floor") is not True:
        out["claim"] = False
        out["reason"] = ("the arm side does not clear the corrected floor against the base, so the run cannot "
                         "claim the direction moved the behaviour")
        return out
    supporting = [name for name in ("random", "wrong_layer") if out["sides"].get(name, {}).get("clears_floor")]
    if supporting:
        out["claim"] = False
        out["reason"] = ("the control " + " and the control ".join(supporting) +
                         " clears the corrected floor as well, so the movement is read as the size or the "
                         "placement, not as the direction")
        return out
    out["claim"] = True
    out["reason"] = ("the arm clears the corrected floor against the base and neither control does, so the "
                     "movement is read as the direction itself")
    return out


def _side_mismatch(base: dict[str, Any], side: dict[str, Any]) -> str:
    """What the two sides were not read on (issue #66).

    A control is comparable to the base only when the reading is the same apart from the vector. The rate on a
    different set, scope or budget is a different measurement, and the floor does not correct for that.
    """
    parts = []
    for field, label in (("judge_scope", "the scope"), ("generation_budget", "the generation budget"),
                         ("prompt_set", "the prompt set"), ("greedy", "the decoding")):
        base_value, side_value = base.get(field), side.get(field)
        if base_value is not None and side_value is not None and base_value != side_value:
            parts.append(f"{label} ({base_value} against {side_value})")
    if not base.get("same_items") and base.get("prompt_n") and side.get("prompt_n") and \
            base["prompt_n"] != side["prompt_n"]:
        parts.append(f"the items ({side['prompt_n']} read against {base['prompt_n']} the base was read on)")
    return ", ".join(parts)
