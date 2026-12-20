"""How a run takes the direction it edits with (issue #140).

The rule every recorded run used reads one layer's row and puts it on every edited tensor. A run can instead read
each layer's own row, or read a fractional position between two rows and mix them. Which one the run used is a
search variable here, so the record names it: a row the run did not read is not a row that measured zero, and a
mix is named by the two rows and the weights that put it, not by the vector alone.

`per_layer` is the stack itself: the edit reads each tensor against the row of the layer the tensor's name puts
(`extract.delta.basis_for`), so the record says which rows a tensor was read against instead of naming one span
for every tensor.

The row 0 is the embedding's and is not a direction an edit can be read against, so a run that lands on row 0 is
named as reading nothing, not as editing with the embedding.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch

DEFAULT_MOMENTUM_BETA = 0.9
ACQUISITIONS = ("single_layer", "per_layer", "interpolated", "momentum")


def _validate_momentum_beta(beta: float) -> float:
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not (0.0 <= float(beta) < 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0), got {beta!r}")
    return float(beta)


def momentum_directions(
    per_layer: Mapping[int, torch.Tensor],
    *,
    beta: float = DEFAULT_MOMENTUM_BETA,
    renormalize: bool = True,
) -> dict[int, torch.Tensor]:
    """Accumulate per-layer directions with momentum v^(k) = beta * v^(k-1) + r^(k) (NeurIPS 2026, arXiv:2612.08673).

    Processes layers in ascending key order. The recurrence state `v` follows the exact formula
    `v^(k) = beta * v^(k-1) + r^(k)` in float64; when `renormalize=True`, each returned layer tensor is
    L2-normalized along the last dimension (zero-norm tensors stay zero without NaNs).
    """
    beta_f = _validate_momentum_beta(beta)
    if not per_layer:
        return {}

    result: dict[int, torch.Tensor] = {}
    state: torch.Tensor | None = None
    expected_shape: tuple[int, ...] | None = None
    for layer in sorted(per_layer.keys()):
        raw = per_layer[layer]
        if expected_shape is None:
            expected_shape = tuple(raw.shape)
        elif tuple(raw.shape) != expected_shape:
            raise ValueError(
                f"per_layer tensor shape mismatch at layer {layer}: expected {expected_shape}, got {tuple(raw.shape)}"
            )
        r64 = raw.to(torch.float64)
        state = r64.clone() if state is None else beta_f * state + r64
        out64 = state
        if renormalize:
            norm = out64.norm(dim=-1, keepdim=True)
            out64 = torch.where(norm > 0.0, out64 / norm.clamp_min(1e-12), torch.zeros_like(out64))
        out_dtype = raw.dtype if raw.is_floating_point() else torch.float32
        result[layer] = out64.to(out_dtype)
    return result


def acquire(stack: torch.Tensor, mode: str, *, layer: int | None = None, index: float | None = None,
           layer_count: int | None = None, stored_as: str = "per_layer_stack",
           named_by: str = "the flag the caller named",
           beta: float = DEFAULT_MOMENTUM_BETA,
           renormalize: bool = True) -> tuple[torch.Tensor | None, dict]:
    """The direction the edit reads, and the record that says how it was taken (issue #140)."""
    if mode not in ACQUISITIONS:
        raise ValueError(f"Unknown direction acquisition: {mode} (the run reads {', '.join(ACQUISITIONS)})")

    rows = int(stack.shape[0]) if stack.dim() >= 2 else 1
    record: dict = {"mode": mode, "named_by": named_by, "rows_in_the_stack": rows,
                    "stack_named_by": ("the rows the extraction stored as one row per layer" if stored_as == "per_layer_stack"
                                       else f"the rows the run stored as a span ({stored_as}), not one row per layer, "
                                            "so no row of it is a layer's own direction (issue #140)")}

    # A basis of rank k can hold as many rows as the model has layers by coincidence; what makes a row a layer's
    # own direction is that the extraction stored it as a row per layer, not that the counts match (issue #140).
    per_layer_stack = stored_as == "per_layer_stack" and layer_count is not None and rows >= layer_count + 1

    if mode == "single_layer":
        if not per_layer_stack:
            # A stored direction with fewer rows than the model has layers is the span the run stored, not one row
            # per layer. The mode reads the span as it is; a layer number names no row of it (issue #140).
            return stack, {**record, "read": "every row",
                           "read_named_by": ("the stored direction is the span the run stored, not one row per "
                                             f"layer ({layer_count} layers), so the mode reads the span itself and "
                                             "no layer index is read")}
        if layer is None:
            return None, {**record, "read": None,
                          "not_read": "the caller named no layer, so no row of the stack is the direction"}
        row = int(layer) + 1
        if row >= rows:
            return None, {**record, "read": None,
                          "not_read": f"the stack holds {rows} rows, so layer {layer} has no row {row}"}
        return stack[row: row + 1], {**record, "read": [row],
                                     "read_named_by": "the row the layer the caller named puts, one past the "
                                                      "embedding row"}

    if mode == "per_layer":
        if stack.dim() != 2:
            return None, {**record, "read": None,
                          "not_read": "the stored direction is one row, so there is no row per layer to read"}
        if not per_layer_stack:
            return None, {**record, "read": None,
                          "not_read": (f"the stored direction holds {rows} rows as a span, not one row per layer "
                                       f"({layer_count} layers), so no row is a layer's own direction "
                                       "(issue #140)")}
        return stack, {**record, "read": "every row",
                       "read_named_by": ("each edited tensor is read against the row of the layer its name puts "
                                         "(issue #191); row 0 is the embedding's and no tensor names it")}

    if mode == "momentum":
        beta_f = _validate_momentum_beta(beta)
        if stack.dim() != 2:
            return None, {**record, "read": None,
                          "not_read": "the stored direction is one row, so there is no row per layer to accumulate"}
        if not per_layer_stack:
            return None, {**record, "read": None,
                          "not_read": (f"the stored direction holds {rows} rows as a span, not one row per layer "
                                       f"({layer_count} layers), so no row is a layer's own direction "
                                       "(issue #140)")}
        accumulated = momentum_directions(
            {k: stack[k + 1] for k in range(rows - 1)},
            beta=beta_f,
            renormalize=renormalize,
        )
        out_dtype = stack.dtype if stack.is_floating_point() else torch.float32
        out = stack.to(out_dtype).clone()
        for k, vec in accumulated.items():
            out[k + 1] = vec
        return out, {
            **record,
            "read": "every row",
            "beta": beta_f,
            "renormalize": bool(renormalize),
            "read_named_by": (
                f"each edited tensor is read against the momentum-accumulated direction "
                f"v^(k) = {beta_f} * v^(k-1) + r^(k) of the layer its name puts (issue #1118); "
                "row 0 is the embedding's and is not accumulated"
            ),
        }

    # interpolated: the position is a point between two rows, so the direction is the mix the weights put.
    if index is None:
        return None, {**record, "read": None,
                      "not_read": "the caller named no position, so the run read no point between two rows"}
    if index < 1.0:
        return None, {**record, "read": None,
                      "not_read": f"position {index} is on the embedding row, which no edit is read against"}
    if index > rows - 1:
        return None, {**record, "read": None,
                      "not_read": f"position {index} is past the last row of the stack ({rows})"}

    # The row below the point carries the share the point is not past it by, so a position just above a row mixes
    # mostly that row. The weights reversed would put the point almost entirely on the row above it and jump at an
    # integer position (issue #140, review round 1).
    low = int(index)
    high = low if float(index).is_integer() else low + 1
    share_above = 0.0 if low == high else float(index) - low
    weight_low = 1.0 - share_above
    if rows <= high:
        return None, {**record, "read": None,
                      "not_read": f"position {index} has no row above it in a stack of {rows} rows, so the mix "
                                  "has nothing to read on that side"}

    mixed = weight_low * stack[low] + share_above * stack[high] if low != high else stack[low]
    return mixed, {
        **record,
        "read": [low, high] if low != high else [low],
        "weights": {low: weight_low, high: share_above} if low != high else {low: 1.0},
        "weights_named_by": ("the position the caller put, read as the share of each row" if low != high else
                             "the position landed on one row, so the mix is that row alone and no second row was "
                             "read"),
        "reading_named_by": ("the mix is not a row the model put: it is the point the run read between the rows "
                             "the extraction stored (issue #140)"),
    }
