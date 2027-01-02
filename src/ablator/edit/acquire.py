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

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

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
    if not torch.isfinite(stack).all():
        raise ValueError(f"direction stack contains non-finite values (mode={mode!r})")

    rows = int(stack.shape[0]) if stack.dim() >= 2 else 1
    record: dict = {"mode": mode, "named_by": named_by, "rows_in_the_stack": rows,
                    "stack_named_by": ("the rows the extraction stored as one row per layer" if stored_as == "per_layer_stack"
                                       else f"the rows the run stored as a span ({stored_as}), not one row per layer, "
                                            "so no row of it is a layer's own direction (issue #140)")}

    # A basis of rank k can hold as many rows as the model has layers by coincidence; what makes a row a layer's
    # own direction is that the extraction stored it as a row per layer, not that the counts match (issue #140).
    per_layer_stack = (
        stack.dim() == 2
        and stored_as == "per_layer_stack"
        and layer_count is not None
        and not isinstance(layer_count, bool)
        and int(layer_count) > 0
        and rows >= int(layer_count) + 1
    )

    if mode == "single_layer":
        if layer is not None:
            if isinstance(layer, bool) or not isinstance(layer, int):
                raise ValueError(f"layer must be a non-negative integer, got {layer!r}")
            if int(layer) < 0:
                raise ValueError(
                    f"layer must be >= 0 (row >= 1; row 0 is the embedding row), got layer={layer!r}"
                )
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
        if row < 1:
            raise ValueError(
                f"layer must be >= 0 (row >= 1; row 0 is the embedding row), got layer={layer!r}"
            )
        if row >= rows:
            return None, {**record, "read": None,
                          "not_read": f"the stack holds {rows} rows, so layer {layer} has no row {row}"}
        selected = stack[row: row + 1]
        if not torch.isfinite(selected).all():
            raise ValueError(f"selected direction row {row} (layer {layer}) contains non-finite values")
        return selected, {**record, "read": [row],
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
        if not torch.isfinite(out).all():
            raise ValueError("momentum-accumulated direction stack contains non-finite values")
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
    if index is not None and (
        isinstance(index, bool) or not isinstance(index, (int, float)) or not math.isfinite(float(index))
    ):
        raise ValueError(f"interpolated index must be a finite number, got {index!r}")
    if stack.dim() != 2:
        return None, {
            **record,
            "read": None,
            "not_read": (
                f"interpolated direction acquisition requires a 2D per_layer_stack tensor, got {stack.dim()}D "
                f"shape {tuple(stack.shape)}"
            ),
        }
    if not per_layer_stack:
        kind_desc = (
            f"as a span ({stored_as})"
            if stored_as != "per_layer_stack"
            else "without a full per_layer_stack layout"
        )
        return None, {
            **record,
            "read": None,
            "not_read": (
                f"the stored direction holds {rows} rows {kind_desc}, not a per_layer_stack of "
                f"{layer_count} layers, so interpolated cannot mix layer rows (issue #140)"
            ),
        }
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
    if not torch.isfinite(mixed).all():
        raise ValueError(f"interpolated direction at position {index} contains non-finite values")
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


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _strict_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _parse_row_key(key: Any) -> int | None:
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return int(key)
    if isinstance(key, str) and key.isascii() and key.isdigit():
        parsed = int(key)
        if str(parsed) == key:
            return parsed
    return None


def acquisition_needs_replay(edit_cfg: Mapping[str, Any] | None) -> bool:
    """Return True when `edit_cfg` records a non-identity `direction_acquisition` (issue #1497).

    Legacy manifests without `direction_acquisition`, the default fallback record written when
    `--direction-mode` was omitted (`{"mode": "single_layer", ...}` with no `read` key), and
    no-op `single_layer` acquisitions on non-stack directions (`read == "every row"`) return False.
    Any row-selecting, interpolating, per-layer, momentum, failed (`read: None` / `not_read`),
    unknown, or malformed `direction_acquisition` record returns True so callers fail closed
    unless acquisition replay explicitly succeeds.
    """
    if not isinstance(edit_cfg, Mapping):
        return False
    acq = edit_cfg.get("direction_acquisition")
    if acq is None:
        return False
    if not isinstance(acq, Mapping):
        return True
    if not acq:
        return False
    if "not_read" in acq:
        return True
    mode = acq.get("mode")
    if mode is None and "acquisition" in acq:
        mode = acq.get("acquisition")
    has_read = "read" in acq
    read = acq.get("read")
    has_weights = acq.get("weights") is not None

    if mode == "single_layer":
        if has_weights:
            return True
        if not has_read:
            return False
        return read != "every row"

    if mode in (None, "stored", "identity", "none"):
        if has_weights:
            return True
        return bool(has_read and read != "every row")

    return True


def replay_direction_acquisition(
    direction: torch.Tensor,
    edit_cfg: Mapping[str, Any] | None,
    *,
    allow_per_layer: bool = False,
    from_effective_file: bool = False,
    effective_acquisition_applied: bool | None = None,
) -> tuple[torch.Tensor, bool, str | None]:
    """Reconstruct the effective direction tensor recorded in `edit_cfg["direction_acquisition"]` (issue #1497).

    Returns `(acquired_direction, ok, error_reason)`.
    Fails closed (`ok=False`) on unknown, malformed, out-of-range, row-0 (embedding row), or
    unsupported (e.g. `per_layer` / `momentum` when `allow_per_layer=False`) acquisition records.
    When `from_effective_file=True` (loaded from `edit/effective_direction.safetensors`), avoids
    double-applying acquisition onto a tensor that `cmd_edit` already persisted post-acquisition.
    """
    if not acquisition_needs_replay(edit_cfg):
        return direction, True, None

    acq = edit_cfg.get("direction_acquisition") if isinstance(edit_cfg, Mapping) else None
    if not isinstance(acq, Mapping):
        return direction, False, f"malformed direction_acquisition: expected mapping, got {type(acq).__name__}"
    if "not_read" in acq:
        return direction, False, f"direction_acquisition recorded not_read: {acq.get('not_read')}"

    mode = acq.get("mode")
    if mode is None and "acquisition" in acq:
        mode = acq.get("acquisition")
    if not isinstance(mode, str) or not mode:
        return direction, False, f"malformed direction_acquisition.mode: {mode!r}"

    raw_stack_rows = acq.get("rows_in_the_stack")
    stack_rows: int | None = None
    if raw_stack_rows is not None:
        stack_rows = _strict_int(raw_stack_rows)
        if stack_rows is None or stack_rows < 1:
            return direction, False, f"malformed direction_acquisition.rows_in_the_stack: {raw_stack_rows!r}"

    if mode == "single_layer":
        if acq.get("weights") is not None:
            return direction, False, "malformed single_layer direction_acquisition: unexpected weights field"
        read_spec = acq.get("read")
        if not isinstance(read_spec, (list, tuple)) or len(read_spec) != 1:
            return direction, False, f"malformed single_layer direction_acquisition.read: {read_spec!r}"
        row = _strict_int(read_spec[0])
        if row is None or row < 1:
            return (
                direction,
                False,
                (
                    f"invalid single_layer direction_acquisition.read={read_spec!r}: row must be >= 1 "
                    "(row 0 is the embedding row)"
                ),
            )
        if stack_rows is not None and row >= stack_rows:
            return (
                direction,
                False,
                (
                    f"single_layer direction_acquisition.read={read_spec!r} out of bounds for "
                    f"rows_in_the_stack={stack_rows}"
                ),
            )
        if from_effective_file and effective_acquisition_applied is True:
            if direction.dim() != 2 or int(direction.shape[0]) != 1:
                return (
                    direction,
                    False,
                    (
                        "effective_direction_file marked acquisition_applied=true for single_layer, "
                        f"expected shape (1, H), got {tuple(direction.shape)}"
                    ),
                )
            return direction, True, None
        if (
            from_effective_file
            and effective_acquisition_applied is None
            and direction.dim() == 2
            and int(direction.shape[0]) == 1
            and (stack_rows is None or stack_rows > 1)
        ):
            # Legacy pre-#1497 orthogonalized effective_direction.safetensors saved post-acquisition.
            return direction, True, None
        if direction.dim() != 2:
            return (
                direction,
                False,
                f"single_layer direction_acquisition requires a 2D stack tensor, got shape {tuple(direction.shape)}",
            )
        if stack_rows is not None and int(direction.shape[0]) != stack_rows:
            return (
                direction,
                False,
                (
                    f"stored direction has {int(direction.shape[0])} rows, but direction_acquisition recorded "
                    f"rows_in_the_stack={stack_rows}"
                ),
            )
        if row >= int(direction.shape[0]):
            return (
                direction,
                False,
                (
                    f"single_layer direction_acquisition.read={read_spec!r} out of range for tensor with "
                    f"{int(direction.shape[0])} rows"
                ),
            )
        return direction[row : row + 1], True, None

    if mode == "interpolated":
        read_spec = acq.get("read")
        if not isinstance(read_spec, (list, tuple)) or len(read_spec) not in (1, 2):
            return direction, False, f"malformed interpolated direction_acquisition.read: {read_spec!r}"
        read_rows: list[int] = []
        for item in read_spec:
            r = _strict_int(item)
            if r is None or r < 1:
                return (
                    direction,
                    False,
                    (
                        f"invalid interpolated direction_acquisition.read={read_spec!r}: every row must be >= 1 "
                        "(row 0 is the embedding row)"
                    ),
                )
            read_rows.append(r)
        if len(set(read_rows)) != len(read_rows):
            return (
                direction,
                False,
                f"malformed interpolated direction_acquisition.read={read_spec!r}: duplicate row indices",
            )
        if stack_rows is not None and any(r >= stack_rows for r in read_rows):
            return (
                direction,
                False,
                (
                    f"interpolated direction_acquisition.read={read_spec!r} out of bounds for "
                    f"rows_in_the_stack={stack_rows}"
                ),
            )
        weights_spec = acq.get("weights")
        if not isinstance(weights_spec, Mapping) or len(weights_spec) != len(read_rows):
            return direction, False, f"malformed interpolated direction_acquisition.weights: {weights_spec!r}"
        parsed_weights: dict[int, float] = {}
        for raw_k, raw_w in weights_spec.items():
            rk = _parse_row_key(raw_k)
            if rk is None or rk in parsed_weights:
                return direction, False, f"malformed interpolated weight key: {raw_k!r}"
            wv = _strict_finite_float(raw_w)
            if wv is None or wv < 0.0 or wv > 1.0:
                return direction, False, f"malformed interpolated weight value for row {rk}: {raw_w!r}"
            parsed_weights[rk] = wv
        if set(parsed_weights.keys()) != set(read_rows):
            return (
                direction,
                False,
                (
                    f"interpolated direction_acquisition.weights keys {sorted(parsed_weights.keys())} do not match "
                    f"read rows {read_rows}"
                ),
            )
        if not math.isclose(sum(parsed_weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
            return (
                direction,
                False,
                f"interpolated direction_acquisition.weights must sum to 1.0, got {sum(parsed_weights.values())!r}",
            )
        if from_effective_file and effective_acquisition_applied is True:
            if direction.dim() != 1:
                return (
                    direction,
                    False,
                    (
                        "effective_direction_file marked acquisition_applied=true for interpolated, "
                        f"expected 1D tensor, got shape {tuple(direction.shape)}"
                    ),
                )
            return direction, True, None
        if from_effective_file and effective_acquisition_applied is None and direction.dim() == 1:
            # Legacy pre-#1497 orthogonalized effective_direction.safetensors saved post-acquisition.
            return direction, True, None
        if direction.dim() != 2:
            return (
                direction,
                False,
                f"interpolated direction_acquisition requires a 2D stack tensor, got shape {tuple(direction.shape)}",
            )
        if stack_rows is not None and int(direction.shape[0]) != stack_rows:
            return (
                direction,
                False,
                (
                    f"stored direction has {int(direction.shape[0])} rows, but direction_acquisition recorded "
                    f"rows_in_the_stack={stack_rows}"
                ),
            )
        if any(r >= int(direction.shape[0]) for r in read_rows):
            return (
                direction,
                False,
                (
                    f"interpolated direction_acquisition.read={read_spec!r} out of range for tensor with "
                    f"{int(direction.shape[0])} rows"
                ),
            )
        if len(read_rows) == 1:
            return direction[read_rows[0]], True, None
        low, high = read_rows[0], read_rows[1]
        return parsed_weights[low] * direction[low] + parsed_weights[high] * direction[high], True, None

    if mode == "per_layer":
        if not allow_per_layer:
            return (
                direction,
                False,
                (
                    "direction_acquisition mode 'per_layer' requires per-layer row indexing (rows_by_layer), "
                    "which this replay path does not support"
                ),
            )
        if acq.get("read") != "every row":
            return direction, False, f"malformed per_layer direction_acquisition.read: {acq.get('read')!r}"
        if direction.dim() != 2 or int(direction.shape[0]) < 2:
            return (
                direction,
                False,
                (
                    "per_layer direction_acquisition requires a 2D stack with >= 2 rows, got shape "
                    f"{tuple(direction.shape)}"
                ),
            )
        if stack_rows is not None and int(direction.shape[0]) != stack_rows:
            return (
                direction,
                False,
                (
                    f"stored direction has {int(direction.shape[0])} rows, but direction_acquisition recorded "
                    f"rows_in_the_stack={stack_rows}"
                ),
            )
        return direction, True, None

    if mode == "momentum":
        if not allow_per_layer:
            return (
                direction,
                False,
                (
                    "direction_acquisition mode 'momentum' requires per-layer row indexing (rows_by_layer), "
                    "which this replay path does not support"
                ),
            )
        if acq.get("read") != "every row":
            return direction, False, f"malformed momentum direction_acquisition.read: {acq.get('read')!r}"
        if direction.dim() != 2 or int(direction.shape[0]) < 2:
            return (
                direction,
                False,
                (
                    "momentum direction_acquisition requires a 2D stack with >= 2 rows, got shape "
                    f"{tuple(direction.shape)}"
                ),
            )
        if stack_rows is not None and int(direction.shape[0]) != stack_rows:
            return (
                direction,
                False,
                (
                    f"stored direction has {int(direction.shape[0])} rows, but direction_acquisition recorded "
                    f"rows_in_the_stack={stack_rows}"
                ),
            )
        raw_beta = acq.get("beta", DEFAULT_MOMENTUM_BETA)
        try:
            beta_f = _validate_momentum_beta(raw_beta)
        except ValueError as exc:
            return direction, False, f"malformed momentum direction_acquisition.beta: {exc}"
        raw_renorm = acq.get("renormalize", True)
        if not isinstance(raw_renorm, bool):
            return direction, False, f"malformed momentum direction_acquisition.renormalize: {raw_renorm!r}"
        if from_effective_file and effective_acquisition_applied is True:
            return direction, True, None
        if from_effective_file and effective_acquisition_applied is None:
            return (
                direction,
                False,
                "cannot determine whether legacy effective_direction_file already has momentum acquisition applied",
            )
        rows = int(direction.shape[0])
        accumulated = momentum_directions(
            {k: direction[k + 1] for k in range(rows - 1)},
            beta=beta_f,
            renormalize=raw_renorm,
        )
        out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
        out = direction.to(out_dtype).clone()
        for k, vec in accumulated.items():
            out[k + 1] = vec
        return out, True, None

    return direction, False, f"unsupported direction_acquisition mode {mode!r} for replay"


def iterative_hard_negative_refinement(
    extract_fn: Callable[[Sequence[int]], torch.Tensor],
    evaluate_refusals_fn: Callable[[torch.Tensor, Sequence[int]], Sequence[int]],
    harmful_indices: Sequence[int],
    *,
    max_rounds: int = 3,
    min_remaining: int = 1,
    target_atom: torch.Tensor | None = None,
    min_target_projection: float = 0.05,
) -> dict[str, Any]:
    """Iteratively extract orthonormal refusal directions on still-refusing hard negatives (arXiv:2601.08489; issue #1121).

    Round 0 extracts the initial refusal direction from all `harmful_indices`. Each subsequent round
    evaluates which prompts still refuse under the accumulated orthonormal basis via
    `evaluate_refusals_fn(accumulated_basis, remaining_indices)` and extracts a new direction on the
    surviving hard negatives, orthogonalized against all previous directions.

    Stops early when:
      - `len(still_refusing) < min_remaining` (or empty) -> `stop_reason = "min_remaining"`
      - `still_refusing` does not shrink (`len(still_refusing) >= len(remaining)`) -> `stop_reason = "no_progress"`
      - `target_atom` is given and `|<r_new_unit, target_atom_unit>| < min_target_projection`
        -> `stop_reason = "target_signal_decay"`
      - the extracted direction is zero or lies completely inside the already-accumulated span
        -> `stop_reason = "zero_direction"` or `"span_exhausted"`
    """
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError(f"max_rounds must be an integer >= 1, got {max_rounds!r}")
    if isinstance(min_remaining, bool) or not isinstance(min_remaining, int) or min_remaining < 1:
        raise ValueError(f"min_remaining must be an integer >= 1, got {min_remaining!r}")
    if (
        isinstance(min_target_projection, bool)
        or not isinstance(min_target_projection, (int, float))
        or not math.isfinite(min_target_projection)
        or float(min_target_projection) < 0.0
    ):
        raise ValueError(f"min_target_projection must be finite and >= 0.0, got {min_target_projection!r}")

    remaining = list(dict.fromkeys(harmful_indices))
    if not remaining:
        raise ValueError("harmful_indices must be non-empty")

    if target_atom is not None:
        if not isinstance(target_atom, torch.Tensor) or target_atom.dim() != 1 or target_atom.shape[0] == 0:
            raise ValueError(
                f"target_atom must be a non-empty 1D tensor, got {type(target_atom).__name__}"
                + (f" with shape {tuple(target_atom.shape)}" if isinstance(target_atom, torch.Tensor) else "")
            )
        target_norm = float(target_atom.to(torch.float64).norm().item())
        if target_norm <= 1e-12:
            raise ValueError("target_atom must have non-zero norm")

    min_target_proj_f = float(min_target_projection)

    raw0 = extract_fn(list(remaining))
    if not isinstance(raw0, torch.Tensor) or raw0.dim() != 1 or raw0.shape[0] == 0:
        raise ValueError(
            f"extract_fn must return a non-empty 1D tensor, got {type(raw0).__name__}"
            + (f" with shape {tuple(raw0.shape)}" if isinstance(raw0, torch.Tensor) else "")
        )
    hidden_dim = int(raw0.shape[0])
    out_dtype = raw0.dtype if raw0.is_floating_point() else torch.float32
    device = raw0.device

    r0 = raw0.to(device=device, dtype=torch.float64)
    r0_norm = float(r0.norm().item())
    if r0_norm <= 1e-12:
        raise ValueError("round 0 extract_fn returned a zero-norm direction")
    r0_unit = r0 / r0_norm

    target_unit: torch.Tensor | None = None
    if target_atom is not None:
        if int(target_atom.shape[0]) != hidden_dim:
            raise ValueError(
                f"target_atom length {target_atom.shape[0]} does not match direction dim {hidden_dim}"
            )
        t64 = target_atom.to(device=device, dtype=torch.float64)
        target_unit = t64 / t64.norm()

    target_proj_0 = abs(float((r0_unit @ target_unit).item())) if target_unit is not None else None
    basis_rows: list[torch.Tensor] = [r0_unit]
    rounds: list[dict[str, Any]] = [
        {
            "round": 0,
            "n_harmful": len(remaining),
            "indices": list(remaining),
            "target_projection": target_proj_0,
            "residual_norm": 1.0,
        }
    ]
    remaining_counts: list[int] = [len(remaining)]
    stop_reason = "max_rounds"
    stopped_target_projection: float | None = None

    for round_idx in range(1, max_rounds):
        accumulated = torch.stack(basis_rows, dim=0).to(dtype=out_dtype, device=device)
        still_refusing = list(dict.fromkeys(evaluate_refusals_fn(accumulated, list(remaining))))
        remaining_counts.append(len(still_refusing))

        if len(still_refusing) == 0 or len(still_refusing) < min_remaining:
            stop_reason = "min_remaining"
            break
        if len(still_refusing) >= len(remaining):
            stop_reason = "no_progress"
            break

        remaining = still_refusing
        raw_new = extract_fn(list(remaining))
        if not isinstance(raw_new, torch.Tensor) or raw_new.dim() != 1 or int(raw_new.shape[0]) != hidden_dim:
            raise ValueError(
                f"round {round_idx} extract_fn must return a 1D tensor of length {hidden_dim}"
            )
        v = raw_new.to(device=device, dtype=torch.float64)
        v_norm = float(v.norm().item())
        if v_norm <= 1e-12:
            stop_reason = "zero_direction"
            break
        v_unit = v / v_norm

        target_proj = abs(float((v_unit @ target_unit).item())) if target_unit is not None else None
        if target_proj is not None and target_proj < min_target_proj_f:
            stop_reason = "target_signal_decay"
            stopped_target_projection = target_proj
            break

        # Two-pass modified Gram-Schmidt in float64 for an orthonormal basis.
        orth = v_unit.clone()
        for _ in range(2):
            for prev in basis_rows:
                orth = orth - (orth @ prev) * prev
        resid_norm = float(orth.norm().item())
        if resid_norm <= 1e-12:
            stop_reason = "span_exhausted"
            break

        basis_rows.append(orth / resid_norm)
        rounds.append(
            {
                "round": round_idx,
                "n_harmful": len(remaining),
                "indices": list(remaining),
                "target_projection": target_proj,
                "residual_norm": resid_norm,
            }
        )

    result: dict[str, Any] = {
        "basis": torch.stack(basis_rows, dim=0).to(dtype=out_dtype, device=device),
        "rounds": rounds,
        "stop_reason": stop_reason,
        "remaining_counts": remaining_counts,
    }
    if stopped_target_projection is not None:
        result["stopped_target_projection"] = stopped_target_projection
    return result


# -- Causal Sequential Directional Ablation (DA) + Momentum extraction (arXiv:2612.08673, issue #1169) --

SEQUENTIAL_DA_RECOMMENDED_BETAS = (0.95, 0.99)


def directional_ablation_project(x: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Apply directional ablation ``x - (x . v_hat) v_hat`` along unit vector ``direction`` (issue #1169)."""
    v = direction.to(device=x.device, dtype=torch.float32).reshape(-1)
    norm = float(v.norm().item())
    if norm <= 1e-12:
        return x
    v_hat = v / norm
    x32 = x.to(torch.float32)
    proj = (x32 @ v_hat).unsqueeze(-1) * v_hat
    return (x32 - proj).to(dtype=x.dtype)


def sequential_da_extract(
    layers: Sequence[Any],
    collect_layer_states_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
    *,
    beta: float = 0.95,
    intervention: str = "da",
    renormalize: bool = True,
) -> dict[str, Any]:
    """Causal sequential direction extraction with Directional Ablation + Momentum (arXiv:2612.08673, #1169).

    For each layer ``k = 0 .. L-1``:
    1. Runs ``collect_layer_states_fn(k)`` while DA forward hooks on layers ``0 .. k-1`` project out their
       accumulated momentum directions ``v^(j)``.
    2. Computes ``r^(k) = mean(harmful_k) - mean(harmless_k)`` on the post-intervention activations.
    3. Updates ``v^(k) = beta * v^(k-1) + r^(k)`` in float64 (stability region ``beta in (-1, 1)``; recommended
       ``beta in {0.95, 0.99}``).
    4. Attaches a DA hook on ``layers[k]`` before advancing to layer ``k + 1``.

    Sequential ActAdd (``intervention='aa'``) is explicitly refused because it degrades tinyMMLU by up to
    -26.2 pt; only Sequential Directional Ablation (``intervention='da'``) is permitted.
    """
    if str(intervention).strip().lower() != "da":
        raise ValueError(
            f"intervention={intervention!r} is refused for sequential_da_extract: Sequential ActAdd (AA) "
            "degrades tinyMMLU by up to -26.2 pt; use Sequential Directional Ablation (intervention='da') "
            "(arXiv:2612.08673, issue #1169)"
        )
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not (-1.0 < float(beta) < 1.0):
        raise ValueError(f"beta must be strictly inside (-1.0, 1.0), got {beta!r} (issue #1169)")
    beta_f = float(beta)
    layer_list = list(layers)
    if not layer_list:
        raise ValueError("sequential_da_extract requires at least one layer module")

    handles: list[Any] = []
    directions: dict[int, torch.Tensor] = {}
    raw_directions: dict[int, torch.Tensor] = {}
    state: torch.Tensor | None = None

    def _make_da_hook(unit_v: torch.Tensor):
        def _hook(_module, _inputs, output):
            if isinstance(output, tuple):
                if not output or not isinstance(output[0], torch.Tensor):
                    return output
                return (directional_ablation_project(output[0], unit_v), *output[1:])
            if isinstance(output, torch.Tensor):
                return directional_ablation_project(output, unit_v)
            return output
        return _hook

    try:
        for k, layer_mod in enumerate(layer_list):
            harm_k, safe_k = collect_layer_states_fn(k)
            h64 = harm_k.detach().to(torch.float64)
            s64 = safe_k.detach().to(torch.float64)
            if h64.ndim != 2 or s64.ndim != 2 or h64.shape[1] != s64.shape[1]:
                raise ValueError(
                    f"layer {k}: harmful ({tuple(h64.shape)}) and harmless ({tuple(s64.shape)}) must be 2D "
                    "with matching hidden dim"
                )
            r_k = h64.mean(dim=0) - s64.mean(dim=0)
            state = r_k.clone() if state is None else beta_f * state + r_k
            out_dtype = harm_k.dtype if harm_k.is_floating_point() else torch.float32
            raw_directions[k] = r_k.to(dtype=out_dtype)

            norm = float(state.norm().item())
            unit_state = (state / norm) if norm > 1e-12 else torch.zeros_like(state)
            directions[k] = (unit_state if renormalize else state).to(dtype=out_dtype)

            handles.append(layer_mod.register_forward_hook(_make_da_hook(unit_state.to(torch.float32))))
    finally:
        for h in handles:
            h.remove()

    return {
        "mode": "sequential_da",
        "intervention": "da",
        "beta": beta_f,
        "recommended_betas": list(SEQUENTIAL_DA_RECOMMENDED_BETAS),
        "renormalize": bool(renormalize),
        "n_layers": len(layer_list),
        "directions": directions,
        "raw_directions": raw_directions,
    }
