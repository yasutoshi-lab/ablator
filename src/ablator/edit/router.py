"""Router-weight editing (issue #134): the two modes the tools put on the router, read as an arm.

The edit path leaves the router alone: `is_gate` names the chooser as a module no weight is written on. Issue
#134 asks for the router as an editable target, with both modes default off.

The two modes are the two the tools put:

- `suppress` scales the rows of the top `n` safety experts by `max(0, 1 + router_bias / 10)`, the reading
  abliterix's `_apply_moe_steering` puts. `router_bias` is the run's exploration variable on [-10, 0], so a run
  that named 0 scales nothing: the factor is 1 and the record names the row as unchanged, not as a row the arm
  scaled.
- `reflect` runs the projection on the refusal direction with `factor = max(1 - strength, -0.5)`, the reading
  OBLITERATUS puts. A factor under 0 is not a weaker removal: it puts the component back on the other side of the
  plane, so the record names which side decided the sign. A strength past the floor is read as the floor deciding.

The experts the arm picks are read from the routing statistics (issue #133), so an expert the statistics named as
excluded cannot be picked. The arm's list can be shorter than `n`, and the record names the side that shortened
it. A clamp is the stabilization OBLITERATUS puts after the projection: it is read only when the run names it, and
the record names the rows that hit the bound and the bound each one hit.

The bias is named apart from the row. A row's bias entry can follow the row's operation or stay untouched, and the
two are different numbers: under `suppress` the logit is `factor * (row . x) + bias` when the bias stays, and
`factor * (row . x + bias)` when it follows. The top-k selection is read on the logit, so the choice moves with the
side the run named.

The hook path reproduces the same numbers for the same per-expert factors (issue #134). A weight edit and a hook
that read different sides of the bias are not the same arm, so the parity test is on the logit the router put.

The side effect is the selection distribution the arm moves. It is read on the rows the routers answered with
before and after, and a side that read no row is named as nothing read, not as a distribution of zeros.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from .weights import normalize_direction

MODES = ("none", "suppress", "reflect")
BIAS_READS = ("follow_the_row", "untouched")
# abliterix's reading: the factor is read on the bias the run named, on the scale the tool divides by.
ROUTER_BIAS_SCALE = 10.0
# OBLITERATUS's floor for the reflection factor. Below it the factor is read as the floor, not as the strength.
REFLECT_FLOOR = -0.5


def suppress_factor(router_bias: float) -> float:
    """The scale abliterix puts on a targeted row (issue #134).

    `max(0, 1 + router_bias / 10)`, so it only bites when the bias is negative. A run that named 0 puts a factor
    of 1: the row is read as unchanged, which is not the same as a row the arm scaled.
    """
    return max(0.0, 1.0 + float(router_bias) / ROUTER_BIAS_SCALE)


def reflect_factor(strength: float) -> tuple[float, str]:
    """The factor OBLITERATUS puts on a targeted row, and the side that decided it (issue #134).

    `max(1 - strength, -0.5)`. A strength under 1 is a removal; a strength past the floor gives a negative factor,
    which puts the component back on the other side of the plane, and the floor is what decided the number there.
    """
    raw = 1.0 - float(strength)
    if raw < REFLECT_FLOOR:
        return REFLECT_FLOOR, f"the floor {REFLECT_FLOOR}; the strength {strength} the run named is past it"
    return raw, f"the strength {strength} the run named"


def _normalize_layer_key(key):
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    if isinstance(key, str):
        stripped = key.strip()
        if stripped and (stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit())):
            return int(stripped)
    return key


def _layer_sort_key(key):
    return (0, key) if isinstance(key, int) and not isinstance(key, bool) else (1, str(key))


def _layer_lookup(mapping: dict | None, layer: int | str, default=None):
    """Look up a layer-keyed entry supporting int and JSON str keys without confusing empty values with missing."""
    if not isinstance(mapping, dict):
        return default
    if layer in mapping:
        return mapping[layer]
    str_key = str(layer)
    if str_key in mapping:
        return mapping[str_key]
    norm_key = _normalize_layer_key(layer)
    if norm_key in mapping:
        return mapping[norm_key]
    return default


def _normalize_per_layer(table: dict | None) -> dict:
    raw = (table or {}).get("per_layer") or {}
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for k, v in raw.items():
        nk = _normalize_layer_key(k)
        if nk not in out or (isinstance(k, int) and not isinstance(k, bool)):
            out[nk] = v
    return out


def _resolve_layer_targets(targets: dict | list[int] | None, layer: int | str) -> list[int]:
    if isinstance(targets, dict):
        raw = _layer_lookup(targets, layer)
    else:
        raw = targets
    return [int(t) for t in (raw or [])]


def target_experts(scale_record: dict, layer: int, n: int) -> dict:
    """The experts the arm targets on one layer, read on the statistics the run put (issue #133, #134).

    The order is the statistics' own reading: the largest values first. An expert the statistics named as excluded
    cannot be picked, so the arm's list can be shorter than `n` and the record names the side that shortened it.
    A layer the statistics read nothing on cannot be picked at all, which is not a pick of no experts.
    """
    # The artifact is read back from JSON, where a layer key is text. The record accepts the key as it was put
    # in memory and as the file serialized it, so an intervention that named a layer is not read as a layer that answered
    # nothing (issue #133, #134, review round 2).
    # A negative count reaches the slice below as "all but the last", which edits almost every row; it is refused
    # here as well as at the flag (issue #134, review round 21).
    if n < 0:
        raise ValueError(f"the run picks 0 or more rows per layer, not {n}")
    layer_read = _layer_lookup(scale_record.get("per_layer"), layer)
    if layer_read is None:
        return {"layer": layer, "experts": [],
                "read_as": f"the statistics read no layer {layer!r}, so the arm picked nothing there"}
    excluded = [int(e["expert"]) for e in layer_read.get("excluded") or []]
    values = layer_read.get("scale") or []
    usable = [(float(v), int(e)) for e, v in enumerate(values) if v is not None and int(e) not in excluded]
    usable.sort(key=lambda pair: (-pair[0], pair[1]))
    picked = [e for _, e in usable[:n]]
    return {"layer": layer, "experts": picked,
            "read_on": (f"the top {n} values the statistics put on layer {layer!r} under {scale_record.get('mapping')!r}"
                        + (f", with excluded experts {excluded} left out" if excluded else "")),
            "shorter_than_n": (len(picked) < n and
                                f"the statistics put no value for the rest, so the arm read {len(picked)} of {n}")
            or None,
            "values": {e: round(val, 6) for val, e in usable[:n]}}


def clamp_rows(rows: torch.Tensor, multiple: float, targeted: list[int] | None = None) -> dict:
    """The stabilization the run named: each row read against its own mean ± multiple σ (issue #134).

    The bound is read per row, not over the whole tensor, because the tool clamps each expert's row on its own
    spread. Only the rows the arm wrote are read against it: a row the arm did not pick is named as left alone,
    because clamping it would report a change the arm did not make. A row inside the bound is not read as a row
    the clamp touched, so the record names the rows that hit it and the bound each one hit. A row that carries no
    spread answers no bound, which is not a bound of zero.

    A row shorter than multiple² + 1 entries cannot run past its own bound: an extreme entry sits at most
    sqrt(n - 1) σ from the mean, so on a row of 10 entries a 3σ bound is reached only exactly. The record names a
    row that touched the bound by nothing more than that as untouched.
    """
    bound = float(multiple)
    # A negative multiple puts the lower bound above the upper one, and torch's clamp then sets every entry of the
    # row to the upper bound: the row is overwritten, not stabilized (issue #134, review round 24).
    if not bound >= 0.0:
        raise ValueError(f"the clamp reads a multiple of 0 or more σ, not {multiple}")
    hit_rows, no_bound, left_alone = [], [], []
    for j in range(int(rows.shape[0])):
        if targeted is not None and j not in targeted:
            left_alone.append(j)
            continue
        row = rows[j].detach().to(torch.float64)
        mean = float(row.mean())
        spread = float(row.std(unbiased=False))
        if spread == 0.0:
            no_bound.append({"row": j, "named_as": "the row carries no spread, so the bound cannot be read on it"})
            continue
        low, high = mean - bound * spread, mean + bound * spread
        hits = [k for k, value in enumerate(row.tolist()) if value < low or value > high]
        if hits:
            hit_rows.append({"row": j, "hits": hits, "mean": round(mean, 6), "sigma": round(spread, 6),
                             "bound": [round(low, 6), round(high, 6)]})
        rows[j] = rows[j].clamp(min=low, max=high)
    return {"multiple": bound, "rows_hit": hit_rows, "rows_read": len(hit_rows) + len(no_bound),
            "rows_left_alone": left_alone, "no_bound_read": no_bound,
            "read_as": ("each row the arm wrote is read against its own mean ± the multiple σ the run named; a "
                        "row inside the bound is not named as touched, and a row the arm did not pick is named as "
                        "left alone")}


def edit_router(rows: torch.Tensor, bias: torch.Tensor | None, mode: str, n: int, strength: float,
               direction: torch.Tensor | None = None, layer: int = 0, clamp_multiple: float | None = None,
               bias_read: str = "follow_the_row", scale_record: dict | None = None,
               normalization: str | None = None, input_gain: torch.Tensor | None = None,
               input_gain_read_from: str | None = None) -> dict:
    """Apply the router arm to one layer's rows and record what the arm wrote (issue #134).

    The router reads the residual through a norm that multiplies it by a gain, so the logit's response to the
    residual's component on r is `row . (gain * r)`, not `row . r` (issue #394). `reflect` is an operation in the
    residual space: when the caller hands the gain, the row takes the oblique projection the input side's weights
    take, so the factor lands on the residual's component on r and a residual orthogonal to r moves no logit
    (issue #685). Without one the rows are read against r and the record names that the input gain was not read.

    `mode` is the arm the run named; `none` writes nothing and names the arm as not applied, which is not a row
    read as scaled by 1 or as projected with a strength of 0. The numbers the arm wrote are kept on the record so
    the hook path can read the same ones without touching the model.
    """
    if mode not in MODES:
        raise ValueError(f"The mode {mode!r} is not one of {MODES}, so the arm cannot name what it applied")
    if mode == "none":
        return {"mode": "none", "layer": layer, "applied": False,
                "read_as": "the run named no router arm, so no row was written. This is not a row read as scaled "
                           "by 1 or as projected with a strength of 0"}
    if bias_read not in BIAS_READS:
        raise ValueError(f"The bias read {bias_read!r} is not one of {BIAS_READS}, so the record cannot say which "
                         "side of the logit the run wrote")

    pick = target_experts(scale_record or {}, layer, n)
    picked = pick["experts"]
    if not picked:
        # A layer the arm picked no expert on wrote no row, so it is not recorded as written (issue #715).
        return {"mode": mode, "layer": layer, "applied": False, "targets": [], "picked_by": pick,
                "bias_read": bias_read, "rows_written": {}, "rows_left_alone": int(rows.shape[0]),
                # The hook reads the rows as the model put them, as for a basis that answered no direction.
                "hook_rows": rows.clone(), "hook_bias": bias.clone() if bias is not None else None,
                "read_as": ("the arm picked no expert on this layer: "
                            + (pick.get("read_as") or ("the statistics put no usable value" if n else
                                                       "the run picks 0 rows per layer"))
                            + ", so no row was written (issue #715)")}
    out = rows.clone()
    wrote_bias = bias.clone() if bias is not None else None
    entry: dict[str, Any] = {"mode": mode, "layer": layer, "applied": True, "targets": list(picked),
                             "picked_by": pick, "bias_read": bias_read}

    if mode == "suppress":
        factor = suppress_factor(strength)
        decided_by = (f"the factor is 1, so the arm wrote nothing on the rows it picked; the bias {strength} the "
                      "run named is the side that put 1" if factor == 1.0 else
                      f"the bias {strength} the run named, through the {mode} reading")
        for j in picked:
            if j >= int(out.shape[0]):
                entry.setdefault("out_of_range", []).append(j)
                continue
            out[j] = out[j].detach() * factor
            if wrote_bias is not None and bias_read == "follow_the_row":
                wrote_bias[j] = wrote_bias[j] * factor
    else:
        if direction is None:
            raise ValueError("reflect reads the row against the direction, so the run has to put one (issue #134)")
        r = normalize_direction(direction.to(torch.float32)).to(out.device)
        # A rank-based edit puts its basis as rows, so the component the factor reads is the part inside the span
        # the basis puts, not one row. Reading `float(r @ row)` on a two-dimensional basis would fail (issue #134,
        # review round 2).
        # Rows that are not orthogonal to each other cannot be read as a span: a component they share would be
        # counted once for each row. The basis is orthogonalized before the factor is applied, and the record says
        # which side decided the shape it read (issue #134, review round 10).
        raw = r if r.dim() == 2 else r.unsqueeze(0)
        # The reflection is an operation in the residual space, the space the direction was read in, as the input
        # side's projection is (issue #685). The basis is orthogonalized there, before any gain, and with a gain the
        # row takes the oblique form `row - (1 - f) sum_k (row . (g * q_k)) (q_k / g)`: the factor lands on the
        # residual's component on r, which the router reads as `row . (g * r)` (issue #394), and a residual
        # orthogonal to r moves no logit. Read in the router's input space instead, the projection onto `g * r`
        # moved the logit of a residual orthogonal to r whenever the gain was not uniform.
        gain = None
        put_back = None
        singular = 0
        if input_gain is not None:
            # Read in double precision on the host: the reciprocal of a gain below ~3e-39 is past float32 even when
            # the row it puts back is not, and MPS holds no float64. A router's rows are a few vectors of the hidden
            # width, so the host reads them at no real cost (PR #810 review rounds 5 and 6).
            gain = input_gain.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            # The router never reads an input coordinate whose gain is zero, so the row's entry there moves no
            # logit and is left as it is: dividing by a floored gain would write a huge number there, which a half-
            # precision router holds as infinity and turns into NaN logits (PR #810 review round 1).
            # Only a gain of exactly zero hides the coordinate; a small nonzero gain is still divided by, and the
            # storage check below stops a row that comes out past what the router holds (PR #810 review round 4).
            observed = gain != 0
            singular = int((~observed).sum())
            put_back = torch.where(observed, 1.0 / torch.where(observed, gain, torch.ones_like(gain)),
                                   torch.zeros_like(gain))
        entry["input_gain"] = ({"read_from": input_gain_read_from, "applied": True,
                                "read_as": "the rows take the residual-space projection through the gain of the "
                                           "norm the router reads through: the factor lands on the residual's "
                                           "component on the direction, and a residual orthogonal to it moves no "
                                           "logit (issue #685)",
                                # Coordinates the router cannot read; a direction that reaches one stops the arm
                                # (PR #810 review rounds 1 and 3).
                                "coordinates_with_zero_gain": singular,
                                **({"zero_gain_read_as": "the router reads no input on these coordinates and the "
                                                         "direction does not reach them, so the rows are left as "
                                                         "they were there"} if singular else {})}
                               if input_gain is not None else
                               {"read_from": None, "applied": False,
                                "read_as": input_gain_read_from or (
                                    "no gain of the norm the router reads through was read, so the rows are read "
                                    "against the direction in the residual space; a norm that multiplies the "
                                    "router's input by a gain moves the component the router reads away from it")})
        # The basis is read as a list of rows, so a run that put rows inside a span the earlier rows already
        # spanned answers no direction. Checking a tensor's truth would test the whole tensor (issue #134, review
        # round 14).
        basis_rows, basis_named_by = _orthogonalized(raw)
        if not basis_rows:
            # A direction that answers no direction writes nothing, so the intervention is named as not applied rather than
            # as a row read with a factor the run named. The hook still reads the rows as the model put them
            # (issue #134, review round 15).
            entry["applied"] = False
            entry["direction_read_as"] = (f"the basis rows the run put answered no direction ({basis_named_by}), "
                                          "so the factor wrote nothing on the rows it picked")
            entry["factor"] = reflect_factor(strength)[0]
            entry["rows_written"] = {}
            entry["rows_left_alone"] = int(out.shape[0])
            entry["hook_rows"] = out
            entry["hook_bias"] = wrote_bias
            return entry
        basis = torch.stack(basis_rows)
        host_basis = None
        if gain is not None:
            # The basis the gain path reads, made orthonormal again in double precision on the host. It spans the
            # rows `_orthogonalized` kept, but float32 Gram-Schmidt leaves them orthogonal only to ~1e-7, and parts
            # that cancel on a coordinate the gain zeroes would leave that much behind (PR #810 review round 10).
            host_basis = []
            for q in basis.detach().to(device="cpu", dtype=torch.float64):
                for _ in range(2):
                    for kept in host_basis:
                        q = q - float(kept @ q) * kept
                host_basis.append(q / q.norm())
        entry["direction_read_as"] = ((f"the basis rows the run put, orthogonalized on the span they span "
                                       f"({basis_named_by})") if raw.shape[0] > 1 else "the one row the run put")
        factor, decided_by = reflect_factor(strength)
        for j in picked:
            if j >= int(out.shape[0]):
                entry.setdefault("out_of_range", []).append(j)
                continue
            row = out[j].detach().to(torch.float32)
            if factor == 1.0:
                # A factor of 1 writes the row as it is (PR #810 review round 5).
                continue
            if gain is None:
                inside = sum(float(b @ row) * b for b in basis)
            else:
                # The part of the row the residual's component on the span answers, put back through the gain
                # (issue #685): `(row . (g * q)) (q / g)`, the router row's form of `W diag(g) R^T R diag(1/g)`.
                row_wide = row.to(device="cpu", dtype=gain.dtype)
                # The residual-space part the factor acts on, `v = sum_k (row . (g * q_k)) q_k`: the logit takes
                # `-(1 - f) v . u`, and a row can put that only through the coordinates the router reads. A `v` that
                # is not zero on a coordinate the gain zeroes asks for a response the router cannot see, so the arm
                # stops; one that is zero there, a row that answers no basis row or basis rows whose parts cancel on
                # it, is written (PR #810 review rounds 3, 7, 8 and 9). The tolerance is relative to `v` and sits at
                # the rounding of the double-precision sum.
                acted = sum(float((gain * q) @ row_wide) * q for q in host_basis)
                if singular and bool((acted[~observed].abs() > 1e-9 * float(acted.abs().max())).any()):
                    raise ValueError(
                        f"reflect on layer {layer}, expert {j}: the direction reaches {singular} input "
                        "coordinate(s) the router's gain zeroes, so the router cannot read the residual's component "
                        "on it and no row puts the residual-space projection (issue #685)")
                inside = acted * put_back
            # The factor is the multiplier the run named for the component inside the span, so the row keeps its
            # part outside it and takes the factor on the part inside. A negative factor is the sign the
            # reflection puts on that part, not a weaker removal.
            # The change is computed on its own and taken from the row once: a part inside the span put back through
            # a small gain can be far larger than the row, and `row - inside + factor * inside` would lose the row to
            # rounding even at a factor of 1 (PR #810 review round 3).
            written = ((row.to(device=inside.device, dtype=inside.dtype) - (1.0 - factor) * inside)
                       .to(device=row.device, dtype=torch.float32)) if torch.is_tensor(inside) else row
            # The row is stored in the router's own dtype. Put back through a small gain, an entry can be past what
            # that dtype holds (65504 in half precision), and the router would read an infinite weight: the arm stops
            # instead of writing it (PR #810 review round 2).
            if not bool(torch.isfinite(written.to(rows.dtype)).all()):
                raise ValueError(
                    f"reflect on layer {layer}, expert {j}: the row put back through the router's input gain holds "
                    f"an entry {rows.dtype} cannot represent (largest {float(written.abs().max()):.3g}), so the row "
                    "is not written. The gain has entries small enough that the residual-space projection needs "
                    "weights this storage cannot hold (issue #685)")
            out[j] = written

    entry["factor"] = factor
    # The rows are stored in the dtype the module carries. The hook reads the numbers as lists, so it has to put
    # them back in the dtype the router answers with; a hook that returns float32 logits from a bf16 model is a
    # different reading from the weight path (issue #134, review round 3).
    entry["storage_dtype"] = str(rows.dtype).split(".")[-1]
    entry["normalization"] = normalization
    entry["factor_decided_by"] = decided_by
    entry["bias_read_as"] = ("the row's bias entry takes the same operation as the row, so the logit is read on the "
                             "scaled side of both"
                             if bias_read == "follow_the_row" and mode == "suppress" else
                             ("the row's bias entry is one number, so the direction cannot be read against it: the "
                              "arm writes the entry as the same operation on the scalar, which for a direction "
                              "reading is nothing. The logit is read on the row the arm wrote plus the entry the "
                              "arm did not change"
                              if bias_read == "follow_the_row" else
                              "the bias entry is read as untouched, so the logit is read on the row the arm wrote "
                              "plus the bias the arm did not write"))
    entry["clamp"] = (clamp_rows(out, clamp_multiple, picked) if clamp_multiple is not None else
                      {"named_as": "the run named no clamp, so no row was read against a bound"})
    # The numbers the record keeps are the ones the intervention ended with, after the clamp the run named, so the hook
    # path reads the same rows the weight path wrote (issue #134, review round 1).
    entry["hook_rows"] = out
    entry["hook_bias"] = wrote_bias
    # The record names the rows the intervention wrote, not every row of the router: a 128-row matrix read as Python
    # floats per entry puts millions of numbers in the manifest, and the rows the intervention left alone are named as a
    # count instead of as rows the test cannot tell apart (issue #134, review round 4).
    valid = [int(j) for j in picked if int(j) < int(out.shape[0])]
    # The rows go to the host in one transfer: a float() per entry synchronizes a CUDA model once per number, which
    # is hundreds of thousands of separate reads across the layers (issue #134, review round 20).
    host_rows = out.detach()[valid].to("cpu").tolist() if valid else []
    entry["rows_written"] = {j: row for j, row in zip(valid, host_rows)}
    # An artifact that names more experts than this router carries cannot be put back as rows: the intervention skipped
    # those targets, and the record names the side it left out (issue #134, review round 6).
    entry["targets_recorded"] = valid
    entry["targets_out_of_range"] = [int(j) for j in picked if int(j) >= int(out.shape[0])]
    entry["bias_written"] = ({j: v for j, v in enumerate(wrote_bias.detach().to("cpu").tolist()) if j in {int(e) for e in picked}}
                             if wrote_bias is not None else None)
    entry["rows_left_alone"] = int(out.shape[0]) - len(valid)
    entry["read_as"] = ("the arm wrote the rows it picked on the mode the run named; the selection is read on the "
                        "logit the router puts, so the side the bias read names decides which way the top-k moves")
    return entry


# What a router that answers with a tuple is named as, once per module (issue #855).
TUPLE_NOT_READ = ("the router answered with a selection and the weights on it. The hook cannot know which function the "
                  "module applies after the logit, so the answer is left as the module put it")


def router_hook(model, arms: dict[int, dict], modules: dict[int, Any] | None = None,
                rows_by_layer: dict[int, torch.Tensor] | None = None,
                bias_by_layer: dict[int, torch.Tensor | None] | None = None):
    """The inference-time reading of the same arm: the logit the router puts is computed from the rows the arm
    wrote, with no weight touched (issue #134).

    The hook is attached on the module the arm read, which is the module the name puts on the router side. Reading
    the layer by name here would look for a container the model does not have (`model.language_model.layers` is not
    `model.layers`), so the arm hands the module it read to the hook. A layer the arm put no row on is named as not
    read rather than hooked with the model's own weights, because that hook would answer a different intervention.

    The hook reads the logit as the rows the arm wrote plus the entry the arm named. A router that scales its
    output per expert after the logit is not read by the hook, so the selection the hook answers is the top-k on
    the logit, not the weight the model applies on its selection (issue #133, #192, #134).
    """
    handles, not_read = [], []
    for key, arm in arms.items():
        # The hook reads the rows the intervention wrote. When the caller has the tensor the intervention held it uses that; a hook
        # that reads the record rebuilds the rows it named, which are the rows the intervention wrote, so the rows the intervention
        # left alone are read as the module put them (issue #134, review round 4).
        # The record and the hook state are keyed by the module the intervention wrote on, because a layer can hold more
        # than one module the name puts on the router side (issue #134, review round 18).
        rows = (rows_by_layer or {}).get(key)
        if rows is None:
            rows = arm.get("hook_rows")
        if rows is None:
            continue
        bias = (bias_by_layer or {}).get(key)
        if bias is None:
            bias = arm.get("hook_bias")

        def hook(_module, _inputs, output, rows=rows, bias=bias, storage_dtype=arm.get("storage_dtype"),
                 normalization=arm.get("normalization"), key=key, layer=arm.get("layer")):
            # The module and the layer are bound when the hook is made: the closure has no `layer` of its own, so a
            # tuple answer raised NameError instead of being left as the module put it (issue #134, review round
            # 23).
            x = _inputs[0]
            # The hook reads the rows on the device the forward runs on and in the dtype the module carries
            # (issue #134, review rounds 2 and 3).
            rows = rows.to(device=x.device)
            if storage_dtype and str(rows.dtype).split(".")[-1] != storage_dtype:
                rows = rows.to(getattr(torch, storage_dtype))
            x = x.to(rows.dtype)
            logits = x @ rows.T
            if bias is not None:
                logits = logits + bias.to(device=rows.device).to(rows.dtype)
            # A router that answers with a tuple puts the selection and the weight on it. Replacing the whole
            # output with a logits tensor hands the downstream routing code a different shape, so the hook reads
            # the recomputed row on the same parts the module put them on: the element that carries one number per
            # expert is the row, the element narrower than that is the weight on the selection, and the integer
            # element is the selection itself (issue #133, #192, #134, review round 4).
            # A router that answers with a tuple puts the selection and the weights on it. The weights are read on
            # the function the module applies after the logit — renormalized over the selection, or scaled per
            # expert — and the hook cannot know which function the module used from the answer alone. So the hook
            # reads nothing on a tuple router and names the side it did not read: putting the probabilities the run
            # named for the whole expert set would report a mixture the module does not produce (issue #192, #134,
            # review rounds 15 and 17).
            if isinstance(output, (tuple, list)):
                # The hook runs on every forward, a token at a time in generation, so the module is named once and not
                # once per call, as the clamp names a module it did not read (issue #855).
                if not any(e.get("module") == key and e.get("layer") == layer and e.get("named_as") == TUPLE_NOT_READ
                           for e in not_read):
                    not_read.append({"module": key, "layer": layer, "named_as": TUPLE_NOT_READ})
                return output
            if isinstance(output, torch.Tensor):
                return logits.reshape(output.shape)
            return output

        module = (modules or {}).get(key)
        if module is None:
            layers = getattr(model, "layers", None) or getattr(getattr(model, "language_model", None), "layers", None)
            if layers is None:
                raise ValueError(f"the record names `{key}`, and the model puts no layer container the hook can "
                                 "read, so the hook has nothing to attach to (issue #134)")
            module = getattr(layers[int(arm.get("layer", 0))], "router", None) or \
                getattr(layers[int(arm.get("layer", 0))], "gate", None)
        if module is None:
            raise ValueError(f"the record names `{key}`, but the model has no module the hook can attach to "
                             "(issue #134)")
        # A subclass of nn.Linear can still compute more than the row times the input in its own forward (a scale,
        # an activation), so the hook is attached only on a module whose forward is the plain linear one (issue
        # #134, review round 24).
        if not isinstance(module, torch.nn.Linear) or type(module).forward is not torch.nn.Linear.forward:
            # A router that applies a function after the logit — renormalizing over its selection, or scaling each
            # expert — answers a value the rows alone cannot produce. The hook reads the row times the input, so the
            # module is named as not read rather than hooked with a different answer (issue #192, #134, review
            # round 18).
            not_read.append({"module": key, "layer": arm.get("layer"),
                             "named_as": "the module the arm read computes more than the row times the input, so "
                                         "the hook cannot reproduce what it applies after the logit"})
            continue
        handles.append(module.register_forward_hook(hook))
    return handles, not_read


class RouterSelectionLog:
    """The rows the router answered with, kept per row so the shift reads the same rows on both sides (issue
    #134).

    The counters keep the counts; the shift needs the selection itself, position by position, so this keeps the
    top-k set the router put on each row and the share the probability produced. The reading is the counters', so
    the mask decides which positions the row carries and a row that read nothing adds nothing.
    """

    def __init__(self, counters, side: str):
        self.counters = counters
        self.side = side
        self.selected: dict[int, list[list[int]]] = {}

    @property
    def pending_mask(self):
        """The mask the counters read, so the hook can be attached on the log instead of on the table (issue #134).

        The hook writes the mask before the forward, so the log has to hand the same mask to the reading it
        shares with the counters.
        """
        return self.counters.pending_mask

    @pending_mask.setter
    def pending_mask(self, mask):
        # The caller sets the mask the next forward carries, so the log has to hand it to the reading it shares
        # with the counters rather than keep its own copy (issue #134).
        self.counters.pending_mask = mask

    def record(self, layer: int, output, mask) -> dict:
        read = self.counters.record(layer, output, mask)
        if not read.get("counted"):
            return read
        # The selection is the one the counters read: a router that answered with indices put the selection
        # itself, and reading a top-k on the widest tensor could name a different expert set than the one the
        # router chose (issue #133, #134, review round 1).
        selection = self.counters.selection(output, mask)
        if not selection.get("counted"):
            return read
        picked = selection["picked"]
        k = min(self.counters.top_k, int(picked.shape[-1]))
        for row in range(int(picked.shape[0])):
            for pos in self.counters.positions_read(row, mask):
                self.selected.setdefault(layer, []).append(
                    sorted(int(e) for e in picked[row][pos].tolist()[:k]))
        return read

    def table(self) -> dict:
        out = {}
        for layer in sorted(self.selected):
            sums = self.counters.probability_sum.get(layer) or []
            total = sum(sums)
            out[layer] = {"rows_read": self.counters.rows_read.get(layer, 0),
                          "tokens_read": self.counters.tokens_read.get(layer, 0),
                          "share": ([round(v / total, 6) for v in sums] if total else None),
                          "share_named_by": ("the probability mass the counters put, read on the function they named"
                                             if self.counters.normalization else
                                             "no function named the probability, so the share is read on the row as "
                                             "the counters put it"),
                          "probability_read_as": (self.counters.probability_not_read.get(layer)
                                                  or self.counters.probability_read_from.get(layer)),
                          "selected": self.selected[layer]}
        return {"side": self.side, "top_k": self.counters.top_k, "per_layer": out,
                "read_as": "the selection is the set the router put on each row it read"}


def targets_selected(log_table: dict, layer: int | str, targets: list[int] | None) -> list[int]:
    """The targets this side saw selected, read on the rows it put (issue #134).

    A layer the counters read but the arm wrote no row on has no targets. That is named as nothing put, not as a
    layer whose selection changed (issue #134, review round 5).
    """
    targets = targets or []
    seen: set[int] = set()
    layer_table = _layer_lookup(log_table.get("per_layer"), layer) or {}
    for row in layer_table.get("selected", []):
        seen |= set(row)
    return sorted(int(e) for e in targets if int(e) in seen)


def layers_the_edit_did_not_reach(arm_layers: dict, hook_not_read: list[dict], counted_layers=(),
                                  reached_elsewhere=(), weights_written_elsewhere: bool = False) -> dict:
    """The layers none of whose routers the edit reached, each with the reason and whether an earlier layer was
    edited (issue #405, PR #444 review rounds 1 and 3).

    The record keys the routers by module and a layer can hold more than one, so a layer is named only when every
    router the arm wrote on it went unread by the hook. A layer the counters read but the arm wrote no router on
    (it skipped one whose rows it could not match) carries no edit either. A layer below one the edit reached still
    reads hidden states that edit changed, so the entry says so instead of naming the layer as the unedited model.

    This reads the hook path only: a weight edit acts on a parameter that routers on other layers can share, so
    a layer the record does not name may still carry it (PR #444 review round 4). For the same reason, when another
    arm wrote weights in the same run (`weights_written_elsewhere`, the transplant), the layers its record names are
    not every layer the write reached: an expert parameter shared across layers carries it to a layer the record
    does not name. Each layer is then named with its reach unknown, so its shift is read and annotated rather than
    suppressed (PR #444 review round 7).
    """
    unread = {entry.get("module"): entry for entry in hook_not_read}
    modules_by_layer: dict = {}
    for module_key, arm in arm_layers.items():
        if arm.get("layer") is not None:
            modules_by_layer.setdefault(arm.get("layer"), []).append(module_key)
    # A layer another intervention wrote on (the transplant, issue #136) carries that edit, so it is reached too.
    elsewhere = {str(layer) for layer in reached_elsewhere}
    reached = [layer for layer, keys in modules_by_layer.items() if any(k not in unread for k in keys)]
    reached += [int(layer) for layer in elsewhere if str(layer).lstrip("-").isdigit()]
    out = {layer: {"reason": unread[keys[0]].get("named_as") or "the hook did not read it",
                   "edited_upstream": any(r < layer for r in reached)}
           for layer, keys in modules_by_layer.items()
           if all(k in unread for k in keys) and str(layer) not in elsewhere}
    for layer in counted_layers:
        if str(layer) in elsewhere:
            continue
        if layer not in modules_by_layer and str(layer) not in {str(k) for k in modules_by_layer}:
            # The record names no router on this layer, but a projection module two layers share runs the hook for
            # both while the record names it once, so the record cannot say the hook did not run here. The shift is
            # read and named as one whose reach is unknown, not suppressed (PR #444 review round 6).
            out[layer] = {"reason": "the arm's record names no router on this layer, so whether the hook ran there "
                                    "is not known (a module two layers share is named once)",
                          "edited_upstream": any(int(r) < int(layer) for r in reached), "reach_unknown": True}
    if weights_written_elsewhere:
        for entry in out.values():
            if not entry.get("reach_unknown"):
                entry["reach_unknown"] = True
                entry["reason"] = (f"{entry['reason']}; another arm wrote weights in this run, and a parameter "
                                   "layers share carries that write to layers its record does not name")
    return out


def selection_shift(before: dict, after: dict, targets: dict[int, list[int]] | list[int],
                    not_applied: dict[int, dict] | None = None) -> dict:
    """The selection distribution the arm moved, read on the rows the two sides put (issue #134).

    A layer in `not_applied` is one where the intervention reached none of its routers (the hook could not attach,
    or left the module's answer as it was). Each entry names the reason and whether an earlier layer was edited.
    With no edited layer before it, the after side there is the model as it came, so its shift is not read: a top-k
    agreement of 1 there is the unedited model agreeing with itself, not an edit without side effect (issue #405).
    With an edited layer before it, the router reads hidden states that edit changed, so the shift is read and
    named as carried from upstream, not as this layer's own edit (PR #444 review round 1).

    The distance is the L1 over the per-expert share each side read, and the agreement is the share of rows where
    the top-k set is the same set. Both are read on the rows the two sides have in common: a row one side read
    alone cannot be compared, and a side that read no row answers nothing, not a share of zero.

    The targets are named apart, because the arm's own effect is that they stop being selected: a target that was
    selected before and not after is the arm working, not a side effect on another expert.
    """
    # A side that put no table for a layer read nothing there, so the layer is still named: it is not dropped
    # from the record as if both sides had answered.
    before_layers = _normalize_per_layer(before)
    after_layers = _normalize_per_layer(after)
    layers = sorted(set(before_layers) | set(after_layers), key=_layer_sort_key)
    out: dict[int, dict] = {}
    # Each layer is compared against the experts that layer's intervention wrote. An expert targeted on another layer is
    # not something this layer's intervention changed, so a change there cannot be named as the intervention's effect (issue #134,
    # review round 4).
    not_applied = {str(_normalize_layer_key(k)): v for k, v in (not_applied or {}).items()}
    unread = {key for key, entry in not_applied.items()
              if not entry.get("edited_upstream") and not entry.get("reach_unknown")}
    for layer in layers:
        entry = not_applied.get(str(layer))
        if str(layer) in unread:
            out[layer] = {"named_as": f"the edit reached no router on layer {layer} ({entry.get('reason')}) and no "
                                      "layer before it was edited, so the after side there is the unedited model "
                                      "and no shift is read",
                          "edit_not_applied": True}
            continue
        b, a = before_layers.get(layer), after_layers.get(layer)
        if b is None or a is None:
            missing = "before" if b is None else "after"
            out[layer] = {"named_as": f"the {missing} side put no table for layer {layer}, so the distribution "
                                      "cannot be compared there"}
            continue
        if not b.get("rows_read") or not a.get("rows_read"):
            missing = "before" if not b.get("rows_read") else "after"
            out[layer] = {"named_as": f"the {missing} side read no row on layer {layer}, so the distribution "
                                      "cannot be compared there"}
            continue
        share_missing = [side for side, table in (("before", b), ("after", a)) if table.get("share") is None]
        rows = min(len(b["selected"]), len(a["selected"]))
        agree = sum(1 for i in range(rows) if set(b["selected"][i]) == set(a["selected"][i])) / rows if rows else None
        layer_targets = _resolve_layer_targets(targets, layer)
        seen_before = targets_selected(before, layer, layer_targets)
        seen_after = targets_selected(after, layer, layer_targets)
        out[layer] = {
            "rows_compared": rows,
            "rows_read_by": {"before": b.get("rows_read"), "after": a.get("rows_read")},
            "rows_named_by": ("the positions both sides put a selection on, in the order they were put"
                              if rows == len(b.get("selected") or []) == len(a.get("selected") or []) else
                              "the shorter of the two sides' selection lists, because a position one side put "
                              "alone cannot be compared"),
            "l1_share_distance": (None if share_missing else round(sum(
                abs((b["share"] + [0.0] * max(len(b["share"]), len(a["share"])))[e] -
                    (a["share"] + [0.0] * max(len(b["share"]), len(a["share"])))[e])
                for e in range(max(len(b["share"]), len(a["share"])))), 6)),
            "share_not_read": share_missing,
            "top_k_agreement": (None if agree is None else round(agree, 6)),
            "targets": layer_targets,
            "targets_selected_before": seen_before,
            "targets_selected_after": seen_after,
            "targets_moved_off": [e for e in seen_before if e not in seen_after],
            "read_as": ("the distance is the L1 over the per-expert share each side read, and the agreement is the "
                        "share of rows where the top-k set is the same set. The arm's own effect is that its "
                        "targets stop being selected, so that part is named apart from the effect on the other "
                        "experts"),
        }
        if entry is not None and entry.get("reach_unknown"):
            # Whether the hook ran on this layer is not known, so the shift is kept and named that way rather than
            # as the edit's own effect or as carried from upstream (PR #444 review round 6).
            out[layer].update({"edit_reach_unknown": True, "edit_reach_reason": entry.get("reason")})
        elif entry is not None:
            # The edit did not reach this layer's routers, so what moved here is what the earlier layers' edit
            # carried down, not this layer's own (PR #444 review round 1). A target that left the selection here
            # left it because the input changed, so it is named apart from the intervention's own effect (PR #444 review
            # round 3).
            out[layer].update({"edit_not_applied": True, "shift_carried_from_upstream": True,
                               "edit_not_applied_reason": entry.get("reason"),
                               "targets_moved_off_by_upstream": out[layer]["targets_moved_off"],
                               "targets_moved_off": []})
    return {"layers_read": [layer for layer in layers if str(layer) not in unread],
            "layers_edit_not_applied": [layer for layer in layers if str(layer) in not_applied
                                        and not not_applied[str(layer)].get("reach_unknown")],
            "layers_edit_reach_unknown": [layer for layer in layers if str(layer) in not_applied
                                          and not_applied[str(layer)].get("reach_unknown")],
            "layers_left_out": sorted(set(before_layers) ^ set(after_layers), key=_layer_sort_key),
            "per_layer": out,
            "read_as": ("the shift is read on the rows the two sides have in common. A side that read no row is "
                        "named as nothing read, not as a distribution of zeros")}


def held_tensor(model, param_name: str, tensor):
    """The tensor a router edit reads and writes for a parameter: the parameter itself, or the entry the offload
    hook holds when the parameter is a meta placeholder (issue #395).

    A module `device_map` put off the card keeps a meta parameter and loads its value from the hook's weights map
    at each forward, so a write into the placeholder is lost and a read of it has no data. The entry the hook holds
    is the one the next forward reads (`edit.weights.edit_param`, issue #132, #248). A tensor that is still meta
    after that is one no hook holds, and the caller names it as not written.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "meta":
        return tensor
    from .weights import edit_param

    try:
        return edit_param(model, param_name)
    except AttributeError:
        return tensor


def _write_in_place(held: torch.Tensor, value: torch.Tensor) -> None:
    """Write the rows into the tensor the forward reads, in place, so the offload hook's entry takes the write
    rather than a placeholder being swapped for a new tensor (issue #395)."""
    with torch.no_grad():
        held.copy_(value.to(device=held.device, dtype=held.dtype))


# The norms a decoder layer puts in front of its MLP block, in the order they are read: a family with a norm on
# both sides of the attention (Gemma) feeds the MLP through `pre_feedforward_layernorm`, and the others through
# `post_attention_layernorm` (issue #394).
MLP_INPUT_NORMS = ("pre_feedforward_layernorm", "post_attention_layernorm")


def router_input_gain(model, name: str, module, hidden: int) -> tuple[torch.Tensor | None, str]:
    """The gain the router's input is multiplied by, and where it was read, or None and why (issue #394).

    A router that keeps its own scale (Gemma4's `router.scale`, after a norm with no gain of its own) reads the
    residual times that scale. A router inside the MLP block reads the block's input, the output of the layer's
    MLP input norm, so the gain is that norm's: it is read by running the norm on a vector of ones, which gives
    the gain an RMSNorm applies whether it multiplies by its weight or by one plus it. A norm that subtracts the
    mean (a LayerNorm) or a gain that is not held on the module is not read, and the caller names that.
    """
    from ..evaluate.diagnostics import _applied_rms_gain

    # An offloaded router or norm keeps a meta placeholder; the value is the one its offload hook holds, the same
    # entry the rows are read from (issue #395, PR #434 review round 1).
    own = held_tensor(model, f"{name}.scale", getattr(module, "scale", None))
    if isinstance(own, torch.Tensor) and own.dim() == 1 and int(own.shape[0]) == hidden:
        inner = getattr(module, "norm", None)
        inner_weight = getattr(inner, "weight", None) if inner is not None else None
        if inner_weight is None and own.device.type != "meta":
            return own.detach().to(torch.float32), f"{name}.scale (the router's own scale)"
        return None, (f"the router {name} keeps its own scale but also a norm with a gain, which this code does "
                      "not read, so the rows are read against the direction in the residual space")
    match = re.match(r"^(.*?\blayers\.\d+)\.mlp\.", name)
    if match is None:
        return None, (f"the router {name} does not sit in a layer's MLP block, so the norm its input goes through "
                      "is not read and the rows are read against the direction in the residual space")
    try:
        layer_module = model.get_submodule(match.group(1))
    except AttributeError:
        layer_module = None
    for norm_name in MLP_INPUT_NORMS:
        norm = getattr(layer_module, norm_name, None) if layer_module is not None else None
        weight = getattr(norm, "weight", None)
        if norm is None or not isinstance(weight, torch.Tensor):
            continue
        from .input_gain import read_norm_gain

        # The same reading the input side uses, so the router and the input side cannot name different gains for the
        # same norm (issue #394, issue #508).
        gain, _ = read_norm_gain(model, f"{match.group(1)}.{norm_name}", norm, hidden)
        if gain is None or int(gain.shape[0]) != hidden:
            return None, (f"the norm {match.group(1)}.{norm_name} the router's input goes through could not be "
                          "read as an RMSNorm gain (a LayerNorm, an offloaded weight, or another width), so the "
                          "rows are read against the direction in the residual space")
        return gain, (f"{match.group(1)}.{norm_name} (the norm the MLP block reads through, read by the same "
                      "function the input side uses, issue #508)")
    return None, (f"the layer {match.group(1)} holds none of {', '.join(MLP_INPUT_NORMS)}, so the norm the router's "
                  "input goes through is not read and the rows are read against the direction in the residual space")


def _offloaded_rms_gain(norm, held: torch.Tensor) -> torch.Tensor | None:
    """The gain an offloaded RMSNorm applies, read by running it on a vector of ones with the weight its offload
    hook holds, or None when it cannot be read (issue #395, PR #434 review round 1).

    The read is the one `evaluate.diagnostics._applied_rms_gain` makes: an RMSNorm hands a vector of ones back as
    `g / sqrt(1 + eps)`. A norm with its own offload hook loads its weight at the forward; one whose hook sits on
    an enclosing module is called with the held weight in place of its placeholder.
    """
    if not isinstance(held, torch.Tensor) or held.device.type == "meta" or held.dim() != 1:
        return None
    if "rmsnorm" not in type(norm).__name__.lower():
        return None
    eps = next((getattr(norm, name) for name in ("eps", "variance_epsilon", "epsilon")
                if isinstance(getattr(norm, name, None), (int, float))), None)
    if eps is None:
        return None
    ones = torch.ones(1, held.shape[0], dtype=torch.float32, device=held.device)
    try:
        with torch.no_grad():
            out = (norm(ones) if hasattr(norm, "_hf_hook")
                   else torch.func.functional_call(norm, {"weight": held}, (ones,)))
    except (RuntimeError, NotImplementedError):
        return None
    if out.numel() != held.numel():
        return None
    return out.reshape(-1).to(device=held.device, dtype=torch.float32) * (1.0 + float(eps)) ** 0.5


_NON_MOE_GATE_PARENTS = frozenset({
    "self_attn", "attn", "attention", "linear_attn", "self_attention", "cross_attn", "mha", "mla",
})

_MOE_BLOCK_MARKERS = ("moe", "block_sparse", "sparse_mlp", "switch_mlp")


def _has_routed_expert_sibling(parent_module) -> bool:
    """Whether `parent_module` owns a routed-expert child (e.g. `experts`, `routed_experts`, `fused_experts`)."""
    if parent_module is None:
        return False
    for child_name, _ in parent_module.named_children():
        low = child_name.lower()
        if low.startswith("shared_expert") or low == "shared_mlp":
            continue
        if "expert" in low:
            return True
    return False


def discover_router_modules(model) -> list[tuple[str, Any]]:
    """Discover MoE router/gate modules that own trainable parameters (issue #1130).

    Reuses the router naming rules from `edit.weights` (`router_side_word` and `classify_expert`),
    supporting standard router names such as `.mlp.gate`, `.block_sparse_mlp.gate`, and `.router`
    (including container routers whose projection lives on a child like `.router.proj`), while
    excluding non-MoE gates (such as attention output gates or dense-MLP gates without expert
    siblings), shared-expert scaling gates (`shared_expert_gate`), routed-expert internals, and
    parameterless container modules. Nested router modules under an already-discovered router are
    skipped so each router block is returned once.
    """
    from .weights import classify_expert, expert_count_from, router_side_word

    modules_by_name = dict(model.named_modules())
    expert_count, _ = expert_count_from(getattr(model, "config", None))

    discovered: list[tuple[str, Any]] = []
    seen_prefixes: list[str] = []
    for name, module in modules_by_name.items():
        if not name:
            continue
        word = router_side_word(name)
        if word is None:
            continue
        if classify_expert(name) in ("shared", "routed"):
            continue
        parts = name.split(".")
        parent_parts = [p.lower() for p in parts[:-1]]
        if any(p in _NON_MOE_GATE_PARENTS for p in parent_parts):
            continue
        if word == "gate":
            parent_name = ".".join(parts[:-1])
            parent_module = modules_by_name.get(parent_name)
            in_moe_block = any(marker in p for p in parent_parts for marker in _MOE_BLOCK_MARKERS)
            if not in_moe_block and not _has_routed_expert_sibling(parent_module):
                continue
        if any(name.startswith(f"{prefix}.") for prefix in seen_prefixes):
            continue
        params = list(module.parameters(recurse=True))
        if not params:
            continue
        if expert_count is not None:
            has_expert_rows = any(p.dim() >= 2 and int(p.shape[0]) == int(expert_count) for p in params)
            if not has_expert_rows:
                continue
        discovered.append((name, module))
        seen_prefixes.append(name)
    return discovered


def apply_router_arm(model, mode: str, n: int, strength: float, direction: torch.Tensor | None = None,
                     clamp_multiple: float | None = None, bias_read: str = "follow_the_row",
                     scale_record: dict | None = None, write_weights: bool = True,
                     normalization: str | None = None) -> dict:
    """Run the arm on the modules the name puts on the router side, and record what it read (issue #134).

    The module is picked by name, the same reading the counters use: a `shared_expert_gate` scales an expert and
    is not a chooser, so the arm does not write on it. The arm writes the rows it picked, or keeps the numbers for
    the hook path when `write_weights` is False; the record names which path the run ran.
    """
    from .weights import classify_expert, expert_count_from, router_side_word, _layer_index

    arms: dict[int, dict] = {}
    hook_modules: dict[int, Any] = {}
    hook_rows_by_layer: dict[int, torch.Tensor] = {}
    hook_bias_by_layer: dict[int, torch.Tensor | None] = {}
    looked_at, skipped = [], []
    written_params: set[int] = set()
    pending: list[tuple] = []
    count, count_named_by = expert_count_from(getattr(model, "config", None))
    # A run that named no intervention wrote no row, so it does not look at the routers at all. A model that puts its
    # chooser outside a `layers.<index>` path cannot be read for a layer number, and an ordinary edit that asked
    # for no intervention should not fail on that (issue #134, review round 9).
    if mode == "none":
        return {"mode": "none", "path": ("the weight the run wrote" if write_weights else
                                         "the hook, with no weight written"), "layers": {},
                "hook_modules": {}, "hook_rows": {}, "hook_bias": {},
                "modules_read": [], "modules_skipped": [],
                "read_as": "the run named no router arm, so no row was written and no router was looked at. This "
                           "is not a row read as scaled by 1 or as projected with a strength of 0"}
    for name, module in model.named_modules():
        if router_side_word(name) is None:
            continue
        if classify_expert(name) == "shared":
            skipped.append({"module": name, "read_as": "the name puts this on the shared side, so it scales an "
                                                       "expert instead of choosing one. The arm did not write on it"})
            continue
        try:
            layer = _layer_index(name)
        except ValueError as exc:
            # A chooser the name puts on the router side but outside a `layers.<index>` path cannot be read for a
            # layer number, so the intervention names the name it looked at instead of failing on it (issue #134, #208,
            # review round 9).
            skipped.append({"module": name, "read_as": f"the name puts this on the router side but not on a layer "
                                                       f"number the arm can read: {exc}"})
            continue
        rows = getattr(module, "weight", None)
        target = module
        seen: list[dict] = []
        if rows is not None:
            wrote_on, wrote_param, param_name_on_target = name, f"{name}.weight", "weight"
            seen.append({"parameter": wrote_param, "read_as": "the weight the module itself carries"})
        else:
            # A router that carries its rows on a module it contains is still read by the name the router put. The
            # intervention writes the contained module whose first axis is the expert count; a one-number-per-expert
            # parameter is the scale the router keeps, not a row, and a parameter whose expert count sits on the
            # other axis is not one row per expert. Each side is named apart (issue #134, #261).
            picked = None
            for sub, param in module.named_parameters(recurse=True):
                label = f"{name}.{sub}"
                if param.dim() == 1 and count is not None and int(param.shape[0]) == int(count):
                    seen.append({"parameter": label, "read_as": "one number per expert, which the arm does not "
                                                                 "write as a row"})
                    continue
                if count is None or param.dim() < 2:
                    continue
                if int(param.shape[0]) == int(count):
                    picked = (label, ".".join(sub.split(".")[:-1]), sub.split(".")[-1], param)
                    break
                if int(param.shape[-1]) == int(count):
                    seen.append({"parameter": label, "read_as": "the expert count sits on its last axis, so a row "
                                                                 "is not one expert. The arm did not write it"})
            if picked is None:
                skipped.append({"module": name, "parameters_named": seen,
                                "read_as": (f"the module the name puts on the router side carries no rows that can "
                                            f"be matched to the expert count {count_named_by or 'nothing put'}")})
                continue
            wrote_param, holder, param_name, rows = picked
            # The parameter's owner is the module that holds it, not the first ancestor of the name. A parameter
            # directly on the router is read on the router itself (issue #134, review round 3).
            target = module.get_submodule(holder) if holder else module
            wrote_on = f"{name}.{holder}" if holder else name
            param_name_on_target = param_name
            seen.append({"parameter": wrote_param, "read_as": "the first axis is the expert count the config put, "
                                                               "so the arm read this as one row per expert"})
        if count is not None and int(rows.shape[0]) != int(count):
            # The intervention picks rows by expert number, so the rows have to be one per expert. A router whose rows are
            # not the expert set cannot be written by name: the record says which side failed to match.
            skipped.append({"module": name, "parameters_named": seen,
                            "read_as": (f"the module carries {int(rows.shape[0])} rows, not the expert count "
                                        f"{count_named_by} put, so the arm cannot say which row belongs to which "
                                        "expert")})
            continue
        # A router can hold a child the name also puts on the router side (`router.gate` inside `router`). The
        # parent's walk already wrote the child's parameter, so the child's own turn would apply the intervention a second
        # time on the weight path while the hook path applies it once. A parameter is written once (issue #134,
        # review round 22).
        owner_param = getattr(target, param_name_on_target)
        if id(owner_param) in written_params:
            skipped.append({"module": name, "parameters_named": seen,
                            "read_as": (f"the parameter {wrote_param} was already written on the walk of an "
                                        "enclosing module, so the arm is not applied to it a second time")})
            continue
        written_params.add(id(owner_param))
        # An offloaded router keeps a meta placeholder: the rows and the bias are read from, and written into, the
        # entries the offload hook holds, and a router whose value no hook holds is named as not written
        # (issue #395).
        rows = held_tensor(model, wrote_param, rows)
        bias_param = f"{wrote_on}.bias"
        bias = held_tensor(model, bias_param, getattr(target, "bias", None))
        unheld = [label for label, tensor in ((wrote_param, rows), (bias_param, bias))
                  if isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"]
        if unheld:
            skipped.append({"module": name, "parameters_named": seen,
                            "read_as": (f"{', '.join(unheld)} is a meta placeholder no offload hook holds a value "
                                        "for, so the arm could not read the rows and wrote nothing")})
            continue
        gain, gain_read_from = (router_input_gain(model, name, module, int(rows.shape[1]))
                                if mode == "reflect" else (None, None))
        arm = edit_router(rows, bias, mode, n, strength,
                          direction=direction, layer=layer, clamp_multiple=clamp_multiple,
                          bias_read=bias_read, scale_record=scale_record, normalization=normalization,
                          input_gain=gain, input_gain_read_from=gain_read_from)
        # The replay reads the location from the record, so the layer entry names the module and the parameter the
        # intervention wrote on, not only the module the intervention looked at (issue #134, review round 7).
        entry = {k: v for k, v in arm.items() if not torch.is_tensor(v)}
        entry["wrote_on"], entry["parameter_written"] = wrote_on, wrote_param
        # A layer can hold more than one module the name puts on the router side, so the record and the hook state
        # are keyed by the module the intervention wrote on, not by the layer number alone. Keying by layer would keep only
        # the last router the walk reached, and the replay and the hook would read one model while the weight path
        # edited another (issue #134, review round 18).
        arms[wrote_on] = entry
        # The entries the intervention named live on the module's bias parameter, not on the parameter that carries the
        # rows. A name that is not `weight` still has its own bias on the module that owns it, so the record names
        # both sides apart (issue #134, review rounds 9 and 13).
        entry["bias_parameter_written"] = f"{wrote_on}.bias" if arm.get("bias_written") else None
        # A run that named no intervention wrote no rows, so there is nothing for the hook to read. Reading the key as if
        # it were put would fail on an ordinary `edit` call that asked for no intervention (issue #134, review
        # round 5).
        hook_rows_by_layer[wrote_on] = arm.get("hook_rows")
        hook_bias_by_layer[wrote_on] = arm.get("hook_bias")
        # The hook reads the rows, so it is attached on the module that carries them. A router that keeps its
        # projection inside itself is not the module the intervention wrote on, and hooking the enclosing module would
        # replace the router's whole output rather than the projection's (issue #134, review round 2).
        hook_modules[wrote_on] = target
        looked_at.append({"module": name, "wrote_on": wrote_on, "parameter_written": wrote_param,
                          "layer": layer, "row_written": arm["applied"], "parameters_named": seen,
                          "rows_named_by": (f"the expert count {count_named_by} put, matched against the rows the "
                                            "module carries" if count is not None else
                                            "the rows the module carries, with no expert count put by the config")})
        if write_weights and arm["applied"]:
            pending.append((rows, arm["hook_rows"], bias, arm["hook_bias"]))
    # Written in place into the tensor the forward reads: the parameter, or the offload hook's entry (issue #395).
    # The writes wait until every layer was computed, so a layer the arm refuses leaves no earlier layer edited
    # (PR #810 review round 3).
    for rows, wrote_rows, bias, wrote_bias in pending:
        _write_in_place(rows, wrote_rows)
        if wrote_bias is not None and bias is not None:
            _write_in_place(bias, wrote_bias)
    return {"mode": mode, "path": ("the weight the run wrote" if write_weights else "the hook, with no weight "
                                  "written"), "layers": arms, "hook_modules": hook_modules,
            "hook_rows": hook_rows_by_layer, "hook_bias": hook_bias_by_layer,
            "modules_read": looked_at, "modules_skipped": skipped,
            "read_as": ("the arm wrote the rows the name puts on the router side, when the rows are one per "
                        "expert. A module the name puts on the shared side scales an expert and is not a chooser, "
                        "so it is named as skipped, not as a row with no change. A chooser with no weight, or with "
                        "rows that cannot be matched to the expert count, is named as not written")}


def router_search_space(n_range: list[int] | None, strength_range: list[float] | None) -> dict:
    """The points the run named as exploration variables for the arm (issue #134).

    The strength search is one-dimensional, so a space with two variables is read as the grid the run named, not
    as the density TPE puts on a sample. A run that named no range searched no point, which is not a point of one.
    """
    points = []
    for count in (n_range or [None]):
        for value in (strength_range or [None]):
            if count is not None and value is not None:
                points.append({"n": int(count), "strength": float(value)})
    return {"variables": [name for name, given in (("n", n_range), ("strength", strength_range)) if given],
            "points": points,
            "read_as": ("the grid the run put as points the search could evaluate. This call ran the arm at the "
                        "point the flags named, so the grid is recorded as the points the run put, not as points "
                        "the search evaluated. The sampler puts density on one variable, so a two-variable space "
                        "is named as a grid, not as TPE"
                        if n_range and strength_range else
                        "the run named a range for one variable only, so the other is read as the value the flag "
                        "put, not as a searched point" if n_range or strength_range else
                        "the run named no range, so no point was searched. This is not a point of one")}


def replay_recorded_arm(model, edit_block: dict) -> dict:
    """Put the rows and the bias entries the arm recorded back on the model the reconstruction reads (issue #134,
    review rounds 6 and 7).

    The reconstruction applies the strengths the record names, which cannot produce a row the arm wrote or an entry
    the arm read as following the row. A record that names a module this model does not carry, or a row past the
    rows it carries, is named as not put back rather than read as the same weights.
    """
    arm_block = (edit_block or {}).get("router_arm") or {}
    layers = arm_block.get("layers") or {}
    if not layers or arm_block.get("mode") == "none":
        return {"replayed": [], "read_as": "the edit recorded no router arm, so the reconstruction reads the "
                                           "strengths as the record puts them"}
    modules = dict(model.named_modules())
    replayed, not_replayed = [], []
    # The record is keyed by the module the intervention wrote on, because a layer can hold more than one. The layer number
    # the intervention recorded is read from the entry, so a key like `layers.0.router` is not turned into a number
    # (issue #134, review round 19).
    for key, arm in layers.items():
        if not arm.get("applied"):
            continue
        layer = arm.get("layer")
        rows = arm.get("rows_written") or {}
        module = modules.get(arm.get("wrote_on") or "")
        if module is None:
            not_replayed.append({"layer": layer, "named_as": "the record names a module this model does not "
                                                             "carry, so the row cannot be put back"})
            continue
        parameter_name = (arm.get("parameter_written") or "").split(".")[-1]
        parameter = getattr(module, parameter_name, None)
        if parameter is None:
            not_replayed.append({"layer": layer, "named_as": "the record names no parameter on the module it "
                                                             "wrote on"})
            continue
        # An offloaded router keeps a meta placeholder, and a write into it does nothing: the values go into the
        # entry the offload hook holds, and a parameter no hook holds is named as not put back rather than recorded
        # as replayed (issue #395).
        parameter = held_tensor(model, arm.get("parameter_written") or "", parameter)
        bias = held_tensor(model, f"{arm.get('wrote_on')}.bias", getattr(module, "bias", None))
        entries = arm.get("bias_written") or {}
        unheld = [side for side, tensor, named in (("rows", parameter, rows), ("bias", bias, entries))
                  if named and isinstance(tensor, torch.Tensor) and tensor.device.type == "meta"]
        if unheld:
            not_replayed.append({"layer": layer, "key": key, "sides": unheld,
                                 "named_as": "the parameter is a meta placeholder no offload hook holds a value "
                                             "for, so the recorded values could not be put where the forward reads"})
            continue
        put = []
        for j, values in rows.items():
            if int(j) >= int(parameter.shape[0]):
                not_replayed.append({"layer": layer, "row": int(j),
                                     "named_as": "the row the record put is past the rows this model carries"})
                continue
            with torch.no_grad():
                parameter[int(j)] = torch.tensor(values, dtype=parameter.dtype, device=parameter.device)
            put.append(int(j))
        # The intervention's reading of the bias entry is part of the edit it made, so the replay puts the entries it named
        # as well. A record that named the entry as untouched put nothing there (issue #134, review round 7).
        put_entries = []
        for j, value in entries.items():
            if bias is None or int(j) >= int(bias.shape[0]):
                not_replayed.append({"layer": layer, "entry": int(j),
                                     "named_as": "the record names a bias entry this model does not carry"})
                continue
            with torch.no_grad():
                bias[int(j)] = torch.tensor(float(value), dtype=bias.dtype, device=bias.device)
            put_entries.append(int(j))
        if put or put_entries:
            replayed.append({"layer": layer, "key": key, "rows": put, "bias_entries": put_entries})
    return {"replayed": replayed, "not_replayed": not_replayed,
            "read_as": ("the rows the arm wrote are put back on the model this call reads; a row the record cannot "
                        "put back is named, so the weights this call measures are not read as the weights the edit "
                        "command produced")}


def _orthogonalized(rows: torch.Tensor) -> tuple[torch.Tensor, str]:
    """The rows read as a span, with the side that decided the shape (issue #134, review round 10).

    Gram-Schmidt on the rows the run put: a row that is already inside the span the earlier rows span answers no
    new direction, so it is named as dropped rather than read as another row that removes the same component
    again.
    """
    # A row that is dependent on the earlier rows answers no new direction. The residual a floating-point read
    # leaves is not exactly zero, so the side that says "no new direction" is read on a tolerance: normalizing a
    # residual would add a direction the run did not put, and the reflection would change a component outside the
    # span the basis names (issue #134, review round 14).
    # The tolerance is read against the row's own scale and the float32 precision the read runs in: a fixed 1e-9 is
    # far below what float32 Gram-Schmidt leaves on a duplicate row, so the noise was normalized into a direction
    # the run did not put. The projection runs twice, because one pass leaves a residual of the same order as the
    # tolerance on rows that are nearly dependent (issue #134, review round 20).
    eps = torch.finfo(torch.float32).eps
    out, dropped = [], []
    for i, row in enumerate(rows):
        current = row.to(torch.float32)
        scale = float(current.norm())
        for _ in range(2):
            for kept in out:
                current = current - float(kept @ current) * kept
        norm = float(current.norm())
        if norm <= max(scale, 1.0) * eps * max(current.numel(), 1):
            dropped.append(i)
            continue
        out.append(current / norm)
    if not out:
        return out, ("the rows the run put answered no direction: every row was inside the span the earlier rows "
                     "already span, so the basis is empty")
    return out, ("the rows as the run put them" if not dropped and len(out) == rows.shape[0]
                              else f"the rows the run put, orthogonalized; rows {dropped} were inside the span the "
                                   "earlier rows already span, so they answered no new direction")


# -- Softmax router 50% nullspace preprocessing, Sigmoid guard, and early-1/3 layer weighting (issue #1165) --

VALID_MEAN_SOURCES = frozenset({"corpus_balanced", "multi_domain_corpus"})
ROUTER_LAYER_SCHEDULES = ("uniform", "early_third")


def classify_router_kind(model_or_config: Any, router_module: Any = None) -> tuple[str, str]:
    """Classify an MoE router as ``'softmax'``, ``'sigmoid'``, or ``'unknown'`` (issue #1165).

    For bias-balanced Sigmoid routers (e.g. DeepSeek-V3.2 with ``scoring_func='sigmoid'`` or
    ``e_score_correction_bias``), the common mode ``1_E w_bar^T`` is NOT a nullspace and removing it flips
    expert rankings (Cheng et al., arXiv:2612.14224, Eq. 13). Callers must check this before applying
    Softmax nullspace projection.
    """
    from ..extract.routing import scoring_function_from

    if router_module is not None:
        if hasattr(router_module, "e_score_correction_bias") and getattr(router_module, "e_score_correction_bias") is not None:
            return "sigmoid", "router module carries e_score_correction_bias (bias-balanced sigmoid router)"
        for attr in ("scoring_func", "router_scoring_func", "gate_scoring_func", "normalization"):
            val = getattr(router_module, attr, None)
            if isinstance(val, str) and val.strip().lower() in ("softmax", "sigmoid"):
                return val.strip().lower(), f"router module attribute {attr}={val!r}"

    config = getattr(model_or_config, "config", model_or_config)
    fn, where = scoring_function_from(config)
    if fn in ("softmax", "sigmoid"):
        return fn, f"{where} ({fn})"

    # Check if any discovered router submodule carries e_score_correction_bias (e.g. DeepSeek-V3 style)
    if hasattr(model_or_config, "named_modules"):
        for mod_name, mod in discover_router_modules(model_or_config):
            if hasattr(mod, "e_score_correction_bias") and getattr(mod, "e_score_correction_bias") is not None:
                return "sigmoid", f"router module {mod_name!r} carries e_score_correction_bias"
        # Standard MoE models with discovered routers and no sigmoid marker default to softmax
        if discover_router_modules(model_or_config):
            return "softmax", "discovered MoE router module(s) without sigmoid/bias-balanced markers (default softmax)"

    return "unknown", "no router scoring_func or router module found"


def softmax_nullspace_energy(weight: torch.Tensor) -> dict[str, float]:
    """Measure the fraction of Frobenius energy in a Softmax router's common-mode nullspace ``1_E w_bar^T`` (issue #1165).

    For ``W_r`` of shape ``(E, d)``, decomposes ``W_r = W_r^perp + 1_E w_bar^T`` where ``w_bar = mean(W_r, dim=0)``.
    Because Softmax is shift-invariant across experts, ``1_E w_bar^T x`` cancels identically for every input ``x``.
    """
    if weight.ndim != 2 or weight.shape[0] < 2:
        raise ValueError(f"router weight must be 2D with at least 2 experts, got shape {tuple(weight.shape)}")
    w = weight.detach().to(torch.float32)
    w_bar = w.mean(dim=0, keepdim=True)
    w_null = w_bar.expand_as(w)
    w_perp = w - w_null
    total_sq = float((w * w).sum().item())
    null_sq = float((w_null * w_null).sum().item())
    perp_sq = float((w_perp * w_perp).sum().item())
    if total_sq <= 0.0:
        return {
            "nullspace_energy_fraction": 0.0,
            "orthogonal_energy_fraction": 0.0,
            "total_frobenius_sq": 0.0,
        }
    return {
        "nullspace_energy_fraction": null_sq / total_sq,
        "orthogonal_energy_fraction": perp_sq / total_sq,
        "total_frobenius_sq": total_sq,
    }


def project_softmax_router_nullspace(
    weight: torch.Tensor,
    *,
    router_kind: str = "softmax",
    bias: torch.Tensor | None = None,
    corpus_mean: torch.Tensor | None = None,
    mean_source: str = "corpus_balanced",
    preserve_bias_free: bool = False,
) -> dict[str, Any]:
    """Project a Softmax router weight onto its zero-sum subspace ``W_r^perp`` with optional Eq. 9 corpus centering (issue #1165).

    - **Refuses non-Softmax routers** (e.g. ``router_kind='sigmoid'``): in bias-balanced Sigmoid routers,
      ``1_E w_bar^T`` is not a nullspace and removing it flips expert rankings (arXiv:2612.14224, Eq. 13).
    - **Refuses per-document mean centering**: when ``corpus_mean`` is supplied, ``mean_source`` must be one of
      ``VALID_MEAN_SOURCES`` (multi-domain balanced corpus statistics ``mu_hat_l``); subtracting a per-document mean
      collapses code/math PPL ~4x (arXiv:2612.14224).
    - When ``corpus_mean`` is supplied, computes the function-preserving bias shift ``b_0 = (bias or 0) + W_r^perp @ mu_hat_l``
      so ``W_r^perp (x - mu_hat_l) + b_0 == W_r^perp x + bias`` (exact Softmax parity). If ``preserve_bias_free=True``
      and ``bias is None``, records the constraint that ``b_0`` cannot be absorbed into a ``bias=False`` checkpoint.
    """
    kind = str(router_kind).strip().lower()
    if kind != "softmax":
        raise ValueError(
            f"Softmax nullspace projection is forbidden for router_kind={router_kind!r}: "
            "in bias-balanced Sigmoid routers, the common mode 1_E w_bar^T is NOT a nullspace and removing it "
            "flips expert rankings (arXiv:2612.14224, Eq. 13; issue #1165)"
        )
    if weight.ndim != 2 or weight.shape[0] < 2:
        raise ValueError(f"router weight must be 2D with at least 2 experts, got shape {tuple(weight.shape)}")

    if corpus_mean is not None:
        if mean_source not in VALID_MEAN_SOURCES:
            raise ValueError(
                f"mean_source={mean_source!r} is refused for router centering: subtracting per-document or "
                "single-domain means collapses code/math PPL (~4x); supply multi-domain balanced corpus statistics "
                f"with mean_source in {sorted(VALID_MEAN_SOURCES)} (arXiv:2612.14224, issue #1165)"
            )
        if corpus_mean.ndim != 1 or corpus_mean.shape[0] != weight.shape[1]:
            raise ValueError(
                f"corpus_mean must have shape ({weight.shape[1]},), got {tuple(corpus_mean.shape)}"
            )

    energy = softmax_nullspace_energy(weight)
    w_f32 = weight.detach().to(torch.float32)
    w_perp_f32 = w_f32 - w_f32.mean(dim=0, keepdim=True)
    w_perp = w_perp_f32.to(dtype=weight.dtype, device=weight.device)

    bias_out: torch.Tensor | None = bias.detach().clone() if bias is not None else None
    bias_delta: torch.Tensor | None = None
    weight_only_preserves = True
    bias_free_constraint: str | None = None

    if corpus_mean is not None:
        mu_f32 = corpus_mean.detach().to(device=weight.device, dtype=torch.float32)
        b_shift_f32 = w_perp_f32 @ mu_f32
        b_shift_f32 = b_shift_f32 - b_shift_f32.mean()
        bias_delta = b_shift_f32.to(dtype=weight.dtype, device=weight.device)
        if bias_out is not None:
            bias_out = (bias_out.to(torch.float32) + b_shift_f32).to(dtype=bias.dtype, device=bias.device)
        else:
            if preserve_bias_free:
                weight_only_preserves = float(b_shift_f32.abs().max().item()) <= 1e-7
                bias_free_constraint = (
                    "checkpoint router has bias=False: Eq. 9 centering W_r^perp(x - mu_hat) + b_0 requires "
                    "storing b_0 = W_r^perp @ mu_hat separately or enabling router bias; exporting weight-only "
                    "without b_0 changes logits (issue #1165)"
                )
            else:
                bias_out = bias_delta

    return {
        "weight": w_perp,
        "bias": bias_out,
        "bias_delta": bias_delta,
        "corpus_mean": corpus_mean.detach().clone() if corpus_mean is not None else None,
        "mean_source": mean_source if corpus_mean is not None else None,
        "energy": energy,
        "router_kind": "softmax",
        "weight_only_preserves_function": weight_only_preserves,
        "bias_free_constraint": bias_free_constraint,
    }


def zero_sum_grad_hook(grad: torch.Tensor) -> torch.Tensor:
    """Gradient hook keeping Softmax router updates inside the zero-sum subspace (0% nullspace drift; issue #1165)."""
    if grad.ndim != 2:
        return grad
    return grad - grad.mean(dim=0, keepdim=True)


def _router_layer_index(name: str, fallback: int) -> int:
    m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else fallback


def router_layer_weights(
    router_module_names: list[str] | tuple[str, ...],
    *,
    schedule: str = "uniform",
    early_weight: float = 2.0,
    mid_weight: float = 1.0,
    late_weight: float = 0.5,
    protect_late_third: bool = False,
) -> dict[str, float]:
    """Compute per-router learning-rate/importance weights emphasizing early 1/3 layers (arXiv:2612.12529, issue #1165).

    Early routing errors cascade through downstream routers (freezing downstream routers cuts damage 31-44%).
    - ``schedule='uniform'``: weight 1.0 on all layers (or 0.0 on late 1/3 when ``protect_late_third=True``).
    - ``schedule='early_third'``: ``early_weight`` on the first 1/3 of layers, ``mid_weight`` on the middle 1/3,
      and ``0.0`` (if ``protect_late_third=True``) else ``late_weight`` on the final 1/3.
    """
    if schedule not in ROUTER_LAYER_SCHEDULES:
        raise ValueError(f"schedule must be one of {ROUTER_LAYER_SCHEDULES}, got {schedule!r} (issue #1165)")
    for label, val in (("early_weight", early_weight), ("mid_weight", mid_weight), ("late_weight", late_weight)):
        if val < 0.0:
            raise ValueError(f"{label} must be >= 0, got {val!r}")
    names = list(router_module_names)
    if not names:
        return {}
    indexed = sorted((( _router_layer_index(n, i), i, n) for i, n in enumerate(names)))
    n = len(indexed)
    early_end = max(1, n // 3)
    late_start = max(early_end, n - max(1, n // 3)) if n >= 3 else n

    weights: dict[str, float] = {}
    for rank, (_, _, name) in enumerate(indexed):
        is_early = rank < early_end
        is_late = rank >= late_start
        if schedule == "uniform":
            w = 0.0 if (protect_late_third and is_late) else 1.0
        else:
            if is_early:
                w = float(early_weight)
            elif is_late:
                w = 0.0 if protect_late_third else float(late_weight)
            else:
                w = float(mid_weight)
        weights[name] = w
    return weights
