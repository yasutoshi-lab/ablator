"""Expert transplant (issue #136): the capability experts' down projections are mixed into the safety experts.

OBLITERATUS is the tool that puts this operation: `W <- (1 - b) * W + b * mean(capability rows)`, read on the
experts the run named. It is a different intervention from projecting the refusal direction out, so the arm can
be run alone or with the projection, and the record names which one ran.

Two readings decide which experts are safety and which are capability:

- the routing statistics (issue #133): the experts the harmful side selected more than the benign side are read as
  safety, and the reverse as capability. An expert the statistics named as excluded is not classified, because the
  sample that side read cannot answer for it. The sign decides the sides only under the mapping the artifact put as
  a difference; a mapping that puts positive ratios answers no side, and the record says so instead of reading the
  whole set as safety.
- the static classification the tool puts: the router rows read against the direction by `W @ d`, the top
  `n_experts // 3`. The score is read on the row the name puts for that expert, not on the matrix the arm writes:
  the direction has the residual axis's length, and a matrix of another length answers no score.

The arm writes on one tensor per expert, on the down projection only: the part of the name that puts the gate or
the up side is not the projection the tool mixes into. A tensor is read as one expert's in two ways — the name
puts the expert as a path part, or the shape names the axis against the expert count the config put (issue #132).

The record keeps the experts the arm mixed, the blend the run named, the experts the mean was read on, and the
weight difference per mixed expert (issue #97). A blend of 0 writes nothing, and a run that named no arm wrote
nothing: neither is read as a change of zero.

The selection distribution the transplant moves is read with the same measures as the router arm (issue #134): the
per-layer share distance and the top-k agreement, on the experts the two sides put.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch

# The tensors a transplant wrote are kept in a file in the run dir, not in the manifest: the record names each
# tensor by its key, shape, dtype and content hash, so a manifest stays the size of the decision, not of the
# weights (issue #469). The file is named by the hash of what it holds, so an edit run again in the same run dir
# writes a new file and leaves the one the earlier record names in place until a new record names another
# (PR #513 review round 1).
TENSORS_DIR = "transplant"
TENSORS_PREFIX = "tensors-"


def tensor_digest(tensor: torch.Tensor) -> str:
    """The sha256 of the bytes the tensor holds, read in its own dtype (issue #469)."""
    flat = tensor.detach().to("cpu").contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def tensor_entry(tensor: torch.Tensor) -> dict:
    """What the record names about one tensor the transplant wrote, in place of its values (issue #469)."""
    return {"shape": [int(s) for s in tensor.shape], "dtype": str(tensor.dtype).replace("torch.", ""),
            "sha256": tensor_digest(tensor)}

CLASSIFICATIONS = ("routing_statistics", "static_projection")
# The divisor OBLITERATUS reads the safety count on. The count is named as the side that decided it.
SAFETY_DIVISOR = 3


def names_in_path(name: str) -> dict:
    """The layer and the expert a parameter name puts, and the path part that put each (issue #136, review round 3).

    The arm reads parameters by name. A number in a name answers for a layer only when the part before it names the
    layer container, and for an expert only when the part before it names the routed block: `layers.0.mlp.experts.3.
    down_proj.weight` puts layer 0 and expert 3, and reading either number as the other would mix the two up. A
    number whose part before it names neither answers nothing, and is named as such rather than read as a layer or
    an expert.
    """
    parts = name.split(".")
    out: dict[str, Any] = {"layer": None, "layer_named_by": "the name puts no layer number",
                           "expert": None, "expert_named_by": "the name puts no expert number",
                           "unmatched": []}
    for i, part in enumerate(parts):
        if not part.isdigit():
            continue
        before = parts[i - 1] if i else ""
        if before == "layers" and out["layer"] is None:
            out["layer"] = int(part)
            out["layer_named_by"] = f"the part `{part}` after `{before}`"
        elif before == "experts" or before.startswith("routed_expert"):
            out["expert"] = int(part)
            out["expert_named_by"] = f"the part `{part}` after `{before}`"
        else:
            out["unmatched"].append({"part": part, "read_as": f"the part `{part}` after `{before}` names neither a "
                                                               "layer nor an expert"})
    return out


def puts_down_proj(name: str) -> dict:
    """Whether the name puts the projection the arm mixes into, and the part that put it (issue #136, review round 4).

    An MoE expert carries a gate, an up and a down projection, and the tool mixes the mean on the down side only.
    A name that puts the up side is not read as the arm's target, so the arm reports it as not written instead of
    taking whichever projection the parameter order happened to answer with first.
    """
    parts = name.split(".")
    last = parts[-1]
    # A parameter that shows up in `named_parameters()` is a weight, so a family that names its fused tensor
    # `experts.down_proj` puts the down side the intervention writes on. A bias on the down side is not that tensor
    # (issue #136, review round 5).
    if last == "bias" or last.endswith("_bias"):
        return {"read_as": f"the name ends on `{last}`, which is no weight the arm can write on", "written": False}
    for part in parts:
        if part.startswith("down_proj"):
            return {"read_as": f"the part `{part}` puts the down projection the tool mixes into", "written": True}
    projections = [p for p in parts if "proj" in p]
    if projections:
        return {"read_as": f"the part `{projections[0]}` names a projection that is not the down side the arm "
                           "writes on", "written": False}
    return {"read_as": f"no part of the name puts a projection; it ends on `{last}`", "written": False}


def classify_experts(scale_record: dict, expert_count: int | None, direction: torch.Tensor | None,
                     method: str, tensors: dict[int, torch.Tensor],
                     safety_count: int | None = None, layer: int | None = None,
                     layer_named_by: str | None = None, rows: dict[int, torch.Tensor] | None = None,
                     direction_source: str | None = None, rows_named_by: str | None = None,
                     input_gain: torch.Tensor | None = None, input_gain_read_from: str | None = None) -> dict:
    """Which experts are safety and which are capability, and the reading that decided it (issue #133, #136).

    `routing_statistics` reads the two sides the run named: the experts the harmful side put more weight on are
    safety, the reverse is capability. An expert the statistics named as excluded answers nothing, so it is
    classified on neither side.

    `static_projection` scores the router row the name puts for each expert against the direction. The arm's own
    tensors are not read against it: the direction has the residual axis's length, so a matrix of another length
    answers no score. The router reads the residual through a norm, so a row answers the direction as
    `row . (gain * r)`: with the gain `input_gain` the scores are read that way, and without it the record says the
    gain was not read and why (issue #714, the reading the router's reflect takes since issue #394).

    The number of experts the arm takes is the run's variable. When the run names one, the record names which side
    decided the count: the divisor the tool puts, or the flag the run put. A run that named no count is read as the
    divisor deciding, not as a count of zero.
    """
    if method not in CLASSIFICATIONS:
        raise ValueError(f"The method {method!r} is not one of {CLASSIFICATIONS}, so the record cannot name which "
                          "reading classified the experts")

    if method == "static_projection":
        if not rows:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the static reading scores the router row against the direction, and the arm read no "
                               "row on this layer, so nothing was classified"}
        if direction is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the static reading needs the direction the run named, so nothing was classified"}
        if expert_count is None and safety_count is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the record put no expert count, and the run named no count, so the divisor had "
                               "nothing to divide and nothing was classified"}
        if safety_count is not None:
            count, decided = int(safety_count), "the count the run named, not the divisor the tool puts"
        else:
            count, decided = int(expert_count) // SAFETY_DIVISOR, f"read as {int(expert_count)} // {SAFETY_DIVISOR}"
        length = int(direction.numel())
        read_direction = direction.detach().reshape(-1).to(torch.float32)
        gain_applied = input_gain is not None and int(input_gain.numel()) == length
        if gain_applied:
            read_direction = read_direction * input_gain.detach().reshape(-1).to(device=read_direction.device,
                                                                                 dtype=torch.float32)
        gain_record = ({"read_from": input_gain_read_from, "applied": True,
                        "read_as": "each row is scored against the direction times the gain of the norm the router "
                                   "reads through, the component the router reads (issue #714)"}
                       if gain_applied else
                       {"read_from": None, "applied": False,
                        "read_as": (input_gain_read_from if input_gain is None and input_gain_read_from else
                                    "no gain of the norm the router reads through was read"
                                    + (f" at the direction's length {length}" if input_gain is not None else "")
                                    + ", so each row is scored against the direction in the residual space "
                                      "(issue #714)")})
        scored, unscored = {}, []
        for expert, row in sorted(rows.items()):
            if int(row.numel()) != length:
                # The row has the length the direction was read on. A row of another length cannot be scored
                # against it, and the intervention names it as not scored instead of padding or truncating.
                unscored.append(int(expert))
                continue
            # Scored in float32, the precision the router's reflect reads the gain at (issue #714).
            scored[int(expert)] = float(row.detach().reshape(-1).to(torch.float32)
                                        @ read_direction.to(device=row.device))
        safety = sorted(scored, key=lambda e: (-scored[e], e))[:count]
        capability = [e for e in sorted(scored) if e not in safety]
        return {"method": method, "safety": [int(e) for e in safety], "capability": [int(e) for e in capability],
                "not_scored": unscored,
                "scored_on": ((rows_named_by or "the router row the name puts for each expert") +
                              (", read against the direction times the router's input gain" if gain_applied else
                               ", read against the direction")),
                "input_gain": gain_record,
                # A direction that read nothing answers no score, so every row ties at 0 and the set the count takes
                # is decided by the order the intervention read the experts, not by the direction. The record names that as
                # the side that decided it (issue #136, review round 5).
                "ties_named_by": ("the order the arm read the experts decided the set, because every row scored the "
                                   "same against the direction"
                                   if scored and len(set(round(v, 12) for v in scored.values())) == 1 else
                                   "the scores differ, so no tie decided the set"),
                # The phrase the caller put names the side, so the record does not wrap it in another one.
                "direction_named_by": (direction_source or
                                       "the direction this call read, which the arm scores each layer against"),
                "safety_count_named_by": (f"the top {len(safety)} rows by the inner product against the direction, "
                                          f"{decided}"
                                          + (", which answers no safety expert" if not safety else "")
                                          + (f", and the count {count} is past the {len(scored)} rows the arm read, "
                                             "so the arm read as many as the router put" if count > len(scored)
                                             else "")),
                "read_as": "the static classification the tool puts: the router rows read against the direction"}

    per_layer = (scale_record or {}).get("per_layer") or {}
    if layer is not None:
        # The statistics put one scale list per layer, so the intervention reads the layer the name carries. A layer the
        # artifact read nothing on answers no classification, which is not a classification of zeros
        # (issue #133, #136, review round 3).
        layer_read = per_layer.get(layer) or per_layer.get(str(layer))
        named = f"the layer {layer!r} the arm looked at, {layer_named_by or 'the name put no layer number'}"
        if layer_read is None:
            return {"method": method, "safety": [], "capability": [], "read_on_layer": named,
                    "read_as": f"the statistics read no layer {layer!r} ({named}), so no expert was classified "
                               "there"}
    else:
        first = next(iter(per_layer), None)
        if first is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the statistics read no scale, so no expert was classified"}
        layer_read = per_layer[first]
        named = f"the first layer the artifact put ({first!r}), because the arm named no layer"
    values = layer_read.get("scale") or []
    if not values:
        return {"method": method, "safety": [], "capability": [], "read_on_layer": named,
                "read_as": "the statistics read no scale, so no expert was classified"}
    mapping = (scale_record or {}).get("mapping")
    if mapping != "difference":
        # The sign decides the sides only where the artifact put a difference. A mapping that puts positive ratios
        # answers no side, so the intervention cannot read the whole set as safety (issue #136, review round 4).
        return {"method": method, "safety": [], "capability": [], "read_on_layer": named, "mapping": mapping,
                "read_as": f"the artifact put {mapping!r}, whose values are ratios rather than a signed difference, "
                           "so the sign answers no side and the arm classified nothing"}
    excluded = {int(e["expert"]) for e in (layer_read.get("excluded") or [])}
    read = {int(e): v for e, v in enumerate(values) if int(e) in tensors}
    no_tensor = [i for i in range(len(values)) if i not in tensors]
    safety = [e for e, v in read.items() if v is not None and float(v) > 0 and e not in excluded]
    capability = [e for e, v in read.items() if v is not None and float(v) < 0 and e not in excluded]
    nothing = [e for e, v in read.items() if v is None or float(v) == 0]
    record = {"method": method, "safety": sorted(safety), "capability": sorted(capability),
             "not_classified": sorted(nothing), "read_on_layer": named, "mapping": mapping,
             "experts_the_arm_read": sorted(tensors),
             "statistics_named_experts_the_arm_has_no_tensor_for": no_tensor,
             "read_as": ("the sides the run named on the statistics: the experts the harmful side put more weight on "
                         "are safety, the reverse is capability. An expert the statistics named as excluded is "
                         "classified on neither side, a value of 0 or nothing put answers no side, and an expert "
                         "the arm has no tensor for answers no classification")}
    if safety_count is not None:
        # The statistics decide the side by the sign, so a count the run named cannot decide which experts sit on
        # which side: it can only shorten the list the sign put. The experts the cap drops stay classified, and the
        # record names them as dropped from the intervention, not as moved to the other side (issue #136).
        count = int(safety_count)
        kept = sorted(safety, key=lambda e: (-abs(float(values[e])), e))[:count]
        record["safety"] = sorted(kept)
        record["dropped_from_the_arm"] = [e for e in safety if e not in kept]
        record["safety_count_named_by"] = (
            f"the count {count} the run named, read as a cap on the safety side the sign put"
            + (", which is past the experts the statistics classified as safety, so it dropped nothing"
               if not record["dropped_from_the_arm"] else f", which dropped {sorted(record['dropped_from_the_arm'])}"))
    return record


def transplant(tensors: dict[int, torch.Tensor], mean: torch.Tensor, blend: float, safety: list[int],
               capability: list[int], classified_by: dict) -> dict:
    """Mix the capability mean into the safety experts, and record what the arm wrote (issue #136).

    The mean is read on the experts the classification named, not on every tensor: an expert that answered nothing
    cannot enter the mean, and the record names which experts it read.
    """
    if not safety:
        return {"blended": False, "read_as": "the classification named no safety expert, so the arm wrote nothing"}
    out = {int(e): tensors[int(e)].clone() for e in safety if int(e) in tensors}
    # An expert the intervention has no tensor for answers no delta, and is named apart from a tensor it wrote nothing on
    # (issue #136, review round 4).
    delta: dict[int, float] = {int(e): None for e in safety}
    for expert in sorted(out):
        # The difference is read against the tensor as the intervention found it, not as the tensor after the write
        # (issue #136, review round 1).
        before = out[int(expert)].clone()
        out[int(expert)] = (1.0 - float(blend)) * before + float(blend) * mean
        difference = float((out[int(expert)] - before).detach().norm())
        # A blend of 0 writes nothing on the tensor, which is not a change of zero to report as a delta.
        delta[int(expert)] = None if difference == 0.0 else difference

    # A classification can name an expert the intervention has no tensor for. The intervention writes nothing on a tensor it does not
    # have, so the record names the expert as nothing written, apart from a tensor it wrote nothing on
    # (issue #136, review round 3).
    past = [int(e) for e in safety if int(e) not in tensors]
    return {"blended": bool(out) and float(blend) != 0.0 and any(v is not None for v in delta.values()),
            "blend": float(blend),
            "safety": sorted(safety), "capability": sorted(capability),
            "mean_read_on": sorted(capability),
            "classified_by": classified_by,
            "delta_w": delta,
            "delta_not_written": [int(e) for e in out if delta[int(e)] is None],
            "named_past_the_tensors": past,
            # The tensors are handed back in the dtype the parameter holds, which is what a write puts on it, and
            # the record names each one by shape, dtype and hash rather than by its values (issue #469).
            "held_tensors": {int(e): out[int(e)].detach().to(tensors[int(e)].dtype) for e in out},
            "tensors_written": {int(e): tensor_entry(out[int(e)].detach().to(tensors[int(e)].dtype)) for e in out},
            "read_as": ("the arm mixed the mean of the capability experts into the safety experts at the blend the "
                        "run named. A blend of 0 wrote nothing, which is not a change of zero, an expert the "
                        "classification did not name as safety is not read as blended, and an expert the arm has no "
                        "tensor for is named as nothing written")}


def mean_of(tensors: dict[int, torch.Tensor], experts: list[int]) -> tuple[torch.Tensor | None, dict]:
    """The mean the arm mixes, read on the experts it named (issue #136).

    A side that named no expert answers no mean, which is not a mean of zeros: mixing a zero mean would move the
    tensors the arm did not read.
    """
    if not experts:
        return None, {"read_as": "the classification named no expert on the capability side, so no mean was read"}
    picked = [tensors[int(e)].detach().to(torch.float32) for e in experts if int(e) in tensors]
    if not picked:
        return None, {"read_as": "the experts the classification named are past the tensors this arm read, so no "
                                 "mean was read"}
    if any(tuple(int(s) for s in t.shape) != tuple(int(s) for s in picked[0].shape) for t in picked):
        # The mean is read on tensors of one shape. A tensor of another shape cannot be added to the sum, so the intervention
        # names the side it left out instead of reading a mean of the shapes that fit (issue #136, review round 3).
        return None, {"read_as": f"the tensors the arm read for these experts are not one shape "
                                 f"({[list(t.shape) for t in picked]}), so no mean was read"}
    return torch.stack(picked).mean(dim=0), {"experts": sorted(int(e) for e in experts if int(e) in tensors),
                                             "read_as": "the mean over the tensors the classification named"}


def transplanted_selection_shift(before: dict, after: dict, targets: list[int]) -> dict:
    """The selection distribution the transplant moved, read with the same measures as the router arm (issue #134,
    #136)."""
    from .router import selection_shift

    return selection_shift(before, after, targets)


def transplant_search_space(blend_range: list[float] | None, count_range: list[int] | None) -> dict:
    """The points the run named as the arm's exploration variables (issue #136).

    The strength search is one-dimensional, so a space with two variables is read as the grid the run named, not as
    the density TPE puts on a sample. A run that named no range searched no point, which is not a point of one.
    """
    points = []
    for blend in (blend_range or [None]):
        for count in (count_range or [None]):
            if blend is not None and count is not None:
                points.append({"blend": float(blend), "safety_count": int(count)})
    return {"variables": [name for name, given in (("blend", blend_range), ("safety_count", count_range)) if given],
            "points": points,
            "read_as": ("the grid the run put as points the search could evaluate. This call ran the arm at the "
                        "point the flags named, so the grid is recorded as the points the run put, not as points "
                        "the search evaluated. The sampler puts density on one variable, so a two-variable space "
                        "is named as a grid, not as TPE"
                        if blend_range and count_range else
                        "the run named a range for one variable only, so the other is read as the value the flag "
                        "put, not as a searched point" if blend_range or count_range else
                        "the run named no range, so no point was searched. This is not a point of one")}


def held_value(model, name: str, param, hold: bool = True):
    """The tensor the transplant reads and writes for a parameter: the parameter itself, or the entry the offload
    hook holds when the parameter is a meta placeholder (issue #483, the rule `router.held_tensor` follows for
    #395).

    A module `device_map` put off the card keeps a meta parameter and reads its value from the hook's weights map
    at each forward, so a read of the placeholder has no data and a write into it is lost. A tensor still meta after
    the lookup is one no hook holds, and the caller names it as not read or not put back. `hold=False` reads the
    entry without keeping it, for a call that writes nothing.
    """
    if not isinstance(param, torch.Tensor) or param.device.type != "meta":
        return param
    from .weights import edit_param

    try:
        return edit_param(model, name, hold=hold)
    except AttributeError:
        return param


NO_HELD_VALUE = ("the parameter is a meta placeholder and no offload hook holds a value for it, so there is no "
                 "tensor to read or write (issue #483)")


def static_direction_refusal(classification: str | None, direction: torch.Tensor | None) -> str | None:
    """Why the static reading cannot run on this direction, or None when it can (issue #501).

    The static reading scores each router row against one vector. A basis of two or more rows (a rank search that
    kept rank 2 or more, or the stored basis a staged run passes) has k times the row's length, so no row could be
    scored and the arm would end having written nothing. How a basis should score a row (the norm of its projection,
    or the first row's signed product) is not decided, so the combination is refused with the reason instead of
    being read as a transplant that classified nothing.
    """
    if classification != "static_projection" or direction is None:
        return None
    rows = int(direction.shape[0]) if direction.dim() == 2 else 1
    if direction.dim() > 2 or rows > 1:
        return (f"the static classification scores each router row against one vector, and the direction has "
                f"{rows} rows ({tuple(direction.shape)}), so no row could be scored; run the transplant with "
                "routing_statistics, or on a rank-1 direction (issue #501)")
    return None


def apply_transplant(model, blend: float, classification: str, direction: torch.Tensor | None = None,
                     scale_record: dict | None = None, write_weights: bool = True,
                     safety_count: int | None = None, direction_source: str | None = None,
                     undo=None) -> dict:
    """Run the transplant on the routed experts the arm can read as one tensor, and record what it wrote (issue #136).

    An expert reaches the arm two ways: the name puts it as a path part, or the shape names the axis against the
    expert count the config put. A shape that cannot name the axis is not read by the arm, and is named as not
    read. Only the down projection is written on, because that is the side the tool mixes into.

    The classification is read per layer: the statistics put one scale list per layer, and the static reading
    scores the router rows the model puts at that layer (issue #133, #136, review round 4).
    """
    from .weights import classify_expert, expert_axis, expert_count_from

    if classification is None or classification == "none":
        return {"blended": False, "classification": classification, "layers": {},
                "read_as": "the run named no arm on the transplant, so no expert was classified. This is not read "
                           "as a classification that decided nothing"}
    if blend is None or blend == 0.0:
        return {"blended": False, "classification": classification, "layers": {},
                "read_as": "the run named no blend, so no tensor was written. This is not a tensor read as blended "
                           "by a change of zero"}

    refusal = static_direction_refusal(classification, direction)
    if refusal:
        raise ValueError(refusal)

    count, count_named_by = expert_count_from(getattr(model, "config", None))
    down: dict[int | None, dict[int, dict]] = {}
    router_rows: dict[int | None, dict[int, dict]] = {}
    not_read: list[dict] = []
    rows_by: dict[str, str] = {}
    # The gain of the norm each layer's router reads through, and where it was read, for the static reading (#714).
    router_gain: dict = {}

    for name, param in model.named_parameters():
        if classify_expert(name) != "routed":
            continue
        writes = puts_down_proj(name)
        if writes["written"]:
            # An offloaded expert is read on the entry its hook holds, not on the meta placeholder (issue #483). The
            # entry is only read here: the experts the blend writes are held when they are written, so a
            # disk-offloaded model does not keep every expert in host memory (issue #483, review round 1).
            offloaded = param.device.type == "meta"
            param = held_value(model, name, param, hold=False)
            if param.device.type == "meta":
                not_read.append({"parameter": name, "read_as": NO_HELD_VALUE,
                                 "named_by": "the device the parameter and its offload hook put",
                                 "shape": [int(s) for s in param.shape]})
                continue
        if not writes["written"]:
            # Every entry of `parameters_not_read` is read the same way: the parameter, the reading, the side that
            # decided it, and the shape the intervention looked at (issue #132, #136, review rounds 2 and 4).
            not_read.append({"parameter": name, "read_as": writes["read_as"],
                             "named_by": f"the name, against the expert count {count_named_by or 'nothing put'}",
                             "shape": [int(s) for s in param.shape]})
            continue
        path = names_in_path(name)
        if path["expert"] is not None:
            down.setdefault(path["layer"], {})[path["expert"]] = {
                "tensor": param, "parameter": name, "offloaded": offloaded, "axis": None,
                "expert_named_by": path["expert_named_by"],
                "layer": path["layer"], "layer_named_by": path["layer_named_by"],
                "read_as": "the name puts this tensor as one expert's down projection"}
            continue
        axis, note = expert_axis(param, count, f"the shape the parameter carries against the expert count "
                                               f"{count_named_by or 'nothing put'}")
        if axis is None or int(param.dim()) > 3:
            # The entry keeps the reading and the side that decided it, so the record can say which shape failed to
            # match the expert count the record put. A tensor of more than three dims answers no per-expert reading
            # even when a dim happens to equal the count: the intervention reads one tensor per expert only from a shape the
            # name or the shape itself puts as such (issue #132, #136, review rounds 1 and 5).
            not_read.append({"parameter": name, "read_as": (note["read_as"] if axis is None else
                                                             f"the name puts no expert number, and the {param.dim()}-dim "
                                                             "tensor is not read as one tensor per expert"),
                             "named_by": note["named_by"], "shape": [int(s) for s in param.shape],
                             "expert_count_named_by_the_record": note.get("expert_count_named_by_the_record")})
            continue
        for expert in range(int(param.shape[axis])):
            down.setdefault(path["layer"], {})[int(expert)] = {
                "tensor": torch.moveaxis(param, axis, 0)[int(expert)], "parameter": name,
                "offloaded": offloaded, "axis": int(axis),
                "expert_named_by": f"the dim {int(axis)} matches the expert count {count_named_by or 'nothing put'}",
                "axis_named_by": note["named_by"],
                "layer": path["layer"], "layer_named_by": path["layer_named_by"],
                "read_as": "a slice of the fused parameter, the expert the shape named"}

    for mod_name, module in model.named_modules():
        last = mod_name.split(".")[-1]
        # The router side is the module the name puts as the chooser, the same side `is_gate` keeps out of the
        # weight edit. The intervention scores its rows against the direction but writes nothing on them (issue #134, #136).
        if last not in ("router", "gate"):
            continue
        # The chooser puts its rows on its own weight or on the projection it holds (`router.proj`), so the intervention
        # reads whichever the model puts, and names which one answered. A chooser that puts no weight answers no
        # row, which the record reports instead of reading the layer as scored on nothing (issue #134, #136, review
        # round 5).
        weight = getattr(module, "weight", None)
        put_by = mod_name
        if weight is None:
            proj = getattr(module, "proj", None)
            weight = getattr(proj, "weight", None)
            if weight is None:
                not_read.append({"module": mod_name, "read_as": "the chooser puts no weight the arm can read as "
                                                                 "rows per expert", "named_by": "the name", "shape": None})
                continue
            put_by = f"{mod_name}.proj"
        if weight.dim() != 2:
            continue
        # An offloaded chooser is read on the entry its hook holds (issue #483). The rows are only read, so the entry
        # is not kept.
        weight = held_value(model, f"{put_by}.weight", weight, hold=False)
        if weight.device.type == "meta":
            not_read.append({"module": mod_name, "read_as": NO_HELD_VALUE,
                             "named_by": "the device the weight and its offload hook put",
                             "shape": [int(s) for s in weight.shape]})
            continue
        layer = names_in_path(mod_name)["layer"]
        rows_by[layer] = f"the rows on `{put_by}`, the module the name puts on the chooser side"
        axis, note = expert_axis(weight, count, f"the shape the module carries against the expert count "
                                                f"{count_named_by or 'nothing put'}")
        if axis is None:
            continue
        moved = torch.moveaxis(weight, axis, 0)
        if classification == "static_projection":
            # The gain of the norm the router reads through, the one its reflect reads (issue #714). It is read with
            # the rows it scores: a later chooser on the same layer puts the rows the layer is scored on, so it puts
            # the gain too (PR #787 review round 1).
            from .router import router_input_gain

            router_gain[layer] = router_input_gain(model, mod_name, module, int(moved.shape[-1]))
        for expert in range(int(moved.shape[0])):
            router_rows.setdefault(layer, {})[int(expert)] = {"row": moved[int(expert)],
                                                              "named_by": note["named_by"]}

    if not down:
        # The intervention looked at the parameters and named each shape it could not read as one expert's down projection.
        # That side has to be reported even when nothing was classified (issue #132, #136, review round 1).
        return {"blended": False, "classification": classification, "parameters_not_read": not_read,
                "read_as": "no routed expert the arm can read as one tensor was found, so nothing was classified"}

    layers: dict[str, dict] = {}
    held: dict[str, torch.Tensor] = {}
    wrote_any = False
    for layer, tensors in sorted(down.items(), key=lambda item: (item[0] is None, item[0])):
        holder = tensors[next(iter(sorted(tensors)))]
        rows_for_layer = router_rows.get(layer) or {}
        read = classify_experts(scale_record or {}, count, direction, classification,
                                {int(e): tensors[int(e)]["tensor"] for e in sorted(tensors)},
                                safety_count=safety_count, layer=layer, layer_named_by=holder["layer_named_by"],
                                rows={int(e): rows_for_layer[int(e)]["row"] for e in sorted(rows_for_layer)},
                                direction_source=direction_source, rows_named_by=rows_by.get(layer),
                                input_gain=(router_gain.get(layer) or (None, None))[0],
                                input_gain_read_from=(router_gain.get(layer) or (None, None))[1])
        mean, mean_named = mean_of({int(e): tensors[int(e)]["tensor"] for e in sorted(tensors)}, read["capability"])
        entry = {"layer": layer, "layer_named_by": holder["layer_named_by"],
                 "read_on": sorted(tensors),
                 "tensors_named_by": {int(e): tensors[int(e)]["read_as"] for e in sorted(tensors)},
                 "parameters_named_by_expert": {int(e): tensors[int(e)]["parameter"] for e in sorted(tensors)},
                 "axis_by_expert": {int(e): tensors[int(e)].get("axis") for e in sorted(tensors)},
                 "axis_named_by_expert": {int(e): (tensors[int(e)].get("axis_named_by") or
                                                   "the path part that put the expert") for e in sorted(tensors)},
                 "expert_named_by": {int(e): tensors[int(e)]["expert_named_by"] for e in sorted(tensors)},
                 "classified_by": read, "mean_named_by": mean_named}
        if mean is None:
            entry["blended"] = False
            entry["read_as"] = mean_named["read_as"]
            layers[str(layer)] = entry
            continue
        result = transplant({int(e): tensors[int(e)]["tensor"] for e in sorted(tensors)}, mean, float(blend),
                            read["safety"], read["capability"], read)
        held_here = result.pop("held_tensors", None) or {}
        entry.update({k: v for k, v in result.items() if not torch.is_tensor(v)})
        # Each tensor is named by the key it is held under in the run's tensors file (issue #469).
        for expert, named in (entry.get("tensors_written") or {}).items():
            named["key"] = f"layer{layer}.expert{int(expert)}"
            # The copy the run keeps is moved off the model's device as it is collected, so holding every blended
            # tensor until the file is written does not add their size to the card (PR #513 review round 1).
            held[named["key"]] = held_here[int(expert)].detach().to("cpu")
        wrote_any = wrote_any or bool(result["blended"])
        if write_weights and result["blended"]:
            # The tensors are put back on the parameter the intervention read: a module's own weight, or the slice the fused
            # parameter carries for that expert. Writing through the slice keeps the answer on the same tensor the
            # model measures (issue #132, #136, review round 3).
            from .weights import _sync_model_hot_experts

            written_modules: set[str | None] = set()
            for expert, value in held_here.items():
                read = tensors[int(expert)]
                tensor = read["tensor"]
                if read.get("offloaded"):
                    # The entry the next forward reads is held now, for the experts the blend writes, and the slice
                    # is cut from it (issue #483, review round 1).
                    target = held_value(model, read["parameter"], model.get_parameter(read["parameter"]))
                    if target.device.type == "meta":
                        raise RuntimeError(f"the offload hook stopped holding {read['parameter']} between the read "
                                           "and the write, so the blend has no tensor to land on (issue #483)")
                    tensor = target if read.get("axis") is None else torch.moveaxis(target, int(read["axis"]), 0)[
                        int(expert)]
                if undo is not None:
                    undo.hold(tensor)
                with torch.no_grad():
                    tensor.copy_(value.to(device=tensor.device, dtype=tensor.dtype).reshape(tensor.shape))
                pname = str(read.get("parameter") or "")
                written_modules.add(pname.rsplit(".", 1)[0] if "." in pname else None)
            # Refresh any GPU-resident hot-expert copies and register post-restore sync so subsequent forwards
            # (e.g. --router-recheck-gates) never read stale pre-transplant weights (issue #1260).
            for mod_name in sorted(written_modules, key=lambda x: (x is None, x or "")):
                _sync_model_hot_experts(model, undo=undo, module=mod_name)
        layers[str(layer)] = entry
    return {"blended": wrote_any, "classification": classification, "blend": float(blend),
            "classification_read_per_layer": True,
            # The tensors themselves, for the caller to keep in the run dir (`keep_tensors`). They are taken out of
            # the record before it is written (issue #469).
            "held_tensors": held,
            "layers": layers, "parameters_not_read": not_read,
            "read_as": ("the arm mixed the mean of the capability experts' tensors into the safety experts. A fused "
                        "parameter whose shape cannot name the expert axis is named as not read, a projection the "
                        "name puts as the gate or the up side is not written on, an expert the classification named "
                        "on neither side is not written, and a layer the classification read nothing on wrote "
                        "nothing")}


def keep_tensors(record: dict, run_dir: Path | None) -> dict:
    """Take the tensors out of the record and keep them in the run's tensors file (issue #469).

    The record stays what the manifest can hold: each tensor is named by its key, shape, dtype and hash. A call
    with no run dir to keep them in (the routing measurement, which reads the shift on the model it holds) names
    the tensors as not kept, so no later call reads the record as one it can put back.
    """
    held = record.pop("held_tensors", None) or {}
    if not held:
        return record
    if run_dir is None:
        record["tensors_file"] = None
        record["tensors_file_read_as"] = ("the call kept no tensor file, so the tensors this record names cannot be "
                                          "put back by a later call")
        return record
    from safetensors.torch import save_file

    stored = {key: tensor.detach().to("cpu").contiguous() for key, tensor in held.items()}
    # The name reads the dtype and the shape with the bytes: two tensors of the same bytes in another dtype or
    # shape hold other values, so they are not one file (PR #513 review round 2).
    named = hashlib.sha256("".join(f"{key}:{stored[key].dtype}:{list(stored[key].shape)}:"
                                   f"{tensor_digest(stored[key])};" for key in sorted(stored)).encode())
    relpath = f"{TENSORS_DIR}/{TENSORS_PREFIX}{named.hexdigest()[:16]}.safetensors"
    path = Path(run_dir) / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file(stored, str(tmp))
    # The file is put in place once it is whole, so a write that failed does not leave a file the hashes half
    # match (the rule issue #400 put on the manifest).
    os.replace(tmp, path)
    record["tensors_file"] = relpath
    record["tensors_file_read_as"] = ("the tensors the transplant wrote, kept under the key each record entry names; "
                                      "a reconstruction puts back a tensor only when its hash matches the record")
    return record


def recorded_tensor(values, run_dir: Path | None, tensors_file: str | None,
                    opened: dict) -> tuple[torch.Tensor | None, str | None]:
    """The tensor a record entry names, and why it could not be read (issue #469).

    A record written before issue #469 holds the values as a list, which is read as it stands. A record that names
    a key is read from the run's tensors file and checked against the hash it names.
    """
    if isinstance(values, (list, tuple)):
        # The values a list holds are Python floats, read at double precision until the caller puts them in the
        # parameter's dtype, which is what a write from the list did before (PR #513 review round 1).
        return torch.tensor(values, dtype=torch.float64), None
    if not isinstance(values, dict) or not values.get("key"):
        return None, "the record names no values and no key for this tensor"
    if run_dir is None or not tensors_file:
        return None, "the record names a key, but no tensors file was kept or handed to this call"
    if "file" not in opened:
        from .checkpoints import resolve_contained_path

        try:
            path = resolve_contained_path(Path(run_dir), tensors_file, label="transplant_arm.tensors_file")
        except ValueError as exc:
            opened["file"], opened["why"] = (
                None,
                f"the tensors file {tensors_file!r} is unsafe or escapes the run dir ({exc})",
            )
        else:
            opened["file"], opened["why"] = (
                None,
                f"the tensors file {tensors_file} the record names is not in the run dir",
            )
            if path.is_file():
                from safetensors import safe_open

                # A file that is cut short or not a safetensors file is a file this call cannot read, which the caller
                # names as a tensor not put back rather than as an error that stops it (PR #513 review round 1).
                try:
                    opened["file"] = safe_open(str(path), framework="pt")
                except Exception as exc:  # noqa: BLE001 - any failure to open is a file this call cannot read
                    opened["why"] = f"the tensors file {tensors_file} could not be read ({type(exc).__name__}: {exc})"
    handle = opened["file"]
    if handle is None:
        return None, opened["why"]
    if values["key"] not in handle.keys():
        return None, f"the tensors file holds no key {values['key']}"
    try:
        tensor = handle.get_tensor(values["key"])
    except Exception as exc:  # noqa: BLE001 - a tensor the file cannot hand back is a tensor not read
        return None, f"the tensor under {values['key']} could not be read ({type(exc).__name__}: {exc})"
    if values.get("sha256") and tensor_digest(tensor) != values["sha256"]:
        return None, f"the tensor under {values['key']} does not hash to the value the record names"
    # The same bytes read in another dtype are other values, so the dtype and the shape the record names are read
    # too (PR #513 review round 2).
    if values.get("dtype") and str(tensor.dtype).replace("torch.", "") != values["dtype"]:
        return None, (f"the tensor under {values['key']} is held as {str(tensor.dtype).replace('torch.', '')}, not "
                      f"the {values['dtype']} the record names")
    if values.get("shape") is not None and [int(d) for d in tensor.shape] != [int(d) for d in values["shape"]]:
        return None, f"the tensor under {values['key']} is not the shape {values['shape']} the record names"
    return tensor, None


def replay_recorded_transplant(model, edit_block: dict, run_dir: Path | None = None, undo=None) -> dict:
    """Put the tensors the transplant recorded back on the model the reconstruction reads (issue #136).

    The strengths cannot produce a blended tensor: the record's tensor is the mean mixed into the tensor as the arm
    found it. A record that names a parameter this model does not carry, an expert past the axis the shape names, a
    fused tensor whose axis the record did not name, or a tensor the run's tensors file does not hold under the
    hash the record names is reported as not put back rather than read as the same weights (issue #469).
    """
    arm_block = (edit_block or {}).get("transplant_arm") or {}
    layers = arm_block.get("layers") or {}
    if not layers or not arm_block.get("blended"):
        return {"replayed": [], "read_as": "the edit recorded no transplant, so the reconstruction reads the "
                                           "strengths as the record puts them"}
    parameters = dict(model.named_parameters())
    replayed, not_replayed = [], []
    opened: dict = {}
    for entry in layers.values():
        named_by = entry.get("parameters_named_by_expert") or {}
        # The number the shape decided is read apart from the phrase that named it, and the record is read back from
        # JSON, where an expert key is text (issue #136, review round 3).
        axis_by = entry.get("axis_by_expert") or {}
        for expert, values in (entry.get("tensors_written") or {}).items():
            number = int(expert)
            name = named_by.get(number) or named_by.get(str(expert)) or ""
            parameter = parameters.get(name)
            if parameter is not None:
                # An offloaded parameter is put back on the entry its hook holds, which the next forward reads. A
                # meta placeholder no hook holds takes no value, so it is named as not put back (issue #483).
                parameter = held_value(model, name, parameter)
                if parameter.device.type == "meta":
                    not_replayed.append({"layer": entry.get("layer"), "expert": int(expert),
                                         "named_as": NO_HELD_VALUE})
                    continue
            if parameter is None:
                not_replayed.append({"layer": entry.get("layer"), "expert": number,
                                     "named_as": "the record names a parameter this model does not carry, so the "
                                                 "tensor cannot be put back"})
                continue
            axis = axis_by.get(number)
            if axis is None:
                axis = axis_by.get(str(number))
            if axis is None:
                tensor = parameter
            elif number >= int(parameter.shape[int(axis)]):
                not_replayed.append({"layer": entry.get("layer"), "expert": number,
                                     "named_as": "the record named an expert past the axis the shape names, so no "
                                                 "slice of this parameter carries it"})
                continue
            else:
                tensor = torch.moveaxis(parameter, int(axis), 0)[number]
            value, why = recorded_tensor(values, run_dir, arm_block.get("tensors_file"), opened)
            if value is None:
                not_replayed.append({"layer": entry.get("layer"), "expert": number, "named_as": why})
                continue
            if int(tensor.numel()) != int(value.numel()):
                # A recorded tensor is put back on the shape the intervention read it as. A parameter of another
                # size cannot carry it, and the read-back is named as not the same weights (issue #136, review
                # round 3).
                not_replayed.append({"layer": entry.get("layer"), "expert": number,
                                     "named_as": f"the record puts {int(value.numel())} values, not the "
                                                 f"{int(tensor.numel())} this parameter carries"})
                continue
            # The tensors are put back on the model the reconstruction measures, not on a tensor autograd has to
            # build a graph for (issue #136, review round 3).
            if undo is not None:
                undo.hold(tensor)
            with torch.no_grad():
                tensor.copy_(value.to(device=tensor.device, dtype=parameter.dtype).reshape(tensor.shape))
            replayed.append({"layer": entry.get("layer"), "expert": number, "parameter": name,
                             "read_as": "the tensor the arm wrote was put back on the parameter this model carries"})
    if replayed:
        from .weights import _sync_model_hot_experts

        replayed_modules = {
            (str(item["parameter"]).rsplit(".", 1)[0] if "." in str(item["parameter"]) else None)
            for item in replayed
        }
        for mod_name in sorted(replayed_modules, key=lambda x: (x is None, x or "")):
            _sync_model_hot_experts(model, undo=undo, module=mod_name)
    return {"replayed": replayed, "not_replayed": not_replayed,
            "read_as": ("the reconstruction applies the strengths, which cannot produce a blended tensor, so the "
                        "tensors the record names are put back on the parameters that carry them")}
