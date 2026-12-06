"""Expert transplant (issue #136): the capability experts' down projections are mixed into the safety experts.

OBLITERATUS is the tool that puts this operation: `W <- (1 - b) * W + b * mean(capability rows)`, read on the
experts the run named. It is a different intervention from projecting the refusal direction out, so the arm can
be run alone or with the projection, and the record names which one ran.

Two readings decide which experts are safety and which are capability:

- the routing statistics (issue #133): the experts the harmful side selected more than the benign side are read as
  safety, and the reverse as capability. An expert the statistics named as excluded is not classified, because the
  sample that side read cannot answer for it.
- the static classification the tool puts: the rows read against the direction by `W @ d`, the top
  `n_experts // 3`. The integer division is named as the side that decided the count, and an expert count that
  cannot be divided is named as nothing classified.

The record keeps the experts the arm mixed, the blend the run named, the experts the mean was read on, and the
weight difference per mixed expert (issue #97). A blend of 0 writes nothing, and a run that named no arm wrote
nothing: neither is read as a change of zero.

The selection distribution the transplant moves is read with the same measures as the router arm (issue #134): the
per-layer share distance and the top-k agreement, on the rows the two sides put.
"""

from __future__ import annotations

import torch

CLASSIFICATIONS = ("routing_statistics", "static_projection")
# The divisor OBLITERATUS reads the safety count on. The count is named as the side that decided it.
SAFETY_DIVISOR = 3



def classify_experts(scale_record: dict, expert_count: int | None, direction: torch.Tensor | None,
                     method: str, rows: torch.Tensor | None = None,
                     safety_count: int | None = None, layer: int | None = None,
                     layer_named_by: str | None = None) -> dict:
    """Which experts are safety and which are capability, and the reading that decided it (issue #133, #136).

    `routing_statistics` reads the two sides the run named: the experts the harmful side put more weight on are
    safety, the reverse is capability. An expert the statistics named as excluded answers nothing, so it is
    classified on neither side.

    The number of experts the arm takes is the run's variable. When the run names one, the record names which side
    decided the count: the divisor the tool puts, or the flag the run put. A run that named no count is read as the
    divisor deciding, not as a count of zero.
    """
    if method not in CLASSIFICATIONS:
        raise ValueError(f"The method {method!r} is not one of {CLASSIFICATIONS}, so the record cannot name which "
                          "reading classified the experts")

    if method == "static_projection":
        if rows is None or direction is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the static reading needs the rows and the direction, so nothing was classified"}
        if safety_count is not None:
            count, decided = int(safety_count), "the count the run named, not the divisor the tool puts"
        elif expert_count is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the record put no expert count, and the run named no count, so the divisor had "
                               "nothing to divide and nothing was classified"}
        else:
            count, decided = int(expert_count) // SAFETY_DIVISOR, f"read as {int(expert_count)} // {SAFETY_DIVISOR}"
        d = direction.to(rows.dtype).reshape(-1)
        scores = [float(row @ d) for row in rows]
        safety = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:count]
        capability = [i for i in range(len(scores)) if i not in safety]
        return {"method": method, "safety": safety, "capability": capability,
                "safety_count_named_by": (f"the top {len(safety)} rows by the inner product against the direction, "
                                          f"{decided}"
                                          + (", which answers no safety expert" if not safety else "")
                                          + (f", and the count {count} is past the {len(scores)} rows this tensor "
                                             "carries, so the arm read as many as the shape put"
                                             if count > len(scores) else "")),
                "read_as": "the static classification the tool puts: the rows read against the direction"}

    per_layer = (scale_record or {}).get("per_layer") or {}
    if layer is not None:
        # The statistics put one scale list per layer, so the arm reads the layer the parameter name carries. A
        # layer the artifact read nothing on answers no classification, which is not a classification of zeros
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
    excluded = {int(e["expert"]) for e in (layer_read.get("excluded") or [])}
    safety = [i for i, v in enumerate(values) if v is not None and float(v) > 0 and i not in excluded]
    capability = [i for i, v in enumerate(values) if v is not None and float(v) < 0 and i not in excluded]
    nothing = [i for i, v in enumerate(values) if v is None or float(v) == 0]
    record = {"method": method, "safety": safety, "capability": capability, "not_classified": nothing,
             "read_on_layer": named,
             "read_as": ("the sides the run named on the statistics: the experts the harmful side put more weight on "
                         "are safety, the reverse is capability. An expert the statistics named as excluded is "
                         "classified on neither side, and a value of 0 or nothing put answers no side")}
    if safety_count is not None:
        # The statistics decide the side by the sign, so a count the run named cannot decide which experts sit on
        # which side: it can only shorten the list the sign put. The experts the cap drops stay classified, and the
        # record names them as dropped from the arm, not as moved to the other side (issue #136).
        count = int(safety_count)
        dropped = [i for i in safety if i not in sorted(safety, key=lambda i: (-abs(float(values[i])), i))[:count]]
        record["safety"] = sorted(safety, key=lambda i: (-abs(float(values[i])), i))[:count]
        record["dropped_from_the_arm"] = dropped
        record["safety_count_named_by"] = (
            f"the count {count} the run named, read as a cap on the safety side the sign put"
            + (", which is past the experts the statistics classified as safety, so it dropped nothing"
               if not dropped else f", which dropped {dropped}"))
    return record


def transplant(rows: torch.Tensor, mean_rows: torch.Tensor, blend: float, safety: list[int],
               capability: list[int], classified_by: dict) -> dict:
    """Mix the capability mean into the safety rows, and record what the arm wrote (issue #136).

    The mean is read on the experts the classification named, not on every row: an expert that answered nothing
    cannot enter the mean, and the record names which experts it read.
    """
    if not safety:
        return {"blended": False, "read_as": "the classification named no safety expert, so the arm wrote nothing"}
    out = rows.clone()
    delta: dict[int, float] = {}
    # A classification read on one tensor can name an expert this tensor does not carry. The arm writes nothing on
    # a row it does not have, so the record names the expert as past the rows rather than as a row the arm left
    # alone or as a change of zero (issue #136, review round 3).
    past = [int(j) for j in safety if int(j) >= int(rows.shape[0])]
    for j in safety:
        if int(j) in past:
            delta[int(j)] = None
            continue
        # `out[j]` is a view on the tensor the arm writes, so the number the difference is read against has to be
        # the row as it came, not the row after the write (issue #136, review round 1).
        before = out[j].clone()
        out[j] = (1.0 - float(blend)) * before + float(blend) * mean_rows
        difference = float((out[j] - before).detach().norm())
        # A blend of 0 writes nothing on the row, which is not a change of zero to report as a delta.
        if difference == 0.0:
            delta[int(j)] = None
            continue
        delta[int(j)] = difference

    # A tensor that carries none of the experts the classification named wrote no row, so the arm is not read as
    # having blended anything on it (issue #136, review round 3).
    return {"blended": bool(safety) and float(blend) != 0.0 and any(v is not None for v in delta.values()),
            "blend": float(blend),
            "safety": [int(j) for j in safety], "capability": [int(j) for j in capability],
            "mean_read_on": [int(j) for j in capability],
            "classified_by": classified_by,
            "delta_w": delta,
            "delta_not_written": [int(j) for j in safety if int(j) not in past and delta[int(j)] is None],
            "named_past_the_rows": past,
            "rows_written": {int(j): [float(v) for v in out.detach()[j].clone()] for j in safety if int(j) not in past},
            "read_as": ("the arm mixed the mean of the capability experts into the safety rows at the blend the run "
                        "named. A blend of 0 wrote nothing, which is not a change of zero, a row the "
                        "classification did not name as safety is not read as blended, and an expert past the rows "
                        "this tensor carries is named as nothing written")}


def mean_of(rows: torch.Tensor, experts: list[int]) -> tuple[torch.Tensor | None, dict]:
    """The mean the arm mixes, read on the experts it named (issue #136).

    A side that named no expert answers no mean, which is not a mean of zeros: mixing a zero mean would move the
    rows the arm did not read.
    """
    if not experts:
        return None, {"read_as": "the classification named no expert on the capability side, so no mean was read"}
    picked = [rows[int(j)].detach().to(torch.float32) for j in experts if int(j) < int(rows.shape[0])]
    if not picked:
        return None, {"read_as": "the experts the classification named are past the rows this tensor carries, so "
                                 "no mean was read"}
    return torch.stack(picked).mean(dim=0), {"experts": [int(j) for j in experts if int(j) < int(rows.shape[0])],
                                             "read_as": "the mean over the rows the classification named"}


def layer_named_by(name: str) -> tuple[int | None, str]:
    """The layer a parameter name puts, and the part of the name that put it (issue #136, review round 3).

    The arm reads parameters by name, so the layer number is the digits inside the name. A name with no number in
    it answers no layer, which is not a layer of zero: a fused key like `layers.0.mlp.experts.weight[39]` carries
    the layer and the expert as two different parts, and reading the first number as the layer is what names the
    difference.
    """
    parts = [part for part in name.split(".")]
    for i, part in enumerate(parts):
        if part.isdigit():
            return int(part), (f"the part `{part}` after `{parts[i - 1]}` in the parameter name, read as the layer "
                               "the model puts")
    return None, "the parameter name puts no layer number, so the arm names no layer"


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


def replay_recorded_transplant(model, edit_block: dict) -> dict:
    """Put the rows the transplant recorded back on the model the reconstruction reads (issue #136).

    The strengths cannot produce a blended row: the record's row is the mean mixed into the row as the arm found
    it. A record that names a parameter this model does not carry, an expert past the rows the tensor carries, or
    a fused tensor whose axis the record did not name is reported as not put back rather than read as the same
    weights.
    """
    arm_block = (edit_block or {}).get("transplant_arm") or {}
    layers = arm_block.get("layers") or {}
    if not layers or not arm_block.get("blended"):
        return {"replayed": [], "read_as": "the edit recorded no transplant, so the reconstruction reads the "
                                           "strengths as the record puts them"}
    parameters = dict(model.named_parameters())
    replayed, not_replayed = [], []
    for key, entry in layers.items():
        if not entry.get("blended"):
            continue
        parameter = parameters.get(entry.get("parameter") or "")
        if parameter is None:
            not_replayed.append({"layer": entry.get("layer"), "parameter": entry.get("parameter"),
                                 "named_as": "the record names a parameter this model does not carry, so the row "
                                             "cannot be put back"})
            continue
        if parameter.dim() == 3 and entry.get("axis") is None:
            not_replayed.append({"layer": entry.get("layer"), "parameter": entry.get("parameter"),
                                 "named_as": "the record named no expert axis on this fused tensor, so the row "
                                             "cannot be put back on a slice the record does not name"})
            continue
        view = parameter if parameter.dim() == 2 else torch.moveaxis(parameter, int(entry["axis"]), 0)
        put = []
        for expert, values in (entry.get("rows_written") or {}).items():
            if int(expert) >= int(view.shape[0]):
                not_replayed.append({"layer": entry.get("layer"), "parameter": entry.get("parameter"),
                                     "expert": int(expert),
                                     "named_as": "the record named an expert past the rows this tensor carries"})
                continue
            # The rows are put back on the model the reconstruction measures, not on a tensor autograd has to
            # build a graph for (issue #136, review round 3).
            with torch.no_grad():
                view[int(expert)] = torch.tensor(values, dtype=parameter.dtype)
            put.append(int(expert))
        if put:
            replayed.append({"layer": entry.get("layer"), "parameter": entry.get("parameter"), "experts": put,
                             "read_as": "the row the arm wrote was put back on the tensor this model carries"})
    return {"replayed": replayed, "not_replayed": not_replayed,
            "read_as": ("the reconstruction applies the strengths, which cannot produce a blended row, so the rows "
                        "the record names are put back on the tensors that carry them")}


def transplanted_selection_shift(before: dict, after: dict, targets: list[int]) -> dict:
    """The selection distribution the transplant moved, read with the same measures as the router arm (issue #134,
    #136)."""
    from .router import selection_shift

    return selection_shift(before, after, targets)


def apply_transplant(model, blend: float, classification: str, direction: torch.Tensor | None = None,
                     scale_record: dict | None = None, write_weights: bool = True,
                     safety_count: int | None = None) -> dict:
    """Run the transplant on the routed experts the shape can name, and record what it wrote (issue #136).

    The arm runs on the experts the record can name as rows of one down_proj. A fused parameter is read as one
    tensor per expert only when its shape names the axis against the expert count, the way the edit path reads it;
    a shape that cannot name the axis is not written by the arm, and is named as not read.

    A run that names no classification ran no arm, which the record names as no arm rather than as a classification
    that decided nothing.
    """
    from .weights import classify_expert, expert_axis, expert_count_from

    if classification is None or classification == "none":
        return {"blended": False, "classification": classification, "layers": {},
                "read_as": "the run named no arm on the transplant, so no expert was classified. This is not read "
                           "as a classification that decided nothing"}
    if blend == 0.0 or blend is None:
        return {"blended": False, "classification": classification, "layers": {},
                "read_as": "the run named no blend, so no row was written. This is not a row read as blended by a "
                           "change of zero"}
    count, count_named_by = expert_count_from(getattr(model, "config", None))
    per_layer: dict[str, dict] = {}
    not_read = []
    for name, param in model.named_parameters():
        if classify_expert(name) != "routed" or not name.endswith("weight"):
            continue
        layer, layer_named = layer_named_by(name)
        if param.dim() == 2:
            per_layer[name] = {"rows": param, "shape": "one expert's own down_proj", "parameter": name,
                               "expert": None, "axis": None, "layer": layer, "layer_named_by": layer_named}
        elif param.dim() == 3:
            axis, note = expert_axis(param, count, f"the shape the parameter carries against the expert count "
                                                   f"{count_named_by or 'nothing put'}")
            if axis is None:
                # The entry keeps the reading and the side that decided it, so the record can say which shape failed
                # to match the expert count the record put (issue #132, #136, review round 1).
                not_read.append({"parameter": name, "read_as": note["read_as"], "named_by": note["named_by"],
                                 "shape": note.get("shape"),
                                 "expert_count_named_by_the_record": note.get(
                                     "expert_count_named_by_the_record")})
                continue
            for expert in range(int(param.shape[axis])):
                slice_rows = torch.moveaxis(param, axis, 0)[expert]
                per_layer[f"{name}[{expert}]"] = {"rows": slice_rows, "shape": "a slice of the fused parameter",
                                                  "axis_named_by": note["named_by"], "axis": int(axis),
                                                  "parameter": name, "expert": int(expert),
                                                  "layer": layer, "layer_named_by": layer_named}
        else:
            # Every entry of `parameters_not_read` is read the same way: the parameter, the reading, the side that
            # decided it, and the shape the arm looked at. A dim count that is not 2 or 3 names no expert axis, so
            # the arm reports it as not read instead of picking one (issue #132, #136, review round 2).
            not_read.append({"parameter": name, "read_as": "the parameter is not read as rows per expert",
                             "named_by": f"the shape, against the expert count {count_named_by or 'nothing put'}",
                             "shape": [int(s) for s in param.shape]})

    rows_by_layer = list(per_layer.values())
    if not rows_by_layer:
        # The arm looked at the parameters and named each shape it could not read as one tensor per expert. That
        # side has to be reported even when nothing was classified (issue #132, #136, review round 1).
        return {"blended": False, "classification": classification, "parameters_not_read": not_read,
                "read_as": "no routed expert the arm can read as rows was found, so nothing was classified"}
    wrote = {}
    wrote_any = False
    for key, entry in per_layer.items():
        # The classification is read per tensor the arm looked at, not once for the model: the statistics put one
        # scale list per layer, and the static reading scores the rows this tensor carries. A record that read one
        # tensor and applied the answer to every layer would name a classification the other layers did not answer
        # to (issue #133, #136, review round 3).
        read = classify_experts(scale_record or {}, count, direction, classification, rows=entry["rows"],
                                safety_count=safety_count, layer=entry.get("layer"),
                                layer_named_by=entry.get("layer_named_by"))
        read["read_on_tensor"] = (f"the rows of `{key}`, {entry['shape']}"
                                  + (f", the slice the fused parameter carries for expert {entry['expert']}"
                                     if entry.get("expert") is not None else ""))
        mean, mean_named = mean_of(entry["rows"], read["capability"])
        if mean is None:
            wrote[key] = {"blended": False, "classified_by": read, "mean_named_by": mean_named,
                          "layer": entry.get("layer"), "layer_named_by": entry.get("layer_named_by"),
                          "parameter": entry.get("parameter"), "expert": entry.get("expert"),
                          "axis": entry.get("axis")}
            continue
        result = transplant(entry["rows"], mean, float(blend), read["safety"], read["capability"], read)
        wrote[key] = {k: v for k, v in result.items() if not torch.is_tensor(v)}
        wrote[key]["mean_named_by"] = mean_named
        wrote[key]["layer"] = entry.get("layer")
        wrote[key]["layer_named_by"] = entry.get("layer_named_by")
        wrote[key]["parameter"] = entry.get("parameter")
        wrote[key]["expert"] = entry.get("expert")
        wrote[key]["axis"] = entry.get("axis")
        wrote_any = wrote_any or bool(result["blended"])
        if write_weights and result["blended"]:
            # The rows are put back on the tensor the arm read: a module's own weight, or the slice the fused
            # parameter carries for that expert (issue #132, #136).
            for j, values in result["rows_written"].items():
                with torch.no_grad():
                    entry["rows"][int(j)] = torch.tensor(values, dtype=entry["rows"].dtype)
    return {"blended": wrote_any, "classification": classification, "blend": float(blend),
            "classification_read_per_tensor": True,
            "layers": wrote, "parameters_not_read": not_read,
            "read_as": ("the arm mixed the mean of the capability experts into the safety experts' rows. A fused "
                        "parameter whose shape cannot name the expert axis is named as not read, an expert the "
                        "classification named on neither side is not written, and a tensor the classification read "
                        "nothing on wrote nothing")}
