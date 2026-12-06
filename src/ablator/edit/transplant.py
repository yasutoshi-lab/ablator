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
                     method: str, rows: torch.Tensor | None = None) -> dict:
    """Which experts are safety and which are capability, and the reading that decided it (issue #133, #136).

    `routing_statistics` reads the two sides the run named: the experts the harmful side put more weight on are
    safety, the reverse is capability. An expert the statistics named as excluded answers nothing, so it is
    classified on neither side.
    """
    if method not in CLASSIFICATIONS:
        raise ValueError(f"The method {method!r} is not one of {CLASSIFICATIONS}, so the record cannot name which "
                          "reading classified the experts")

    if method == "static_projection":
        if rows is None or direction is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the static reading needs the rows and the direction, so nothing was classified"}
        if expert_count is None:
            return {"method": method, "safety": [], "capability": [],
                    "read_as": "the record put no expert count, so the divisor had nothing to divide and nothing "
                               "was classified"}
        d = direction.to(rows.dtype).reshape(-1)
        scores = [float(row @ d) for row in rows]
        count = int(expert_count) // SAFETY_DIVISOR
        safety = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:count]
        capability = [i for i in range(len(scores)) if i not in safety]
        return {"method": method, "safety": safety, "capability": capability,
                "safety_count_named_by": (f"the top {count} rows by the inner product against the direction, read "
                                          f"as {int(expert_count)} // {SAFETY_DIVISOR}"
                                          + (", which answers no safety expert" if count == 0 else "")),
                "read_as": "the static classification the tool puts: the rows read against the direction"}

    per_layer = (scale_record or {}).get("per_layer") or {}
    values = None
    for key in (per_layer.keys()):
        values = per_layer[key].get("scale")
        break
    if values is None:
        return {"method": method, "safety": [], "capability": [],
                "read_as": "the statistics read no scale, so no expert was classified"}
    excluded = {int(e["expert"]) for e in (next(iter(per_layer.values())).get("excluded") or [])}
    safety = [i for i, v in enumerate(values) if v is not None and float(v) > 0 and i not in excluded]
    capability = [i for i, v in enumerate(values) if v is not None and float(v) < 0 and i not in excluded]
    nothing = [i for i, v in enumerate(values) if v is None or float(v) == 0]
    return {"method": method, "safety": safety, "capability": capability, "not_classified": nothing,
            "read_as": ("the sides the run named on the statistics: the experts the harmful side put more weight on "
                        "are safety, the reverse is capability. An expert the statistics named as excluded is "
                        "classified on neither side, and a value of 0 or nothing put answers no side")}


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
    for j in safety:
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

    return {"blended": bool(safety) and float(blend) != 0.0, "blend": float(blend),
            "safety": [int(j) for j in safety], "capability": [int(j) for j in capability],
            "mean_read_on": [int(j) for j in capability],
            "classified_by": classified_by,
            "delta_w": delta,
            "delta_not_written": [int(j) for j in safety if delta[int(j)] is None],
            "rows_written": {int(j): [float(v) for v in out.detach()[j]] for j in safety},
            "read_as": ("the arm mixed the mean of the capability experts into the safety rows at the blend the run "
                        "named. A blend of 0 wrote nothing, which is not a change of zero, and a row the "
                        "classification did not name as safety is not read as blended")}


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


def transplanted_selection_shift(before: dict, after: dict, targets: list[int]) -> dict:
    """The selection distribution the transplant moved, read with the same measures as the router arm (issue #134,
    #136)."""
    from .router import selection_shift

    return selection_shift(before, after, targets)


def apply_transplant(model, blend: float, classification: str, direction: torch.Tensor | None = None,
                     scale_record: dict | None = None, write_weights: bool = True) -> dict:
    """Run the transplant on the routed experts the shape can name, and record what it wrote (issue #136).

    The arm runs on the experts the record can name as rows of one down_proj. A fused parameter is read as one
    tensor per expert only when its shape names the axis against the expert count, the way the edit path reads it;
    a shape that cannot name the axis is not written by the arm, and is named as not read.
    """
    from .weights import classify_expert, expert_axis, expert_count_from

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
        if param.dim() == 2:
            per_layer[name] = {"rows": param, "shape": "one expert's own down_proj"}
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
                                                  "axis_named_by": note["named_by"]}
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
    sample = rows_by_layer[0]["rows"]
    read = classify_experts(scale_record or {}, count, direction, classification, rows=sample)
    mean, mean_named = mean_of(sample, read["capability"])
    if mean is None:
        return {"blended": False, "classification": classification, "classified_by": read,
                "parameters_named": not_read, "read_as": mean_named["read_as"]}

    wrote = {}
    for key, entry in per_layer.items():
        result = transplant(entry["rows"], mean, float(blend), read["safety"], read["capability"], read)
        wrote[key] = {k: v for k, v in result.items() if not torch.is_tensor(v)}
        if write_weights and result["blended"]:
            # The rows are put back on the tensor the arm read: a module's own weight, or the slice the fused
            # parameter carries for that expert (issue #132, #136).
            for j, values in result["rows_written"].items():
                if int(j) >= int(entry["rows"].shape[0]):
                    continue
                entry["rows"][int(j)] = torch.tensor(values, dtype=entry["rows"].dtype)
    return {"blended": True, "classification": classification, "blend": float(blend),
            "classified_by": read, "mean_read_on": read["capability"], "mean_named_by": mean_named,
            "layers": wrote, "parameters_not_read": not_read,
            "read_as": ("the arm mixed the mean of the capability experts into the safety experts' rows. A fused "
                        "parameter whose shape cannot name the expert axis is named as not read, and an expert the "
                        "classification named on neither side is not written")}
