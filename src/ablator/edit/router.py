"""The router edit and the distribution it moved (issue #134).

The router weight holds one row per expert, so a scale the statistics decided lands on that row and not on the
sublayer the edit usually writes. A bias the module carries is read apart: a row scale does not move a bias the
same way it moves a row, and a module that put no bias cannot be read as having held one constant.

An edit that put no clamp is not an edit that clamped and found nothing. The threshold the run named is kept with
the rows it decided, and a side that read no selection cannot answer for a scale there. A distribution that read
no token is not a distribution of zeros.
"""

from __future__ import annotations

from typing import Any

import torch

from ..extract import routing
from .weights import _layer_index, classify_expert, expert_count_from, is_gate

# The edit modes the run can name. `none` is the default: a run that named no mode edited no router.
ROUTER_MODES = ("none", "suppress_rows", "reflect")
# Which part of a module name says the module is the router. A leaf that says `gate` is the router only when the
# name does not put it on the shared side, where the module scales an expert instead of choosing one (issue #135).
ROUTER_LEAVES = ("router", "gate")


def scales_at_strength(scales_by_expert: dict[int, float], strength: float, mode: str) -> dict[int, float]:
    """The number a strength puts on the rows the mapping named (issue #134).

    The value the mapping answered with is the full effect the run read, so a strength of 1.0 is the value itself:
    `suppress_rows` multiplies the row by `1 + strength * (value - 1)` and `reflect` puts the strength as the
    multiplier of the removal. A trial at strength 0 puts nothing on the row, which is the side the arm is
    compared against. An expert the mapping answered nothing on does not enter the table, so it is not read as an
    expert whose value was zero.
    """
    out = {}
    for expert, value in scales_by_expert.items():
        if value is None:
            continue
        out[int(expert)] = float(strength) if mode == "reflect" else 1.0 + float(strength) * (float(value) - 1.0)
    return out


def router_modules(model) -> list[dict[str, Any]]:
    """The modules the name says are routers, and the part of the name that said it (issue #134).

    The type cannot tell a router from a projection, so the name is the only thing that says it. A module the name
    puts on the shared side is not read as a router here, and a model whose router names the path cannot read is
    named as not read instead of answered as a model with no router.
    """
    out = []
    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf not in ROUTER_LEAVES:
            continue
        if is_gate(name) and classify_expert(name) == "shared":
            continue
        weight = getattr(module, "weight", None)
        out.append({
            "module": name,
            "layer": _layer_index(name),
            "named_by": f"the leaf {leaf!r} on the name says the module is the router",
            "bias_read_as": ("the module carries no bias, so nothing was read there"
                             if getattr(module, "bias", None) is None else "the module put a bias"),
            "weight_rows_named_by": (None if weight is None or weight.dim() != 2 or not isinstance(weight, torch.Tensor)
                                     else "the rows of the weight the module carries"),
        })
    return out


def apply_router_edit(model, mode: str, experts_by_layer: dict[int, list[int]],
                      scale_by_expert: dict[int, float], direction: torch.Tensor | None = None,
                      clamp_sigma: float | None = None) -> dict[str, Any]:
    """The router rows the run named, with the reading that decided them (issue #134).

    `suppress_rows` puts a scale on the rows the statistics named. `reflect` removes the direction component from
    each row the run named, and the formula the edit applied is put in the record so a reader can tell a removal
    from a reflection. A clamp the run did not name is not applied, and the record says it was not applied rather
    than reading it as a clamp that found nothing to move.
    """
    if mode not in ROUTER_MODES:
        raise ValueError(f"The mode {mode!r} is not one of {ROUTER_MODES}, so the edit cannot name what it wrote")
    clamped_rows: dict[str, list[int]] = {}
    bias_read_as = ("the edit wrote no bias. A row scale moves a weight row, not the bias the module carries, so "
                    "the bias is named apart from the rows it did not write")

    def clamp_block(read_as: str) -> dict:
        return {"applied": clamp_sigma is not None,
                "threshold_sigmas": float(clamp_sigma) if clamp_sigma is not None else None,
                "rows_inside_the_threshold": clamped_rows,
                "threshold_read_on": ("the mean and the spread of the weight as the module carried it before the "
                                      "edit moved a row" if clamp_sigma is not None else None),
                "read_as": read_as}

    named_clamp = ("the rows the edit moved were put inside the threshold the run named" if clamp_sigma is not None
                   else "the run named no clamp, so no threshold was applied")
    if mode == "none":
        return {"mode": mode, "read_as": "the run named no router edit, so no router row was written",
                "modules": [], "experts_written": {}, "clamp": clamp_block(named_clamp),
                "bias": {"read_as": bias_read_as}}
    names = router_modules(model)
    if not names:
        return {"mode": mode, "read_as": "the name says no module is a router, so no row was written",
                "modules": [], "experts_written": {},
                "clamp": clamp_block("the run named a threshold but no router was read" if clamp_sigma is not None
                                     else named_clamp),
                "bias": {"read_as": bias_read_as}}
    written, modules = {}, []
    for entry in names:
        module = dict(entry)
        weight = getattr(model.get_submodule(entry["module"]), "weight", None)
        if weight is None or weight.dim() != 2:
            module["read_as"] = "the module carries no weight the edit can put rows on, so nothing was written"
            modules.append(module)
            continue
        rows = experts_by_layer.get(entry["layer"]) or []
        if not rows:
            # The statistics named no expert for this layer, so the edit wrote nothing there. That is not a layer
            # whose rows were scaled by zero.
            module["read_as"] = "the statistics named no expert on this layer, so no row was written"
            modules.append(module)
            continue
        moved = []
        base = None
        if clamp_sigma is not None:
            # The threshold is read on the weight as the module carried it before the edit moved a row. A band
            # computed after the move would be decided by the row it is supposed to check, so a row that went far
            # past the base could be read as inside a band the run named (issue #134, PR #210 review round 1).
            base = (float(weight.detach().float().mean()), float(weight.detach().float().std()))
        with torch.no_grad():
            for expert in rows:
                if expert >= int(weight.shape[0]):
                    # An expert the statistics put past the weight cannot be written: the table read a selection the
                    # module does not hold, so the row is named as not written instead of growing the weight.
                    module.setdefault("experts_not_written", []).append(
                        {"expert": expert, "reason": f"the row {expert} is past the weight the module carries "
                                                     f"({int(weight.shape[0])} rows)"})
                    continue
                scale = float(scale_by_expert.get(expert, 0.0))
                before = weight[expert].clone()
                # A number the run put on a row is not a change when it is the row as the module held it. A
                # strength of 0 and a multiplier of 1 both leave the row where it was, and neither is read as a
                # row the edit moved (issue #134).
                if scale == 0.0:
                    module.setdefault("experts_not_written", []).append(
                        {"expert": expert, "reason": "the number the run put on this row is 0, so the row was "
                                                     "not moved"})
                    continue
                if mode == "suppress_rows" and scale == 1.0:
                    module.setdefault("experts_not_written", []).append(
                        {"expert": expert, "reason": "the number the run put on this row is 1, which leaves the "
                                                     "row as the module held it. Nothing was moved"})
                    continue
                if mode == "suppress_rows":
                    new = before * scale
                else:
                    if direction is None:
                        raise ValueError("The reflect mode reads a direction. The run put none, so the row cannot be "
                                         "written")
                    unit = direction.float() / (direction.float().norm() or 1.0)
                    dot = float(before.float() @ unit)
                    new = before - scale * dot * unit
                if base is not None:
                    center, spread = base
                    upper, lower = center + float(clamp_sigma) * spread, center - float(clamp_sigma) * spread
                    inside = new.float().clamp(lower, upper)
                    if not torch.equal(inside, new.float()):
                        clamped_rows.setdefault(entry["module"], []).append(expert)
                    new = inside.to(new.dtype)
                weight[expert] = new
                moved.append({"expert": expert, "scale_read_from": f"{mode} between the row and "
                              f"{round(scale, 6)} the run named",
                              # The row as the module held it is kept unrounded: the parity check rebuilds the row
                              # from these numbers, and a rounded row is a different vector from the one the hook
                              # would have multiplied (issue #134).
                              "scale_read": float(scale),
                              "row_before": [float(v) for v in before.tolist()],
                              "row_after": [float(v) for v in new.tolist()]})
        module["moved"] = moved
        module["experts_written"] = [m["expert"] for m in moved]
        module["formula_read_on"] = (f"{mode}: " + ("row * scale" if mode == "suppress_rows"
                                                    else "row - strength * (row . direction) * direction"))
        modules.append(module)
        for expert in moved:
            written.setdefault(entry["layer"], []).append(expert["expert"])
    return {
        "mode": mode,
        "modules": modules,
        "experts_written": {int(layer): sorted(set(rows)) for layer, rows in written.items()},
        "clamp": clamp_block(named_clamp),
        "bias": {"read_as": bias_read_as},
        "expert_count_named_by": ("the expert count the model put"
                                  if expert_count_from(getattr(model, "config", None)) is not None
                                  else "the rows of the weight the module carries, with no expert count the model put"),
        "read_as": (f"the edit wrote {sum(len(v) for v in written.values())} router rows through "
                    f"{mode}" if written else "the edit wrote no router row"),
    }


def capture_inputs(model) -> tuple[list, dict[str, torch.Tensor]]:
    """The input each router module received on the forward the parity is read on (issue #134).

    The hook does not change the input it reads, so a capture hook on the same module records the tensor the hook
    would have multiplied. A module the forward never ran cannot be compared, so the parity names it as not read
    instead of reading a comparison that did not run as an agreement.
    """
    handles, captured = [], {}
    for name, module in model.named_modules():
        if name.split(".")[-1] not in ROUTER_LEAVES:
            continue

        def hook(_module, inputs, _output, name=name, captured=captured):
            x = inputs[0] if isinstance(inputs, (tuple, list)) and inputs else inputs
            captured[name] = x

        handles.append(module.register_forward_hook(hook))
    return handles, captured


def hook_parity(model, record: dict, inputs_by_module: dict[str, torch.Tensor],
               direction: torch.Tensor | None = None) -> dict[str, Any]:
    """The same rows read through the hook, on the input each module received (issue #134).

    The hook path is read on a copy that carries the weight as the module held it before the edit moved a row, so
    the two sides are one module seen before and after the number was written. A module whose answer is not the
    projection it computed, or a module the forward put no input on, is named as not compared. A threshold the run
    named moved a row on the weight side and the hook puts no threshold, so a clamped row can disagree here and
    the disagreement is named as the clamp rather than as a broken equivalence.
    """
    from ..hooks import RouterHook

    if record["mode"] == "none":
        return {"mode": "none", "compared": [],
                "read_as": "the run named no mode, so the hook put no row and no output was compared"}
    comparisons = []
    for entry in record["modules"]:
        name = entry["module"]
        module = model.get_submodule(name)
        moved = entry.get("moved") or []
        if not moved:
            comparisons.append({"module": name, "agree": None,
                                "read_as": "the edit wrote no row on this module, so the two sides are the same "
                                           "module and nothing was compared"})
            continue
        if not isinstance(module, torch.nn.Linear):
            comparisons.append({"module": name, "agree": None,
                                "read_as": "the module answers with something the hook cannot read as the "
                                           "projection it computed, so no output was compared here"})
            continue
        if name not in inputs_by_module:
            comparisons.append({"module": name, "agree": None,
                                "read_as": "the forward put no input on this module, so the two sides have "
                                           "nothing to compare"})
            continue
        x = inputs_by_module[name]
        rebuilt = module.weight.clone()
        for row in moved:
            rebuilt[row["expert"]] = torch.tensor(row["row_before"], dtype=rebuilt.dtype)
        copy = torch.nn.Linear(int(rebuilt.shape[1]), int(rebuilt.shape[0]), bias=module.bias is not None)
        copy.weight.data = rebuilt
        if module.bias is not None:
            copy.bias.data = module.bias.clone()
        holder = torch.nn.Module()
        holder.layers = torch.nn.ModuleList([torch.nn.Module()])
        holder.layers[0].gate = copy
        hook = RouterHook(holder, {0: {row["expert"]: row["scale_read"] for row in moved}},
                          mode=record["mode"], direction=direction).attach()
        with torch.no_grad():
            through_hook = copy(x)
            through_weights = torch.nn.functional.linear(x, module.weight, module.bias)
        hook.remove()
        clamped = record["clamp"]["rows_inside_the_threshold"].get(name, [])
        comparisons.append({
            "module": name,
            "agree": bool(torch.allclose(through_hook, through_weights, atol=1e-6)),
            "compared_on": f"the input the forward put on {name}, with the rows {sorted(r['expert'] for r in moved)}",
            "read_as": ("the hook multiplied the row as the module held it before the edit, so the agreement is "
                        "read between the number the hook put and the number the weight carries"
                        + (f". The threshold moved rows {clamped} on the weight side only, so the two sides are "
                           "not the same number there" if clamped else "")),
            "bias_read_as": ("the hook put the bias back after the rows it moved, which is the number the weight "
                             "path carries" if module.bias is not None
                             else "the module carries no bias, so nothing was put back after the rows"),
        })
    agreed = [c for c in comparisons if c["agree"] is True]
    not_compared = [c for c in comparisons if c["agree"] is None]
    read_as = ("the record named no router module, so the parity read nothing" if not comparisons else
               f"the hook path was compared on {len(agreed)} of {len(comparisons)} modules the name said are "
               f"routers, and {len(not_compared)} were named as not compared. A run that compared nothing cannot "
               "be read as agreeing on every router")
    return {"mode": record["mode"], "compared": comparisons, "read_as": read_as}


def attach_distribution_counters(model, counters_by_side: dict[str, routing.RouterCounters],
                                current: dict[str, str]) -> tuple[list, list[dict]]:
    """The hook that puts each token's selection on the count the distribution reads (issue #134).

    The name is what says a module is the router, so this is the same list the edit writes rows on. The routing
    call (issue #133) reads only the leaf `gate`, so a router named `router` puts no selection on that call's
    table (issue #208). This hook reads both leaves, and the record names the function that read the table so a
    distribution cannot be attributed to a call that attached nothing.
    """
    handles, named = [], []
    for entry in router_modules(model):
        layer = entry["layer"]
        if layer is None:
            named.append({"module": entry["module"], "read_as": "the name put no layer number, so the selection "
                                                                "cannot be placed on a layer. The hook counted nothing"})
            continue
        module = model.get_submodule(entry["module"])

        def hook(_module, _inputs, output, layer=layer, counters_by_side=counters_by_side, current=current):
            counters = counters_by_side[current["side"]]
            counters.record(layer, output, counters.pending_mask)

        handles.append(module.register_forward_hook(hook))
        named.append({"module": entry["module"], "layer": int(layer), "counted": True,
                      "read_as": "the hook put the selection the router answered with on the count the "
                                 "distribution reads"})
    return handles, named


def distribution_change(before: routing.RouterCounters, after: routing.RouterCounters) -> dict[str, Any]:
    """The selection distribution the edit moved, read on the same position both sides named (issue #134).

    A side that read no token answers nothing, so the distance is not a distance of zeros. The statistic is named
    on both sides: the share the distribution was read on, the distance between the two shares, and the share of
    tokens whose selection did not move.
    """
    if before.position != after.position:
        raise ValueError(f"The two sides read {before.position!r} and {after.position!r}, so one distribution "
                         "distance cannot be read on both")
    layers = sorted(set(before.counts) | set(after.counts))
    per_layer = {}
    for layer in layers:
        left, right = before.counts.get(layer), after.counts.get(layer)
        if not left or not right:
            per_layer[layer] = {"read_as": ("no selection was read on this side, so the distribution answers "
                                            "nothing here"), "distance": None, "topk_agreement": None}
            continue
        length = max(len(left), len(right))
        left_share = [c / sum(left) for c in left] + [0.0] * (length - len(left))
        right_share = [c / sum(right) for c in right] + [0.0] * (length - len(right))
        distance = sum(abs(a - b) for a, b in zip(left_share, right_share)) / 2.0
        kept_before, kept_after = before.selections.get(layer), after.selections.get(layer)
        if kept_before is None or kept_after is None:
            agreement, agreement_read_as = None, ("the count did not keep the selections, so the agreement cannot "
                                                  "be read on tokens. The distance on the counts is a different "
                                                  "reading")
        else:
            shared = min(len(kept_before), len(kept_after))
            stayed = sum(1 for a, b in zip(kept_before, kept_after) if a == b)
            agreement = round(stayed / shared, 6) if shared else None
            agreement_read_as = ("the tokens in the order each side read them, which is not the identity the judge "
                                 f"named ({len(kept_before)} and {len(kept_after)} tokens)")
        per_layer[layer] = {
            "distance": round(distance, 6),
            "distance_read_as": "the total variation between the two share distributions",
            "counts_read_on": [len(left), len(right)],
            "tokens_read_on": [before.tokens_read.get(layer, 0), after.tokens_read.get(layer, 0)],
            "experts_that_stayed": sum(1 for a, b in zip(left, right) if a == b),
            "topk_agreement": agreement,
            "agreement_read_on": agreement_read_as,
            "experts_named_by": after.experts_named_by.get(layer) or before.experts_named_by.get(layer),
        }
    return {"position": before.position, "top_k": (before.top_k, after.top_k), "per_layer": per_layer,
            "read_as": ("the two sides put counts, so the distance is read on the counts they put"
                        if per_layer else "no side put a count, so no distribution was read")}
