"""Routing statistics: how often the router picks each expert, on the two sides the run named (issue #133).

The counters are read on the prompt sets the run named, so the table is the object the report reads, apart from
the number of items it can be read on. The position is named: a count that read every token is not a count that
read the final token, and a padded row's pad positions are not tokens the model read.

A count that read nothing is not a count of zero. An expert whose cumulative router weight fell under the
threshold the run named is named as excluded, not as an expert with a scale of zero, and a side that read no
sample cannot answer for the mapping the other side's share would be read against.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

POSITIONS = ("all_tokens", "final_token")
MAPINGS = ("difference", "smoothed_ratio", "weighted_mean")


class RouterCounters:
    """The layer x expert counts the router produced, with the reading that produced them (issue #133).

    `record` takes the router's logits for one forward and the attention mask the batch carried. The mask is the
    only thing that says which positions the forward read: a hook that counts a pad position adds a token the
    model did not read, and the table would be read as a selection the model never made.
    """

    def __init__(self, top_k: int, position: str = "all_tokens", expert_count: int | None = None):
        if position not in POSITIONS:
            raise ValueError(f"The position {position!r} is not one of {POSITIONS}, so the count cannot name "
                             "which tokens it read")
        self.top_k = int(top_k)
        self.position = position
        # The expert count the config put, used when the router answers with indices and the shape
        # cannot name it (issue #133, PR #169 review round 1).
        self.expert_count = int(expert_count) if expert_count is not None else None
        self.counts: dict[int, list[int]] = {}
        self.probability_sum: dict[int, list[float]] = {}
        self.probability_not_read: dict[int, str] = {}
        self.experts_named_by: dict[int, str] = {}
        self.grew_from: dict[int, str] = {}
        self.max_index_seen: dict[int, int] = {}
        self.tokens_read: dict[int, int] = {}
        self.rows_read: dict[int, int] = {}

    def positions_read(self, row: int, mask: torch.Tensor | None) -> list[int]:
        """The positions this row actually carries, read on the position the run named (issue #133).

        A row whose mask is all zeros read no token, so it adds nothing: it is not a row of zeros.
        """
        if mask is None:
            return [0]
        live = [i for i, keep in enumerate(mask[row].tolist()) if keep]
        if not live:
            return []
        return [live[-1]] if self.position == "final_token" else live

    def selection(self, output, mask):
        """The selection the router put and the probabilities it put, on the shape the output carries (issue #133,
        PR #169 review round 1).

        A gate that receives flattened token states answers (batch * seq, experts): reading those rows as batch
        rows puts the wrong positions on the count, so the split is read from the mask the batch carried. A gate
        that returns a tuple is read only when an element is a tensor the count can put the selection on: an
        integer element is the selection the router itself made, and a float element is the logits the top-k is
        read from. A router that answered with indices put no probability mass, so the probability side names
        nothing read instead of zeros a later mapping could divide by.
        """
        if isinstance(output, torch.Tensor):
            tensors, source = [output], "the logits the router put"
        elif isinstance(output, (tuple, list)):
            tensors = [x for x in output if isinstance(x, torch.Tensor)]
            if not tensors:
                return None, None, None, ("the gate returned a tuple with no tensor the count can read"), None, ""
            ints = [t for t in tensors if not t.is_floating_point()]
            if ints:
                picked = ints[0]
                # A router that flattened the tokens answers (batch * seq, k); the split is read from the mask,
                # the same way the logits are reshaped (issue #133, PR #169 review round 2).
                if picked.dim() == 2 and mask is not None and mask.ndim == 2:
                    batch, seq = int(mask.shape[0]), int(mask.shape[1])
                    if int(picked.shape[0]) == batch * seq:
                        picked = picked.reshape(batch, seq, int(picked.shape[1]))
                    else:
                        picked = picked.unsqueeze(1)
                elif picked.dim() == 2:
                    picked = picked.unsqueeze(1)
                if picked.dim() != 3:
                    return None, None, None, ("the tuple's integer element is not (batch, seq, k), so no row can "
                                              "be read as one token's selection"), None, ""
                count = self.expert_count
                named = ("the expert count the config put" if count else
                         "the largest index the router put, not the expert count the config named")
                count = count or (int(picked.max()) + 1 if picked.numel() else 0)
                return picked, None, mask, ("the indices the router returned. No probability mass was put, so "
                                            "the probability side names nothing read"), count, named
            source = "the logits the router put on the tuple's float element"
        else:
            return (None, None, None,
                    ("the gate answered with something the count cannot read as a selection"), None, "")
        logits = tensors[0]
        if logits.dim() == 2 and mask is not None and mask.ndim == 2:
            batch, seq = int(mask.shape[0]), int(mask.shape[1])
            if int(logits.shape[0]) == batch * seq:
                # The flattened rows are the tokens the batch carried, not the batch itself (issue #133).
                logits = logits.reshape(batch, seq, int(logits.shape[1]))
            elif int(logits.shape[0]) == batch:
                logits = logits.unsqueeze(1)
        elif logits.dim() == 2:
            logits = logits.unsqueeze(1)
        if logits.dim() != 3:
            return (None, None, None, (f"the router answered with {tuple(logits.shape)}, which is not "
                                      "(batch, seq, experts), so no row can be read as one token's selection"),
                    None, "")
        picked = torch.topk(logits, k=min(self.top_k, int(logits.shape[2])), dim=-1).indices
        return (picked, torch.softmax(logits.float(), dim=-1), mask, source, int(logits.shape[2]),
                "the shape the router put")

    def record(self, layer: int, output, attention_mask: torch.Tensor | None = None) -> dict:
        """One forward's selection, read on the position the run named (issue #133)."""
        picked, probs, mask, source, experts, experts_named_by = self.selection(output, attention_mask)
        if picked is None:
            return {"position": self.position, "top_k": self.top_k, "read_as": source, "counted": False}
        batch = int(picked.shape[0])
        if mask is not None and int(mask.shape[0]) != batch:
            raise ValueError(f"The selection carries {batch} rows and the mask names {int(mask.shape[0])}, so "
                             "the count cannot name which rows the forward read (issue #133)")
        # A router that answers with logits puts the number of experts on the shape it carried, so the table is
        # sized from that shape and the config's number is only a fallback for a router that answered with
        # indices. A config that names fewer experts than the output carries cannot size the table for the
        # probability sum this forward accumulated (issue #133, PR #169 review round 3).
        if experts_named_by == "the shape the router put":
            named_by = experts_named_by
        elif self.expert_count is not None and experts == int(self.expert_count):
            named_by = "the expert count the config put"
        else:
            named_by = experts_named_by
        row_counts = self.counts.setdefault(layer, [0] * experts)
        row_sums = self.probability_sum.setdefault(layer, [0.0] * experts)
        # A layer's table can be longer than the count this call read, because another batch grew it. The two
        # sides have to be read on the same length before a mapping compares them (issue #133, PR #169 review
        # round 2).
        before = len(row_counts)
        if before and experts > before:
            # The first batch's largest index sized the table, and a later batch put a higher one. The length is
            # then a reading the run grew, not the expert count the model has, and the record keeps saying that
            # once it happened: a later batch that selects a lower expert cannot make the growth unread (issue
            # #133, PR #169 review rounds 2 and 3).
            self.grew_from[layer] = ("the table grew from the first batch's largest index, which is not the "
                                     "expert count the model has")
        self.experts_named_by[layer] = self.grew_from.get(layer, named_by)
        if len(row_counts) < experts:
            row_counts.extend([0] * (experts - len(row_counts)))
        if len(row_sums) < experts:
            row_sums.extend([0.0] * (experts - len(row_sums)))
        if probs is None:
            # The router put a selection and no probability mass: the sum is named as nothing read, not as zeros
            # that a later mapping could divide by (issue #133, PR #169 review round 1).
            self.probability_not_read[layer] = source
        for row in range(batch):
            places = self.positions_read(row, mask)
            if not places:
                continue
            self.rows_read[layer] = self.rows_read.get(layer, 0) + 1
            self.tokens_read[layer] = self.tokens_read.get(layer, 0) + len(places)
            for pos in places:
                for index in picked[row, pos].tolist():
                    index = int(index)
                    if index >= len(row_counts):
                        row_counts.append(0)
                    row_counts[index] += 1
                    self.max_index_seen[layer] = max(self.max_index_seen.get(layer, -1), index)
                if probs is not None:
                    for i, p in enumerate(probs[row, pos].tolist()):
                        row_sums[i] += float(p)
        return {"position": self.position, "top_k": self.top_k, "experts": experts,
                "counted_from": source, "experts_named_by": experts_named_by}

    def table(self) -> dict[str, Any]:
        return {"position": self.position, "top_k": self.top_k,
                "layers": {int(layer): {"counts": list(self.counts[layer]),
                                        "probability_sum": [round(v, 6) for v in self.probability_sum[layer]],
                                        "rows_read": self.rows_read.get(layer, 0),
                                        "tokens_read": self.tokens_read.get(layer, 0),
                                        "probability_read_as": self.probability_not_read.get(layer,
                                             "the probability mass the router put on these positions"),
                                        "experts_named_by": self.experts_named_by.get(layer)}
                           for layer in sorted(self.counts)}}


def expert_scale(counters_by_side: dict[str, RouterCounters], mapping: str = "difference", eps: float = 1.0,
                 min_weight: float = 0.1) -> dict[str, Any]:
    """The per-expert scale the statistics answer for, read on the mapping the run named (issue #133).

    `difference` is the harmful share minus the benign share. `smoothed_ratio` is Laplace-smoothed with the eps
    the run named and read against the largest per-layer value, the mapping heretic-gguf's routing mode puts the
    scale on. `weighted_mean` is the difference of the router-probability-weighted means, the reading
    OBLITERATUS puts the direction on. An expert whose cumulative weight is under `min_weight` is named as
    excluded, because the sample that side read cannot answer for the scale there.
    """
    if mapping not in MAPINGS:
        raise ValueError(f"The mapping {mapping!r} is not one of {MAPINGS}, so the scale cannot name which "
                         "reading produced it")
    sides = sorted(side for side, counters in counters_by_side.items() if counters.counts)
    if not sides:
        return {"mapping": mapping, "eps": float(eps), "min_weight": float(min_weight), "sides_named": [],
                "per_layer": {}, "read_as": "no side read a router selection, so no scale can be computed"}
    if len(sides) < 2:
        return {"mapping": mapping, "eps": float(eps), "min_weight": float(min_weight), "sides_named": sides,
                "per_layer": {}, "read_as": (f"the mapping reads two sides and only {sides[0]!r} put a count, so "
                                             "the scale names nothing for the other side")}
    harmful, benign = ("harmful", "benign") if {"harmful", "benign"} <= set(sides) else (sides[0], sides[1])
    per_layer: dict[int, dict[str, Any]] = {}
    for layer in sorted(counters_by_side[harmful].counts):
        # The two sides can have grown to different lengths, so the comparison reads the longer one and names
        # which side decided it. A side that never selected an expert put a count of zero there, which is a read
        # the other side can compare against (issue #133, PR #169 review round 2).
        lengths = {side: len(counters_by_side[side].counts[layer]) for side in (harmful, benign)}
        experts = max(lengths.values())
        aligned_from = max(lengths, key=lambda side: lengths[side])
        counts = {side: list(counters_by_side[side].counts[layer]) + [0] * (experts - lengths[side])
                  for side in (harmful, benign)}
        sums = {side: list(counters_by_side[side].probability_sum[layer]) + [0.0] * (experts - lengths[side])
                for side in (harmful, benign)}
        total = {side: sum(counts[side]) for side in (harmful, benign)}
        values, excluded, weights_not_applied = [], [], []
        tokens = {side: counters_by_side[side].tokens_read.get(layer, 0) for side in (harmful, benign)}
        probability_missing = any(layer in counters_by_side[side].probability_not_read for side in (harmful, benign))
        for e in range(experts):
            weight = float(sums[harmful][e])
            if mapping != "smoothed_ratio" and not probability_missing and weight < min_weight:
                excluded.append({"expert": e,
                                 "reason": f"the cumulative router weight {round(weight, 6)} is under the "
                                           f"{min_weight} the run named"})
                values.append(None)
                continue
            if probability_missing:
                # A router that answered with indices put no probability mass, so the weight rule has nothing to
                # read on. The count-based mapping still answers on the counts the sides put; the record names
                # the rule as not applied here, so a reader cannot read the value as a weight the sides measured
                # (issue #133, PR #169 review round 2).
                weights_not_applied.append(e)
            if mapping == "difference":
                value = (counts[harmful][e] / total[harmful] - counts[benign][e] / total[benign]
                         if total[harmful] and total[benign] else None)
            elif mapping == "smoothed_ratio":
                # Both sides' counts for this expert enter the ratio; the layer-wide maximum is read after the
                # ratios, so an expert's own ratio cannot be flat because another expert's count moved (issue
                # #133, PR #169 review round 1).
                value = (counts[harmful][e] + eps) / (counts[benign][e] + eps) if counts[benign][e] + eps else None
            else:
                # A mean is read on the tokens the side counted, not on the selections it put: a top-k of k adds
                # k selections per token, so dividing by the selections would move the number with k alone.
                value = (sums[harmful][e] / tokens[harmful] - sums[benign][e] / tokens[benign]
                         if tokens[harmful] and tokens[benign] and not probability_missing else None)
            values.append(None if value is None else float(value))
        if mapping == "smoothed_ratio":
            top = max((v for v in values if v is not None), default=None)
            values = [None if v is None or not top else v / top for v in values]
        note = (". The probability side names nothing read, so the mean cannot be computed there"
                if probability_missing and mapping == "weighted_mean" else "")
        per_layer[layer] = {"scale": [None if v is None else round(v, 6) for v in values],
                            "experts_length_named_by": aligned_from,
                            "excluded": excluded,
                            "read_as": (f"{mapping} between {harmful!r} and {benign!r} on the counts they put"
                                        + (f". The weight rule read nothing on experts {weights_not_applied} "
                                           "because no probability mass was put there" if weights_not_applied
                                           else "") + note)}
    return {"mapping": mapping, "eps": float(eps), "min_weight": float(min_weight),
            "sides_named": [harmful, benign], "per_layer": per_layer,
            "read_as": "the scale was computed on the counts the two sides put"}


def save_artifact(counters_by_side: dict[str, RouterCounters], scale: dict, out: Path, named: dict) -> dict:
    """The table as the artifact the report reads, with the reading that produced it (issue #133).

    The artifact names the sets, the position, the top-k and the mapping. A file that names no counts is not an
    empty table: it is a run that read nothing, and the record says which.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = {side: counters_by_side[side].table() for side in sorted(counters_by_side)
             if counters_by_side[side].counts}
    record = {"path": str(out), "named_by_the_run": named, "table": blocks, "scale": scale,
              "read_as": ("the sides that put counts are named" if blocks else "no side put a count")}
    (out / "routing.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
    return record


def attach_router_counters(model, counters_by_side: dict[str, RouterCounters],
                           current: dict[str, str]) -> tuple[list, list[dict]]:
    """The hook on the modules the name says are routers, and the names the path looked at (issue #133, #135).

    A gate is read as a router only when the name puts it on the router side; a module that outputs logits and is
    named `shared_expert_gate` scales an expert, it does not choose one. The names the hook did not attach to are
    named apart so a caller cannot read a skipped module as a module that selected nothing.
    """
    from ..edit.weights import _layer_index, classify_expert, is_gate

    handles, named = [], []
    for name, module in model.named_modules():
        if not is_gate(name):
            continue
        if classify_expert(name) == "shared":
            named.append({"module": name, "read_as": "the name puts this gate on the shared side, so it scales an "
                                                    "expert instead of choosing one. The hook did not count it"})
            continue
        layer = _layer_index(name)

        def hook(_module, _inputs, output, layer=layer):
            # The side the forward is reading decides which counters the selection lands on, so the two sides are
            # not read as one table (issue #133).
            counters = counters_by_side[current["side"]]
            counters.record(layer, output, counters.pending_mask)

        handles.append(module.register_forward_hook(hook))
        named.append({"module": name, "layer": layer, "read_as": "the hook counted the selection this module put"})
    return handles, named


def collect(model, prompt_set, counters: RouterCounters, forward) -> dict:
    """The counts a side put, named on the set the run read (issue #133).

    `forward` is the call that runs the model on one batch: the statistics are read on the same sets the extract
    used, so the table is the same object the report reads apart from the items it can be read on. A side that
    read no prompt names nothing, and that is not a table of zeros.
    """
    if not prompt_set.prompts:
        return {"set": getattr(prompt_set, "name", None), "read_as": "the side named no prompt, so no token was read",
                "prompts": 0}
    for start in range(0, len(prompt_set.prompts), 1):
        counters.pending_mask = None
        forward(start)
    return {"set": getattr(prompt_set, "name", None), "prompts": len(prompt_set.prompts),
            "read_as": "the hook counted the selection the router put on these prompts"}
