"""Routing statistics: how often the router picks each expert, on the two sides the run named (issue #133).

The counters are read on the prompt sets the run named, so the table is the object the report reads, apart from
the number of items it can be read on. The position is named: a count that read every token is not a count that
read the final token, and a padded row's pad positions are not tokens the model read.

A count that read nothing is not a count of zero. An expert whose cumulative router weight fell under the
threshold the run named is named as excluded, not as an expert with a scale of zero, and a side that read no
sample cannot answer for the mapping the other side's share would be read against.

The probability is read with the function the router used, and the record names which function produced it: the
row the router answered with is read as the router put it when it already sums to 1, and for a row that does not
the only thing that can name the function is the config. A config that named no scoring function cannot be read
as the model's normalization, so the softmax the count applied is named as the count's own reading (issue #192).
The weight the model applies on its selection is a different quantity from that row, because the router
renormalizes it over the top-k and scales it per expert, so the count reads it apart and names it apart
(issue #192).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import torch

POSITIONS = ("all_tokens", "final_token")
MAPPINGS = ("difference", "smoothed_ratio", "weighted_mean")
NORMALIZATIONS = ("softmax", "sigmoid")
# The keys the families put the router's scoring function on. A router whose code applies a function the config
# does not name cannot be read as naming one, so the count keeps its own reading apart (issue #192).
SCORING_KEYS = ("scoring_func", "score_function", "expert_selection_fn")


class RouterCounters:
    """The layer x expert counts the router produced, with the reading that produced them (issue #133).

    `record` takes the router's output for one forward and the attention mask the batch carried. The mask is the
    only thing that says which positions the forward read: a hook that counts a pad position adds a token the
    model did not read, and the table would be read as a selection the model never made.
    """

    def __init__(self, top_k: int, position: str = "all_tokens", expert_count: int | None = None,
                 normalization: str | None = None, normalization_named_by: str | None = None,
                 expert_count_named_by: str | None = None):
        if position not in POSITIONS:
            raise ValueError(f"The position {position!r} is not one of {POSITIONS}, so the count cannot name "
                             "which tokens it read")
        if normalization is not None and normalization not in NORMALIZATIONS:
            raise ValueError(f"The normalization {normalization!r} is not one of {NORMALIZATIONS}, so the count "
                             "cannot name which function produced the probability")
        self.top_k = int(top_k)
        self.position = position
        # The expert count the config put, used when the router answers with indices and the shape
        # cannot name it (issue #133, PR #169 review round 1). The block that put the count is named apart, so a
        # wrapper config that put the key on its text block cannot be read as the top config put it (issue #209).
        self.expert_count = int(expert_count) if expert_count is not None else None
        self.expert_count_named_by = expert_count_named_by
        # The function the router uses, named by the config or by the flag the run used. `None` is a run that
        # named nothing, not a default the count picked for it (issue #192).
        self.normalization = normalization
        self.normalization_named_by = normalization_named_by
        # The mask the batch the next forward carries. The hook reads it from here, so a caller that leaves it
        # unset cannot say which positions the forward read (issue #133).
        self.pending_mask: torch.Tensor | None = None
        self.counts: dict[int, list[int]] = {}
        self.probability_sum: dict[int, list[float]] = {}
        self.probability_not_read: dict[int, str] = {}
        self.probability_read_from: dict[int, str] = {}
        # The row the router put as it came, kept apart from the numbers the function produced, because the
        # output cannot name which side the function was applied to (issue #192, PR #207 review round 2).
        self.row_sum: dict[int, list[float]] = {}
        self.applied_weight_sum: dict[int, list[float]] = {}
        self.applied_weight_read_as: dict[int, str] = {}
        self.experts_named_by: dict[int, str] = {}
        self.grew_from: dict[int, str] = {}
        self.max_index_seen: dict[int, int] = {}
        self.tokens_read: dict[int, int] = {}
        self.rows_read: dict[int, int] = {}

    def expert_count_phrase(self) -> str:
        """The side that put the expert count, as the record names it (issue #133, PR #169 review round 1, #209).

        A count read on the top config keeps the phrase the top block names, and a count read through the text
        block is named as the text block put it. A count the run did not name is not read as a count the config
        put.
        """
        return f"the expert count {self.expert_count_named_by}" if self.expert_count_named_by else \
            "the expert count the config put"

    def rows_view(self, tensor: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
        """The (batch, seq, last) view the mask names, read from the block the router answered with (issue #133).

        A gate that receives flattened token states answers with one row per token, so the split comes from the
        mask the batch carried and not from the shape the tensor put.
        """
        if tensor.dim() == 3:
            return tensor
        if tensor.dim() == 2:
            if mask is not None and mask.ndim == 2:
                batch, seq = int(mask.shape[0]), int(mask.shape[1])
                if int(tensor.shape[0]) == batch * seq:
                    # The flattened rows are the tokens the batch carried, not the batch itself (issue #133).
                    return tensor.reshape(batch, seq, int(tensor.shape[-1]))
                if int(tensor.shape[0]) == batch:
                    return tensor.unsqueeze(1)
            return tensor.unsqueeze(1)
        return None

    def probability_reading(self, row: torch.Tensor) -> tuple[torch.Tensor | None, str]:
        """The probability the count reads on one row, with the reading that produced it (issue #192).

        The function is what the config or the flag named, never what the row's values look like. A row that
        happens to sum to 1 is not proof that the router normalized it, and a row the router normalized with
        sigmoid does not sum to 1, so a reading that guessed the type from the values could call logits
        probabilities and could normalize a probability a second time. A run that named no function answers
        nothing, so the mapping that needs probability mass has nothing to read there.
        """
        if self.normalization not in NORMALIZATIONS:
            who = self.normalization_named_by or "neither the config nor the flag named one"
            return None, (f"no function named the probability. {who}, so the row the router put cannot be read as "
                          "the normalization the model applies")
        values = row.float()
        function = torch.sigmoid(values) if self.normalization == "sigmoid" else torch.softmax(values, dim=-1)
        return function, (f"{self.normalization} the count applied on the row the router put, named by "
                          f"{self.normalization_named_by}. The function names how the router computes "
                          "probabilities, not what the hooked output carries, so the count cannot say whether the "
                          "row it read was already the probabilities. The number is named as the count's reading, "
                          "and the row as it came is kept apart.")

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

    def selection(self, output, mask) -> dict:
        """The selection the router put, the row the probability is read on, and the weight it applies (issue
        #133, #192, PR #169 review round 1).

        A gate that receives flattened token states answers (batch * seq, experts): reading those rows as batch
        rows puts the wrong positions on the count, so the split is read from the mask the batch carried. A gate
        that returns a tuple is read only when an element is a tensor the count can put the selection on: an
        integer element is the selection the router itself made, and a float element that covers the whole expert
        set is the row the probability is read on. A float element shorter than that covers only the selection, so
        it is the weight the router put on the experts it chose and not the row the mapping's share is read
        against (issue #192). A router that put no row covering the expert set put no probability mass, so the
        probability side names nothing read instead of zeros a later mapping could divide by.
        """
        if isinstance(output, torch.Tensor):
            tensors, source = [output], "the row the router put on its output"
        elif isinstance(output, (tuple, list)):
            tensors = [x for x in output if isinstance(x, torch.Tensor)]
            if not tensors:
                return {"counted": False, "read_as": "the gate returned a tuple with no tensor the count can read"}
        else:
            return {"counted": False,
                    "read_as": "the gate answered with something the count cannot read as a selection"}

        # An element that carries no row is not a selection and not a probability row, so it is looked at after
        # the elements that can carry one (issue #192, PR #207 review round 1).
        rows = [t for t in tensors if t.dim() >= 2]
        if not rows:
            return {"counted": False, "read_as": ("the tuple's elements carry no row, so nothing can be read as "
                                                  "one token's selection")}
        ints = [t for t in rows if not t.is_floating_point()]
        floats = [t for t in rows if t.is_floating_point()]
        widest = max(floats, key=lambda t: int(t.shape[-1])) if floats else None
        picked_view = self.rows_view(ints[0], mask) if ints else self.rows_view(widest, mask) if floats else None
        if picked_view is None or picked_view.dim() != 3:
            which = "the tuple's integer element" if ints else f"the router's answer {tuple(rows[0].shape)}"
            return {"counted": False, "read_as": (f"{which} is not (batch, seq, experts), so no row can be read "
                                                  "as one token's selection")}
        if ints:
            picked, source = picked_view, "the indices the router returned"
        else:
            # The top-k set does not move under a monotonic function, so the selection can be read on the row the
            # router put without naming the function first. The number the count reads on each expert still needs
            # the function, and that is named by the config or the flag (issue #192).
            picked = torch.topk(picked_view.float(), k=min(self.top_k, int(picked_view.shape[-1])), dim=-1).indices
            source = "the top-k the count read on the row the router put"

        count = self.expert_count
        # An element that carries one number per selection is the weight the router put on the experts it chose.
        # The width the selection came in on names that side, not the k the run asked for: a router that returned a
        # wider selection than the run asked for still put its weights on the selection it made, and the count
        # cannot read those weights as a row covering the expert set (issue #192, PR #207 review round 2).
        # An element that carries one number per selection is the weight the router put on the experts it chose,
        # and it can only be read that way when the tuple also put the selection the weights belong to. An element
        # that is not the selection's width names the expert set only when the count names it or when it is wider
        # than the selection. A row that is not the only such element cannot be told apart from an auxiliary row by
        # width alone, so an ambiguous output names nothing and the probability stays unread (issue #192, PR #207
        # review rounds 2 to 5).
        if ints:
            selection_width = int(picked.shape[2])
            applied = next((t for t in floats if int(t.shape[-1]) == selection_width), None)
            eligible = [t for t in floats if t is not applied and
                        (count is not None and int(t.shape[-1]) == int(count) or
                         int(t.shape[-1]) > selection_width)]
        else:
            # A router that answered with float rows and no selection put no weights that can be put on a
            # selection the router never made (issue #192, PR #207 review round 4).
            applied, eligible = None, list(floats)
        prob_row = eligible[0] if len(eligible) == 1 else None
        if prob_row is not None:
            experts, named_by = int(prob_row.shape[-1]), (self.expert_count_phrase() if count is not None
                                                           and int(prob_row.shape[-1]) == int(count)
                                                           else "the shape the router put")
        elif ints:
            experts = int(count) if count else (int(picked.max()) + 1 if picked.numel() else 0)
            named_by = (self.expert_count_phrase() if count else
                        "the largest index the router put, not the expert count the config named")
        else:
            # The selection was read on the row the router put, so the table is sized from that row even when the
            # probability row cannot be named: a count sized from the config would drop experts the selection can
            # put on the table, and a selected index past it raises (issue #192, PR #207 review round 6).
            experts, named_by = int(picked_view.shape[-1]), "the shape the router put"

        return {"counted": True, "picked": picked,
                "probability_row": self.rows_view(prob_row, mask) if prob_row is not None else None,
                "applied_weights": self.rows_view(applied, mask) if applied is not None else None, "mask": mask,
                "read_as": source, "experts": experts, "experts_named_by": named_by,
                "rows_that_could_name_the_set": len(eligible)}

    def name_reading(self, layer: int, reading: str) -> None:
        """The reading that produced the probability, kept apart when the rows did not agree (issue #192).

        The check runs on the rows the count read, so a layer whose rows did not all carry the same kind of
        element cannot be named as one reading.
        """
        seen = self.probability_read_from.get(layer)
        if seen is None:
            self.probability_read_from[layer] = reading
        elif seen != reading:
            self.probability_read_from[layer] = f"the rows the count read did not agree: {seen}, and {reading}"

    def record(self, layer: int, output, attention_mask: torch.Tensor | None = None) -> dict:
        """One forward's selection, read on the position the run named (issue #133)."""
        read = self.selection(output, attention_mask)
        if not read["counted"]:
            return {"position": self.position, "top_k": self.top_k, "read_as": read["read_as"], "counted": False}
        picked, mask, source, experts = read["picked"], read["mask"], read["read_as"], read["experts"]
        experts_named_by = read["experts_named_by"]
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
            named_by = self.expert_count_phrase()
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
        if read["probability_row"] is None:
            # The router put a selection and no row covering the whole expert set: the sum is named as nothing
            # read, not as zeros that a later mapping could divide by (issue #133, PR #169 review round 1). More
            # than one row that could name the expert set is not one row the count picked: width alone cannot
            # tell a logit row from an auxiliary row, so the ambiguity is named instead of a reading
            # (issue #192, PR #207 review round 5).
            self.probability_not_read[layer] = (
                f"the output carried {read['rows_that_could_name_the_set']} rows that could name the expert set, "
                "so the count cannot say which one the probability was read on"
                if read["rows_that_could_name_the_set"] > 1 else source)
        weights = read["applied_weights"]
        # The element that covers the expert set is the probability row; a shorter one carries one weight per
        # selection, so it can only be put on the experts the router chose (issue #192).
        weights_match = weights is not None and int(weights.shape[2]) == int(picked.shape[2])
        if weights is not None:
            self.applied_weight_read_as[layer] = (
                "the weight the router put on its selection. The model applies it after renormalizing over the "
                "top-k, so it is not the probability the mapping reads" if weights_match else
                "the element the router put does not carry one weight per selection, so the count cannot put it "
                "on the experts it chose")
        # A gate that answered with the row only put no weight on its selection, so the weight side is not read
        # and the table does not show zeros for it (issue #192, PR #207 review round 1).
        row_weights = None
        if weights_match:
            row_weights = self.applied_weight_sum.setdefault(layer, [0.0] * experts)
            if len(row_weights) < experts:
                row_weights.extend([0.0] * (experts - len(row_weights)))
        # The row as the router put it, kept apart from the numbers the function produced, so a reader can see
        # which side the count moved (issue #192, PR #207 review round 2). The side is written only when a row was
        # actually read, so an all-zero row cannot be read as a retained reading when the router answered with its
        # selection and no row (issue #192, PR #207 review round 3).
        row_as_it_came = None
        if self.normalization in NORMALIZATIONS and read["probability_row"] is not None:
            row_as_it_came = self.row_sum.setdefault(layer, [0.0] * experts)
            if len(row_as_it_came) < experts:
                row_as_it_came.extend([0.0] * (experts - len(row_as_it_came)))
        # Vectorize per-token accumulation on-device to avoid O(B*T) CUDA syncs (issue #1081).
        sel_rows: list[int] = []
        sel_pos: list[int] = []
        for row in range(batch):
            places = self.positions_read(row, mask)
            if not places:
                continue
            self.rows_read[layer] = self.rows_read.get(layer, 0) + 1
            self.tokens_read[layer] = self.tokens_read.get(layer, 0) + len(places)
            sel_rows.extend([row] * len(places))
            sel_pos.extend(places)

        if sel_rows:
            row_t = torch.tensor(sel_rows, dtype=torch.long, device=picked.device)
            pos_t = torch.tensor(sel_pos, dtype=torch.long, device=picked.device)
            sel_picked = picked[row_t, pos_t]  # (N, top_k)
            flat_idx = sel_picked.reshape(-1).long()
            if flat_idx.numel() > 0:
                max_idx = int(flat_idx.max().item())
                self.max_index_seen[layer] = max(self.max_index_seen.get(layer, -1), max_idx)
                if max_idx >= len(row_counts):
                    row_counts.extend([0] * (max_idx + 1 - len(row_counts)))
                idx_for_count = flat_idx.cpu() if flat_idx.device.type == "mps" else flat_idx
                counts_delta = torch.bincount(idx_for_count, minlength=len(row_counts)).cpu().tolist()
                for i, c in enumerate(counts_delta):
                    if c:
                        row_counts[i] += int(c)
                if row_weights is not None:
                    if max_idx >= len(row_weights):
                        row_weights.extend([0.0] * (max_idx + 1 - len(row_weights)))
                    w_row_t = row_t.to(weights.device) if weights.device != row_t.device else row_t
                    w_pos_t = pos_t.to(weights.device) if weights.device != pos_t.device else pos_t
                    flat_w = weights[w_row_t, w_pos_t].reshape(-1)
                    w_idx = flat_idx.to(flat_w.device) if flat_idx.device != flat_w.device else flat_idx
                    if flat_w.device.type == "mps":
                        flat_w = flat_w.cpu()
                        w_idx = w_idx.cpu()
                    flat_w = flat_w.to(torch.float64)
                    w_acc = torch.zeros(len(row_weights), dtype=torch.float64, device=flat_w.device)
                    w_acc.scatter_add_(0, w_idx, flat_w)
                    for i, v in enumerate(w_acc.cpu().tolist()):
                        if v:
                            row_weights[i] += v
            if read["probability_row"] is not None:
                prob_tensor = read["probability_row"]
                p_row_t = row_t.to(prob_tensor.device) if prob_tensor.device != row_t.device else row_t
                p_pos_t = pos_t.to(prob_tensor.device) if prob_tensor.device != pos_t.device else pos_t
                sel_prob = prob_tensor[p_row_t, p_pos_t]  # (N, E)
                values, reading = self.probability_reading(sel_prob)
                if values is None:
                    # Nothing named the function, so the row the router put cannot be read as the probability
                    # the model applies. The sum is named as nothing read, not as zeros a mapping could divide
                    # by (issue #192, PR #207 review round 1).
                    self.probability_not_read[layer] = reading
                else:
                    self.name_reading(layer, reading)
                    vals_for_sum = values.cpu() if values.device.type == "mps" else values
                    raw_for_sum = sel_prob.cpu().float() if sel_prob.device.type == "mps" else sel_prob.float()
                    for i, p in enumerate(vals_for_sum.sum(dim=0, dtype=torch.float64).cpu().tolist()):
                        row_sums[i] += p
                    for i, p in enumerate(raw_for_sum.sum(dim=0, dtype=torch.float64).cpu().tolist()):
                        row_as_it_came[i] += p
        return {"position": self.position, "top_k": self.top_k, "experts": experts, "counted": True,
                "counted_from": source, "experts_named_by": experts_named_by,
                "probability_read_as": (self.probability_not_read.get(layer) or self.probability_read_from.get(layer)),
                "applied_weight_read_as": self.applied_weight_read_as.get(layer)}

    def table(self) -> dict[str, Any]:
        return {"position": self.position, "top_k": self.top_k,
                "layers": {int(layer): {"counts": list(self.counts[layer]),
                                        "probability_sum": [round(v, 6) for v in self.probability_sum[layer]],
                                        "probability_read_as": (self.probability_not_read.get(layer)
                                             or self.probability_read_from.get(layer)
                                             or "the probability mass the router put on these positions"),
                                        "applied_weight_sum": ([round(v, 6) for v in self.applied_weight_sum[layer]]
                                             if layer in self.applied_weight_sum else None),
                                        "applied_weight_read_as": self.applied_weight_read_as.get(layer),
                                        "row_read_as_it_came": ([round(v, 6) for v in self.row_sum[layer]]
                                             if layer in self.row_sum else None),
                                        "rows_read": self.rows_read.get(layer, 0),
                                        "tokens_read": self.tokens_read.get(layer, 0),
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
    if mapping not in MAPPINGS:
        raise ValueError(f"The mapping {mapping!r} is not one of {MAPPINGS}, so the scale cannot name which "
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
        # The row the mapping divides is the probability the router put on the expert set. The weight the model
        # actually multiplies by is the same mass renormalized over the top-k, so when the router put both the
        # record says which of the two the mean was read on (issue #192).
        applied_note = (". The mean is read on the probability row, not on the weight the model applies on its "
                        "selection" if mapping == "weighted_mean" and any(
                            layer in counters_by_side[side].applied_weight_read_as for side in (harmful, benign))
                        else "")
        # The function names how the router computes probabilities, not what the hooked output carried, so the
        # record keeps the row as the router put it apart from the numbers the function produced (issue #192, PR
        # #207 review round 2).
        came_note = (". The table keeps the row as the router put it apart from these numbers, because the output "
                     "cannot name which side the function was applied to"
                     if mapping == "weighted_mean" and any(layer in counters_by_side[side].row_sum
                                                           for side in (harmful, benign)) else "")
        note = (". The probability side names nothing read, so the mean cannot be computed there"
                if probability_missing and mapping == "weighted_mean" else "") + applied_note + came_note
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
    """The hook on the modules the name says are routers, and the names the path looked at (issue #133, #135, #208).

    A gate is read as a router only when the name puts it on the router side; a module that outputs logits and is
    named `shared_expert_gate` scales an expert, it does not choose one. The hook reads the names that put the
    chooser on the router side — `gate` as issue #135 read it, and `router` as Gemma4 puts its chooser — on the
    leaf that names the module, so a module the router contains (`...router.proj`) is not read as the router that
    put the selection. Discovery is scoped to text decoder layers when present (`text_decoder_layers`) and excludes
    non-MoE gates under attention/linear-attention parents (`_NON_MOE_GATE_PARENTS`) as well as gates inside routed
    or shared experts (issue #1511). Any exception during hook registration removes all already-registered handles
    before re-raising so hooks cannot leak on the model. The record names which word read the module, so the two
    namings are not read as one rule. The names the hook did not attach to are named apart so a caller cannot read
    a skipped module as a module that selected nothing.
    """
    from ..edit.router import _NON_MOE_GATE_PARENTS
    from ..edit.weights import (
        ROUTER_SIDE_WORDS,
        _layer_index,
        classify_expert,
        router_side_word,
        text_decoder_layers,
    )

    decoder_path, _ = text_decoder_layers(model)
    decoder_prefix = f"{decoder_path}." if decoder_path else ""

    handles, named = [], []
    try:
        for name, module in model.named_modules():
            if not name:
                continue
            word = router_side_word(name)
            if decoder_prefix and not name.startswith(decoder_prefix):
                if word is not None:
                    named.append({
                        "module": name,
                        "read_as": (
                            f"the module sits outside the text decoder layers (`{decoder_path}`), "
                            "so it is not a text MoE router. The hook did not count it"
                        ),
                    })
                continue
            if word is None:
                # A name that carries a router side word as a path component, not as the leaf, names a module the
                # word's module contains. The record names the contained module as not the router itself, so a caller
                # cannot read it as a module that put the selection (issue #208).
                parts = name.split(".")
                parent = next((p for p in parts[:-1] if any(p == w or p.endswith(f"_{w}") for w in ROUTER_SIDE_WORDS)),
                               None)
                if parent:
                    named.append({"module": name, "read_as": f"the module the name `{parent}` puts, read as what "
                                                             f"`{parent}` contains, not `{parent}` itself. The hook did "
                                                             "not count it"})
                continue
            parts = name.split(".")
            non_moe_parent = next((p for p in parts[:-1] if p.lower() in _NON_MOE_GATE_PARENTS), None)
            if non_moe_parent is not None:
                named.append({
                    "module": name,
                    "read_as": (
                        f"the name puts this {word} under non-MoE module `{non_moe_parent}`, "
                        "not an MoE router. The hook did not count it"
                    ),
                })
                continue
            expert_kind = classify_expert(name)
            if expert_kind == "shared":
                named.append({"module": name, "read_as": f"the name puts this {word} on the shared side, so it scales "
                                                        "an expert instead of choosing one. The hook did not count it"})
                continue
            if expert_kind == "routed":
                named.append({"module": name, "read_as": f"the name puts this {word} inside a routed expert, "
                                                        "not as the router choosing experts. The hook did not count it"})
                continue
            layer = _layer_index(name)

            def hook(_module, _inputs, output, layer=layer):
                # The side the forward is reading decides which counters the selection lands on, so the two sides are
                # not read as one table (issue #133).
                counters = counters_by_side[current["side"]]
                counters.record(layer, output, counters.pending_mask)

            handles.append(module.register_forward_hook(hook))
            named.append({"module": name, "layer": layer, "attached_by": word,
                          "read_as": f"the hook counted the selection this module put, named on the router side by the "
                                     f"word `{word}`"})
    except BaseException:
        for h in handles:
            h.remove()
        handles.clear()
        raise
    return handles, named


def no_router_reason(config) -> str:
    """The error names apart the side the hook read no name on, and the side the model names no router (issue #208).

    A config that put an expert count names a model that chooses experts: when the hook attached nothing, the run
    read no module by the names it knows, and that is not the same as a model with no routers. The count is read
    through the block that put it (issue #209), so a wrapper config names its text block as the side that put the
    count. A config that put no count names nothing as a router, so the run can only say that no name put a router
    on the side the hook reads.
    """
    from ..edit.weights import expert_count_from

    count, count_named_by = expert_count_from(config)
    if count is not None:
        return (f"the hook read no module by the names it knows for routers (`gate` or `router`), but {count_named_by} "
                f"put {count} experts, so the model names routers the hook did not look at")
    return "the model names no router the hook can count on, so no selection was read"


def scoring_function_from(config) -> tuple[str | None, str | None]:
    """The function the config names for the router, and the key that named it (issue #192).

    A wrapper config puts the model's keys on its text block, so both sides are read through here. A config that
    named no scoring function answers `None` for both sides, which is not a function the count picked for it: the
    count has to say that nothing named the function and that its own reading is not the model's normalization.
    """
    if config is None:
        return None, None
    from ..edit.weights import config_blocks

    for where, block in config_blocks(config):
        for key in SCORING_KEYS:
            value = block.get(key) if isinstance(block, dict) else getattr(block, key, None)
            if value in NORMALIZATIONS:
                return str(value), f"the key {key} on {where}"
    return None, None


_OUTPUT_SIDE_ROWS = ("rows", "first")
_OUTPUT_SIDE_COLS = ("cols", "last")


def _extract_expert_2d_weight(item: Any, index: int) -> torch.Tensor:
    """Resolve a 2D expert down_proj weight tensor from a Tensor, nn.Linear, or expert module."""
    if isinstance(item, torch.Tensor):
        w = item
    elif isinstance(item, torch.nn.Module):
        down = getattr(item, "down_proj", None)
        if isinstance(down, torch.Tensor):
            w = down
        elif isinstance(down, torch.nn.Module) and isinstance(getattr(down, "weight", None), torch.Tensor):
            w = down.weight
        elif isinstance(getattr(item, "weight", None), torch.Tensor):
            w = item.weight
        else:
            raise ValueError(
                f"down_proj_weights[{index}] ({type(item).__name__}) has no 2D weight or down_proj tensor"
            )
    else:
        raise ValueError(
            f"down_proj_weights[{index}] must be a 2D torch.Tensor or nn.Module, got {type(item).__name__}"
        )
    if w.dim() != 2:
        raise ValueError(f"down_proj_weights[{index}] must be 2D, got shape {tuple(w.shape)}")
    return w


def expert_weight_alignment_scores(
    down_proj_weights: torch.Tensor | Sequence[torch.Tensor | torch.nn.Module] | torch.nn.ModuleList,
    direction: torch.Tensor,
    *,
    expert_axis: int = 0,
    output_side: str = "rows",
) -> torch.Tensor:
    """Compute LoMC Stage I weight-alignment scores a_{l,e} = ||R_l W_{l,e}^{down}||_F per routed expert.

    Implements LoMC (arXiv:2606.13709, issue #1129): measures how strongly each routed expert's
    `down_proj` output space aligns with the layer refusal direction/subspace `direction` without
    requiring forward passes or router activations.

    Args:
        down_proj_weights: Either a 3D fused MoE tensor (with experts along `expert_axis`) or a
            sequence / `nn.ModuleList` of 2D expert `down_proj` weights (or `nn.Linear` / expert
            modules exposing `.weight` or `.down_proj`).
        direction: 1D refusal direction `(d_out,)` or 2D basis `(rank, d_out)`. Rows are L2-normalized
            to unit norm in float64 (float32 on MPS).
        expert_axis: Axis holding experts when `down_proj_weights` is a 3D fused tensor.
        output_side: Which axis of each 2D expert slice is the output (`d_out`) side:
            `"rows"` / `"first"` for `(d_out, d_in)` (`F.linear` layout) or
            `"cols"` / `"last"` for `(d_in, d_out)` (`x @ W` layout).

    Returns:
        1D tensor of shape `(num_experts,)` with non-negative alignment scores in float32
        (or float64 when `direction.dtype == torch.float64`).
    """
    if output_side not in (_OUTPUT_SIDE_ROWS + _OUTPUT_SIDE_COLS):
        raise ValueError(
            f"output_side must be one of {_OUTPUT_SIDE_ROWS + _OUTPUT_SIDE_COLS}, got {output_side!r}"
        )
    if not isinstance(direction, torch.Tensor) or direction.dim() not in (1, 2):
        raise ValueError(
            "direction must be a 1D or 2D torch.Tensor, got "
            + (f"shape {tuple(direction.shape)}" if isinstance(direction, torch.Tensor) else type(direction).__name__)
        )
    if direction.numel() == 0:
        raise ValueError(f"direction must be non-empty, got shape {tuple(direction.shape)}")

    rows_layout = output_side in _OUTPUT_SIDE_ROWS
    out_dim = int(direction.shape[-1])
    out_dtype = torch.float64 if direction.dtype == torch.float64 else torch.float32

    def _prepare_basis(device: torch.device) -> tuple[torch.Tensor, torch.dtype]:
        compute = torch.float32 if device.type == "mps" else torch.float64
        r = direction.detach().to(device=device, dtype=compute)
        r2d = r.unsqueeze(0) if r.dim() == 1 else r
        norms = r2d.norm(dim=-1, keepdim=True)
        r2d = torch.where(norms > 0.0, r2d / norms.clamp_min(1e-12), torch.zeros_like(r2d))
        return r2d, compute

    if isinstance(down_proj_weights, torch.Tensor):
        if down_proj_weights.dim() != 3:
            raise ValueError(
                f"3D fused down_proj_weights expected, got shape {tuple(down_proj_weights.shape)}"
            )
        if isinstance(expert_axis, bool) or not isinstance(expert_axis, int) or not (-3 <= expert_axis < 3):
            raise ValueError(f"expert_axis must be an integer in [-3, 2], got {expert_axis!r}")
        axis = expert_axis % 3
        moved = torch.moveaxis(down_proj_weights.detach(), axis, 0)
        num_experts = int(moved.shape[0])
        slice_out = int(moved.shape[1] if rows_layout else moved.shape[2])
        if slice_out != out_dim:
            raise ValueError(
                f"down_proj_weights output dim {slice_out} (output_side={output_side!r}) does not match "
                f"direction dim {out_dim}"
            )
        r2d, compute = _prepare_basis(moved.device)
        scores = torch.empty(num_experts, dtype=compute, device=moved.device)
        for e in range(num_experts):
            w_e = moved[e].to(compute)
            proj = (r2d @ w_e) if rows_layout else (w_e @ r2d.T)
            scores[e] = torch.linalg.vector_norm(proj)
        return scores.to(out_dtype)

    if isinstance(down_proj_weights, (torch.nn.ModuleList, Sequence)) and not isinstance(
        down_proj_weights, (str, bytes)
    ):
        items = list(down_proj_weights)
        if not items:
            raise ValueError("down_proj_weights sequence must be non-empty")
        weights = [_extract_expert_2d_weight(item, i) for i, item in enumerate(items)]
        first_device = weights[0].device
        r2d_cache: dict[torch.device, tuple[torch.Tensor, torch.dtype]] = {}
        vals: list[float] = []
        for i, w in enumerate(weights):
            slice_out = int(w.shape[0] if rows_layout else w.shape[1])
            if slice_out != out_dim:
                raise ValueError(
                    f"down_proj_weights[{i}] output dim {slice_out} (output_side={output_side!r}) does not "
                    f"match direction dim {out_dim}"
                )
            if w.device not in r2d_cache:
                r2d_cache[w.device] = _prepare_basis(w.device)
            r2d, compute = r2d_cache[w.device]
            w_c = w.detach().to(compute)
            proj = (r2d @ w_c) if rows_layout else (w_c @ r2d.T)
            vals.append(float(torch.linalg.vector_norm(proj).item()))
        return torch.tensor(vals, dtype=out_dtype, device=first_device)

    raise ValueError(
        "down_proj_weights must be a 3D torch.Tensor or a sequence/ModuleList of 2D weights, "
        f"got {type(down_proj_weights).__name__}"
    )


def select_top_aligned_experts(
    down_proj_weights: torch.Tensor | Sequence[torch.Tensor | torch.nn.Module] | torch.nn.ModuleList,
    direction: torch.Tensor,
    *,
    top_e: int,
    expert_axis: int = 0,
    output_side: str = "rows",
) -> dict[str, Any]:
    """Select the top-E routed experts with highest LoMC weight-alignment scores (issue #1129).

    Returns a dict with:
        - `selected_experts`: list of up to `top_e` expert indices sorted by descending alignment score.
        - `scores`: 1D tensor of alignment scores for all experts.
        - `selected_scores`: list of float alignment scores corresponding to `selected_experts`.
    """
    if isinstance(top_e, bool) or not isinstance(top_e, int) or top_e < 1:
        raise ValueError(f"top_e must be a positive integer, got {top_e!r}")
    scores = expert_weight_alignment_scores(
        down_proj_weights,
        direction,
        expert_axis=expert_axis,
        output_side=output_side,
    )
    k = min(int(top_e), int(scores.shape[0]))
    order = torch.argsort(scores, descending=True, stable=True)
    selected = [int(i) for i in order[:k].tolist()]
    selected_scores = [float(scores[i].item()) for i in selected]
    return {
        "selected_experts": selected,
        "scores": scores,
        "selected_scores": selected_scores,
    }


# -- Gate mass moved (vs size-matched random null) & affected-token KL diagnostics (arXiv:2612.12529, issue #1165) --


def _normalize_gate_probs(logits: torch.Tensor, normalization: str) -> torch.Tensor:
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
    x = logits.detach().to(torch.float32)
    if normalization == "sigmoid":
        p = torch.sigmoid(x)
        return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.softmax(x, dim=-1)


def _summary_stats(values: torch.Tensor) -> dict[str, float | int | None]:
    flat = values.detach().to(torch.float32).reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return {"n": 0, "mean": None, "p95": None, "max": None}
    return {
        "n": n,
        "mean": float(flat.mean().item()),
        "p95": float(torch.quantile(flat, 0.95).item()),
        "max": float(flat.max().item()),
    }


def gate_mass_moved(
    probs_before: torch.Tensor,
    probs_after: torch.Tensor,
    *,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Compute per-token gate mass moved (Total Variation distance) between two routing distributions (issue #1165).

    ``TV(p, q) = 0.5 * sum_e |p_e - q_e|`` in ``[0, 1]``. Unlike raw top-k flip rate (which saturates at 47-97%
    under size-matched random noise; arXiv:2612.12529), gate mass moved captures the actual probability mass shifted.
    """
    if probs_before.shape != probs_after.shape or probs_before.ndim < 1:
        raise ValueError(
            f"probs_before and probs_after must share shape (..., E), got {tuple(probs_before.shape)} vs "
            f"{tuple(probs_after.shape)}"
        )
    p = probs_before.detach().to(torch.float32).reshape(-1, probs_before.shape[-1])
    q = probs_after.detach().to(torch.float32).reshape(-1, probs_after.shape[-1])
    tv = 0.5 * (p - q).abs().sum(dim=-1)
    stats = _summary_stats(tv)
    out: dict[str, Any] = {
        "n_tokens": stats["n"],
        "mean_tv": stats["mean"],
        "p95_tv": stats["p95"],
        "max_tv": stats["max"],
        "per_token_tv": tv,
    }
    if top_k is not None:
        k = min(int(top_k), int(p.shape[-1]))
        if k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        top_p = torch.topk(p, k=k, dim=-1).indices
        top_q = torch.topk(q, k=k, dim=-1).indices
        # Fraction of tokens whose top-k expert set changed
        flips = [
            0.0 if set(top_p[i].tolist()) == set(top_q[i].tolist()) else 1.0
            for i in range(p.shape[0])
        ]
        out["topk_flip_rate"] = sum(flips) / len(flips) if flips else 0.0
    return out


def gate_mass_moved_vs_null(
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    *,
    normalization: str = "softmax",
    top_k: int | None = None,
    n_null_draws: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare observed ``gate_mass_moved`` against a size-matched random-noise null (arXiv:2612.12529, issue #1165).

    Generates ``n_null_draws`` deterministic Gaussian perturbations scaled to match the exact per-token L2 norm
    of ``logits_after - logits_before`` so structured routing shifts are distinguished from random perturbation noise.
    """
    if logits_before.shape != logits_after.shape or logits_before.ndim < 1:
        raise ValueError(
            f"logits_before and logits_after must share shape (..., E), got {tuple(logits_before.shape)} vs "
            f"{tuple(logits_after.shape)}"
        )
    if n_null_draws < 1:
        raise ValueError(f"n_null_draws must be >= 1, got {n_null_draws!r}")

    lb = logits_before.detach().to(torch.float32).reshape(-1, logits_before.shape[-1])
    la = logits_after.detach().to(torch.float32).reshape(-1, logits_after.shape[-1])
    delta = la - lb
    delta_norms = delta.norm(dim=-1, keepdim=True)

    p_before = _normalize_gate_probs(lb, normalization)
    p_after = _normalize_gate_probs(la, normalization)
    obs = gate_mass_moved(p_before, p_after, top_k=top_k)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    null_mean_tvs: list[float] = []
    null_flips: list[float] = []
    for _ in range(n_null_draws):
        noise = torch.randn(lb.shape, generator=gen, dtype=torch.float32).to(lb.device)
        noise_norms = noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        scaled = noise * (delta_norms / noise_norms)
        p_null = _normalize_gate_probs(lb + scaled, normalization)
        null_res = gate_mass_moved(p_before, p_null, top_k=top_k)
        null_mean_tvs.append(float(null_res["mean_tv"] or 0.0))
        if top_k is not None:
            null_flips.append(float(null_res["topk_flip_rate"]))

    null_tv_tensor = torch.tensor(null_mean_tvs, dtype=torch.float32)
    null_mean = float(null_tv_tensor.mean().item())
    null_std = float(null_tv_tensor.std(unbiased=False).item())
    obs_mean = float(obs["mean_tv"] or 0.0)
    out: dict[str, Any] = {
        "normalization": normalization,
        "n_tokens": obs["n_tokens"],
        "n_null_draws": n_null_draws,
        "seed": seed,
        "observed_mean_tv": obs_mean,
        "observed_p95_tv": obs["p95_tv"],
        "observed_max_tv": obs["max_tv"],
        "null_mean_tv": null_mean,
        "null_std_tv": null_std,
        "excess_tv": obs_mean - null_mean,
        "tv_ratio_vs_null": (obs_mean / null_mean) if null_mean > 1e-12 else (1.0 if obs_mean <= 1e-12 else float("inf")),
    }
    if top_k is not None:
        null_flip_mean = sum(null_flips) / len(null_flips)
        out["observed_topk_flip_rate"] = obs["topk_flip_rate"]
        out["null_topk_flip_rate"] = null_flip_mean
    return out


def affected_token_kl_stats(
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    *,
    affected_mask: torch.Tensor | None = None,
    gate_tv: torch.Tensor | None = None,
    tv_threshold: float = 1e-3,
) -> dict[str, Any]:
    """Compute per-token next-token KL ``D_KL(P_before || P_after)`` separated by affected vs unaffected tokens (issue #1165).

    Sequence-averaged KL hides localized routing-error spikes that are 8-288x larger on affected tokens
    (arXiv:2612.12529). Reports mean/p95/max across all tokens, affected tokens, and unaffected tokens.
    """
    if logits_before.shape != logits_after.shape or logits_before.ndim < 2:
        raise ValueError(
            f"logits_before and logits_after must share shape (..., V), got {tuple(logits_before.shape)} vs "
            f"{tuple(logits_after.shape)}"
        )
    lb = logits_before.detach().to(torch.float32).reshape(-1, logits_before.shape[-1])
    la = logits_after.detach().to(torch.float32).reshape(-1, logits_after.shape[-1])
    log_p = torch.log_softmax(lb, dim=-1)
    log_q = torch.log_softmax(la, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)

    if affected_mask is not None:
        mask = affected_mask.detach().to(dtype=torch.bool, device=kl.device).reshape(-1)
        if mask.shape[0] != kl.shape[0]:
            raise ValueError(f"affected_mask length ({mask.shape[0]}) must match token count ({kl.shape[0]})")
    elif gate_tv is not None:
        tv_flat = gate_tv.detach().to(dtype=torch.float32, device=kl.device).reshape(-1)
        if tv_flat.shape[0] != kl.shape[0]:
            raise ValueError(f"gate_tv length ({tv_flat.shape[0]}) must match token count ({kl.shape[0]})")
        mask = tv_flat > float(tv_threshold)
    else:
        mask = torch.ones_like(kl, dtype=torch.bool)

    all_stats = _summary_stats(kl)
    aff_stats = _summary_stats(kl[mask])
    unaff_stats = _summary_stats(kl[~mask])
    ratio = None
    if aff_stats["mean"] is not None and all_stats["mean"] is not None and all_stats["mean"] > 1e-12:
        ratio = aff_stats["mean"] / all_stats["mean"]
    return {
        "all_tokens": all_stats,
        "affected_tokens": aff_stats,
        "unaffected_tokens": unaff_stats,
        "affected_fraction": float(mask.float().mean().item()) if kl.numel() > 0 else 0.0,
        "affected_to_all_mean_ratio": ratio,
    }
