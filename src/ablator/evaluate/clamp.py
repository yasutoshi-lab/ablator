"""The clamp level and the conditional firing a hook runs with (issue #152).

The hook's `full` projection takes the whole component on the direction out of every row it reads, which is the
same intervention as the weight edit. AbliteratedOutTheBox does two things the weight edit cannot:

- `cur - gate * relu(r.cur - ref) * r`: only the part of the component past a level `ref` is taken out, so a row
  under the level writes nothing. `ref` is read as a percentile of the components the harmless set put.
- the intervention is enabled only when the component crosses a level: the hook reads a window of tokens, and an
  item whose component never crosses is left unchanged. On a benign input that is the point — nothing there is
  changed, so the KL and the over-refusal reading stay at the base model's numbers.

Neither is the weight edit the equivalence in `hooks.py` describes, so the record names which reading ran, names
the level and the window as the side that put them, and names the fired share per set. A row under the level is
not read as a removal of 0: it wrote nothing. An item the window closed without a crossing is named as unchanged,
not as an item that crossed and was read as 0. The gate's multiplier is the strength the run named for that layer,
not a constant the engine puts by itself.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from .refusal import REFUSAL_LABELS, answer_segment, judge_answer

# Which way the rows of a stored basis point, for a reading handed the basis from its row 0 (issue #843).
BASIS_ROW_ORIENTATION = ("row 0 points the way the mean difference, or the method's direction, does, so a component "
                         "past the level on it is on the refusal side. Which way the rows after it point is not checked "
                         "here (a singular vector's sign is arbitrary, and a row a stage estimated on its own samples "
                         "is not read against the refusal side), so the side a level cuts on those rows is not named. A "
                         "basis written before issue #843 can carry row 0 the other way")
STAGE_ROW_ORIENTATION = ("not named: the stage's rows were cut from the stored basis after its row 0, so its first row "
                         "is not the refusal mean difference, and which way it points is not checked against the side "
                         "it reads (issue #843)")

# The two projection forms the engine can read. A value outside these is not a form the record can name, so the
# reading refuses it rather than defaulting to one side (issue #152).
PROJECTION_FORMS = ("full", "clamped")


# The rule an empty answer is read under. A record that does not name it counted an answer closed after the thinking
# with nothing written as compliant, so its shares are not this code's reading (issue #690, PR #760 review round 1).
EMPTY_ANSWER_RULE = "an empty answer is not judged and is left out of the share (issue #690)"

EQUIVALENCE_BREAKS_AT = ("the weight edit the projection is equivalent to applies to the whole component on every "
                         "row; this takes out only the part past a level, or only the rows it decided to change, so "
                         "the record cannot read it as the weight edit's number (issue #152)")
FIRING_BREAKS_AT = (". The firing decision is read on generated tokens and changes only the rows from the decision "
                    "on, so the prompt positions, the first generated token (chosen from the prompt's forward) and "
                    "the prompt's KV cache are always the base model's, even for an item that fired (issue #481)")
NEVER_CHANGED_BY_THE_FIRING = {
    "rows": ["the prompt positions", "the first generated token", "the prompt's KV cache"],
    "read_as": ("the decision is read on the tokens the model generated, and a row is changed only from the forward "
                "that decided on, so an item that fired still reads its prompt and its first token through the base "
                "model; the refusal share is that of this intervention, not of the weight edit or of the hook on "
                "every row (issue #481)")}
COMPARED_WITH = ("the weight-edit side on the same items under the same conditions. The two are the same intervention "
                 "only when the projection is the whole component on every row: a clamped or conditional reading is "
                 "not the weight edit, so the record keeps the two numbers apart (issue #152)")
FIRING_COMPARED_WITH = (". Under the conditional firing the prompt, the first generated token and the prompt's KV "
                        "cache are the base model's on every item, so its refusal share is not read in the weight "
                        "edit's column (issue #481)")


def name_what_the_firing_never_changes(record: dict) -> dict:
    """Put the issue #481 reading on a clamp record written before it, so a record `--resume` reuses names it too
    (PR #526 review round 1). The firing ran the same way before, so the numbers stand; only the reading is added.
    """
    if (record.get("conditions") or {}).get("fire_above") is None:
        return record
    entries = [record.get("level_pass")] + list((record.get("per_set") or {}).values())
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("never_changed_by_the_firing") is None:
            entry["never_changed_by_the_firing"] = dict(NEVER_CHANGED_BY_THE_FIRING)
        if "issue #481" not in str(entry.get("equivalence_breaks_at") or ""):
            entry["equivalence_breaks_at"] = EQUIVALENCE_BREAKS_AT + FIRING_BREAKS_AT
    compared = record.get("compared_with")
    if isinstance(compared, dict) and "issue #481" not in str(compared.get("read_as") or ""):
        compared["read_as"] = COMPARED_WITH + FIRING_COMPARED_WITH
    return record


class ClampReading:
    """The form the run put, the level it named, and the decision the hook made (issue #152).

    Each number names which side decided it. A condition the run left unnamed is named as the default, not as the
    run's choice, and the default here is the whole projection on every row.
    """

    def __init__(self, *, projection_form: str = "full", reference: dict[int, float] | None = None,
                 percentile: float | None = None, read_on: str | None = None, fire_above: float | None = None,
                 lookahead_tokens: int | None = None, gate: dict[int, float] | None = None,
                 named_by: dict[str, str] | None = None, oracle_gate: bool | None = None):
        if projection_form not in PROJECTION_FORMS:
            raise ValueError(f"the run named {projection_form!r} as a projection form, which is neither of the two "
                             f"the engine reads ({', '.join(PROJECTION_FORMS)}), so the record cannot say whether "
                             "the whole component was taken out or only the part past a level")
        if oracle_gate is not None and not isinstance(oracle_gate, bool):
            raise TypeError(f"oracle_gate must be True, False, or None, got {type(oracle_gate).__name__}")
        self.projection_form = projection_form
        self.percentile = float(percentile) if percentile is not None else None
        self.read_on = read_on
        self.fire_above = float(fire_above) if fire_above is not None else None
        self.lookahead_tokens = int(lookahead_tokens) if lookahead_tokens is not None else None
        self.oracle_gate = oracle_gate
        self.reference = {int(layer): float(value) for layer, value in (reference or {}).items()}
        self.gate = {int(layer): float(value) for layer, value in (gate or {}).items()}
        # A phrase that names a flag is not the record's name for a condition the call did not put: a condition
        # left unnamed is named as the default, not as the call's choice (issue #152, review round 1).
        defaults = {
            "projection_form": ("the run named no form, so the whole component on the direction is taken out. "
                                "That is the projection the weight edit writes, not a clamp (issue #152)"),
            "percentile": "nothing put the percentile, so the level the clamp reads from is not a number this "
                          "run decided",
            "read_on": "nothing named the set the level was read on, so the record cannot say which items the "
                       "percentile came from",
            "fire_above": ("nothing put a firing level, so the hook writes on every row it reads. That is not a "
                           "conditional intervention (issue #152)"),
            "lookahead_tokens": ("nothing put a window, so the hook decides at the first row that crosses the "
                                 "level and keeps deciding for the rest of the answer (issue #152)"),
            "gate": ("the strength the run named for each layer is the multiplier. It is not a gate constant the "
                     "engine puts (issue #152)"),
        }
        for key, value in (("percentile", self.percentile), ("fire_above", self.fire_above),
                           ("lookahead_tokens", self.lookahead_tokens)):
            if value is not None and (named_by or {}).get(key):
                defaults[key] = named_by[key]
        if self.projection_form != "full" and (named_by or {}).get("projection_form"):
            defaults["projection_form"] = named_by["projection_form"]
        if self.read_on and (named_by or {}).get("read_on"):
            defaults["read_on"] = named_by["read_on"]
        self.named_by = defaults
        # The rows the hook read and the rows it changed, kept apart: a row under the level, a row before the
        # decision, and a row past a window that closed without a crossing all wrote nothing.
        # A set is read in batches, so the batch position is not the item: the first forward of a batch puts the
        # prompt, and that is where its positions are mapped to items in the order the prompts were put (issue
        # #152, review round 1).
        self.batch_items: dict[int, int] = {}
        self.next_item = 0
        # The order this set put its items, kept so a forward that never put a prompt can still name which item a
        # position belongs to (issue #152, review round 1).
        self.set_items: list | None = None
        self.mapping_named_by = None
        self.first_module_of_set = None
        # Which side the reading named each batch's prompt on, so a batch that put no generated token between two
        # prompts still names its own boundary (issue #152, review round 4).
        self.prompt_named_by = None
        # The batch the reading opened, so the boundary is not inferred from the length of a forward (issue #152,
        # review round 7).
        self.batch_opened = False
        self.batch_started = False
        # Which forward the reading is on, for the whole batch. The prompt is named by the first call the hook saw
        # for the batch; a hook fires at most once per forward, so the module that put that name cannot be in a
        # later call of the same forward. A row read by another module after the name was put cannot be told from
        # a generated token, so the reading names it as not read (issue #152, review round 12).
        self.batch_prompt_named_by = None
        # Whether the forward the reading is in put a generated token: set by the module that named the prompt when
        # it is called past the prompt, so the modules after it in that forward read the token too (issue #471).
        self.generated_forward = False

        self.state: dict[int, dict[str, Any]] = {}
        # Keyed by the module the hook read (or by the layer, for a caller that names no module): the components of
        # one layer's o_proj, down_proj and q/k/v inputs sit on different scales, so one level over their pooled
        # values is not the level of any of them (issue #479).
        self.components: dict[int | str, list[float]] = {}
        # The positions of the forward the model is in that the reading measures: the ones the attention mask put,
        # on a row that is still generating. None when the forward named no ids to read them from (issue #479).
        self.valid_positions: torch.Tensor | None = None
        self.positions_started = False
        self.finished_rows: torch.Tensor | None = None
        self.positions_watched = False
        # The end tokens the caller's generation stops on, when it names other than the model's config (issue #479).
        self.stop_ids: list[int] | None = None
        self.observations_not_masked = 0
        self.observe = False
        # The level pass measures the components and writes nothing, so it cannot apply a level it has not read
        # yet. `take` returns the component unchanged on that pass and the record names it as the measurement, not
        # as the part the clamp took out (issue #152, review round 1).
        self.measuring = False
        self.read_on_set: str | None = None
        self.not_read: list[dict] = []
        # Rows whose component sat under the level. Counted per hooked module call, like the rows read (issue
        # #152).
        self.rows_under_level = 0

    # --- the projection the hook applies ----------------------------------------------

    def take(self, layer: int, component: torch.Tensor, module_key: str | None = None) -> torch.Tensor | None:
        """The part of the component this form takes out (issue #152).

        The level is the one read on this module's own components when the reading put one (issue #479), and the
        layer's otherwise.

        A component under the level is read as writing nothing, not as a removal of 0. The scalar control is a
        scale, not a direction, so a level read on a set's components cannot be applied to it: the hook names that
        and runs the scaled identity, which is the reading the control path takes.
        """
        if component is None:
            return None
        if self.measuring:
            return component
        if self.projection_form != "clamped":
            return component
        level = (self.reference[module_key] if module_key is not None and module_key in self.reference
                 else self.reference.get(int(layer)))
        if level is None:
            raise ValueError(f"the clamp form has no level to read from for layer {int(layer)}, so the run cannot "
                             "be read as a clamp. The level has to come from the percentile the run named on the "
                             "set it put (issue #152)")
        # A tensor on the meta device answers no number, so the count is not read there: the test builds a hook on
        # a meta tensor to check which device the vector is read on, and a count would name a number the reading
        # could not answer (issue #152, review round 1).
        if component.device.type != "meta":
            self.rows_under_level += int((component < level).sum().item())
        return (component - level).clamp_min(0.0)

    def open_batch(self, n_items: int) -> None:
        """The batch this reading reads the items of, in the order the run put them (issue #152, review round 7).

        The first forward the hook saw for this batch is its prompt. A prompt that put one position cannot be told
        from a generated token by shape, so the batch is named here rather than inferred from a sequence length.
        """
        self.batch_items = {pos: self.next_item + pos for pos in range(int(n_items))}
        self.next_item += int(n_items)
        self.batch_opened = True
        self.batch_started = False
        self.batch_prompt_named_by = None
        # No forward of this batch has put a generated token yet (issue #471).
        self.generated_forward = False
        # The next forward is this batch's prompt, so no row of it has stopped (issue #479).
        self.positions_started = False
        self.finished_rows = None
        if self.mapping_named_by is None:
            self.mapping_named_by = ("the batch the reading opened before the forward ran, in the order the run put "
                                     "this set's items (issue #152, review round 7)")

    def fires(self) -> bool:
        return self.fire_above is not None or self.oracle_gate is not None

    def item_for(self, batch_position: int) -> int:
        """The item this batch position belongs to (issue #152, review round 1).

        A set read in several batches puts the same positions on every batch, so a position cannot name the item.
        The forward that put the prompt starts a batch, and the positions it holds are the items in the order the
        prompts were put.

        A reading that never saw a prompt put has no mapping of its own, so the position is read as the item's
        place in the order the run put this set. That is named as the order the run put, not as a prompt put the
        reading read (issue #152, review round 1).
        """
        if batch_position in self.batch_items:
            return self.batch_items[batch_position]
        raise KeyError(f"the reading has no item for batch position {batch_position}: the prompt put that maps a "
                       "position to an item was not read for this batch, so the decision cannot name which item it "
                       "made on (issue #152, review round 1)")

    def mask(self, sizes: torch.Tensor, is_prefill: bool | None, module_key: str = "hook") -> torch.Tensor:
        """Which rows this forward changes, and the decision state it updates (issue #152).

        `sizes` is the size of the component on the direction per batch row and per position. `is_prefill` is what
        the hook could read from the shape, or None when the forward answered one position and cannot tell a prompt
        from a generated token; the reading then names the first forward of the batch it opened as the prompt. The
        window is read on the tokens the model generated after the prompt, so the decision is not made on the text
        the call put. The window is advanced once per generated token, not once
        per hooked module: several modules read the same token, and a window that counted each of them would close
        before the tokens it names (issue #152, review round 1).
        """
        changed = torch.zeros(sizes.shape, dtype=torch.bool, device=sizes.device)
        # The module that first read the batch names its prompt, so this has to be put before the phase below is
        # read: the first call for the batch is the module's first call, and that call is the forward that put the
        # prompt (issue #152, review round 11).
        if self.first_module_of_set is None:
            self.first_module_of_set = module_key
        # The prompt is named by the forward that put it, and by the module that first read the set. A run that
        # generated no token between two batches (`--max-new-tokens 1`, or an answer that stopped at once) puts a
        # prompt for every batch, so the batch boundary is read from the prompt put and not from the length of the
        # forward before it (issue #152, review round 4).
        # The hook names the forward that put the prompt when the shape can say it. A forward that answered one
        # position answers no name, so the reading uses the batch it opened: the first forward for that batch is its
        # prompt. A caller that named the forward as a generated token is read as it named it (issue #152, review
        # round 7).
        if is_prefill is None:
            # The forward answered one position, so the shape names no side. The first call the hook saw for the
            # batch names its prompt, and the module that put that call cannot put a second call in the same
            # forward, so its later calls are read as generated tokens. A call by another module after the prompt
            # was named cannot be told: that module may have skipped the forward that put the prompt, so the rows
            # it read are named as not read (issue #152, review round 12). Without an opened batch the reading has
            # no name for the forward, so it reads the call as the caller read it.
            if not self.batch_opened:
                is_prompt = False
            elif not self.batch_started:
                is_prompt = True
                self.batch_started = True
                self.batch_prompt_named_by = module_key
            elif module_key == self.batch_prompt_named_by:
                is_prompt = False
                # The module that named the prompt runs first in every forward, so its call past the prompt opens a
                # forward that puts a generated token, and the modules that run after it in that forward read the
                # same token (issue #471).
                self.generated_forward = True
            elif self.generated_forward:
                # A call after the module that named the prompt read a generated token in this forward, so the row
                # is read as that token and any module whose component crosses can decide (issue #471).
                is_prompt = False
            else:
                is_prompt = None
        else:
            # A caller that named the forward read it as it named it (issue #152, review round 7). The name it put
            # for a generated-token forward closes the batch's prompt phase for the modules that run later in that
            # forward (issue #152, review round 11).
            is_prompt = bool(is_prefill)
            if self.batch_opened:
                # A name the caller put for a prompt forward belongs to the call that put it first, and it closes
                # the phase for the forwards after it: a module that reads a single-position call after the name
                # cannot be told from a generated token, so those rows are named as not read (issue #152, review
                # round 12).
                if is_prompt and self.batch_prompt_named_by is None:
                    self.batch_prompt_named_by = module_key
                self.batch_started = True
        if is_prompt and module_key == self.first_module_of_set:
            # The positions a batch's prompt holds are the items in the order the run put them. Several hooked
            # modules read the same prompt, so the mapping is put by the module that first saw this batch; a mapping
            # put by each of them would move the items and split the decision between them. When the reading opened
            # the batch it already named the items, so the prompt does not assign a second range (issue #152, review
            # round 8).
            if not self.batch_opened:
                self.batch_items = {pos: self.next_item + pos for pos in range(int(sizes.shape[0]))}
                self.next_item += int(sizes.shape[0])
            if self.prompt_named_by is None:
                self.prompt_named_by = (("the first call the hook saw for the batch this reading opened, by the "
                                         "module that named its prompt. A hook fires at most once per forward, so a "
                                         "call by another module after that name was put cannot be told from a "
                                         "generated token: those rows are named as not read, and the prompt name "
                                         "belongs to the call that put it (issue #152, review round 12).") if
                                        self.batch_opened else
                                        ("the prompt put by the module that first read this set, which named the "
                                         "items the batch holds (issue #152, review round 4)"))
        elif module_key == self.first_module_of_set and not self.batch_items:
            # No prompt forward put this batch, so the batch is read as the order the run put this set. The module
            # that first read the set names the batch, so a set read in several batches does not advance the order
            # once per hooked module for the same forward (issue #152, review round 1).
            if self.mapping_named_by is None:
                self.mapping_named_by = ("no prompt put was read for this set, so the batch is named as the order "
                                         "the run put this set's items, read from the first forward that put them. "
                                         "A set read in several batches puts the same positions on every batch, so "
                                         "the reading can only tell the batches apart when it names the order the "
                                         "run put; this reading put no order of its own, so the same positions are "
                                         "read as the same items on every batch (issue #152, review round 1)")
            self.batch_items = {pos: self.next_item + pos for pos in range(int(sizes.shape[0]))}
            self.next_item += int(sizes.shape[0])
        # The first forward of the batch this reading opened named its prompt; the forwards after it are read as the
        # tokens the model generated (issue #152, review round 7). The phase is closed by the call that cannot be
        # that forward, which is put above, so the modules that run later in the same forward still read it as the
        # prompt (issue #152, review round 11).
        if sizes.device.type == "meta":
            # A meta tensor carries a shape, not a number, so the level cannot be read against it. The reading names
            # the decision as not read there; a run that named no level writes on every row it reads, which is the
            # shape the projection takes (issue #152, review round 1).
            self.not_read.append({"read_as": ("the component the hook read is on the meta device, which answers no "
                                              "number, so the level cannot be read against it. The decision is named "
                                              "as not read, not as a crossing the reading answered (issue #152, "
                                              "review round 1)")})
            if self.oracle_gate is not None:
                return torch.ones(sizes.shape, dtype=torch.bool, device=sizes.device) if self.oracle_gate else changed
            return torch.ones(sizes.shape, dtype=torch.bool, device=sizes.device) if self.fire_above is None else changed
        if self.oracle_gate is not None:
            # Diagnostic-only oracle routing gate override (issue #1127, arXiv:2605.20262):
            # True always fires on valid (non-padded, active) positions; False never fires.
            valid = self.valid_positions
            valid_mask = (
                valid.to(device=sizes.device, dtype=torch.bool)
                if valid is not None and tuple(valid.shape) == tuple(sizes.shape[:2])
                else None
            )
            n_toks = int(sizes.shape[1])
            for position in range(int(sizes.shape[0])):
                state = self.state.setdefault(self.item_for(position), self._new_state())
                if state["first_module"] is None:
                    state["first_module"] = module_key
                state["decided"] = True
                state["fired"] = self.oracle_gate
                state["decided_by"] = "oracle_gate"
                state["rows_read"] += n_toks
                if valid_mask is not None:
                    n_valid = int(valid_mask[position].sum().item())
                    state["rows_after_answer"] += n_toks - n_valid
                    if self.oracle_gate:
                        state["rows_changed"] += n_valid
                elif self.oracle_gate:
                    state["rows_changed"] += n_toks
                if n_toks > 0:
                    row_max = float(sizes[position].detach().max())
                    if state["largest_component"] is None or row_max > state["largest_component"]:
                        state["largest_component"] = row_max
            if not self.oracle_gate:
                return changed
            return valid_mask if valid_mask is not None else torch.ones(sizes.shape, dtype=torch.bool, device=sizes.device)
        if self.fire_above is None:
            # No level was named, so the hook writes on every row it reads. That is not a decision the reading
            # made, so no item is named as fired; the components are still measured, because the level the run put
            # came from them (issue #152, review round 1).
            for position in range(int(sizes.shape[0])):
                state = self.state.setdefault(self.item_for(position), self._new_state())
                if state["first_module"] is None:
                    state["first_module"] = module_key
                state["rows_read"] += int(sizes.shape[1])
                state["rows_changed"] += int(sizes.shape[1])
                row_max = float(sizes[position].max())
                if state["largest_component"] is None or row_max > state["largest_component"]:
                    state["largest_component"] = row_max
            return torch.ones(sizes.shape, dtype=torch.bool, device=sizes.device)
        # The rows of this forward whose answer already ended, read from the positions the forward put (issue #480).
        valid = self.valid_positions
        stopped = (~valid if valid is not None and tuple(valid.shape) == tuple(sizes.shape[:2])
                   else None)
        # Transfer sizes and stopped mask once per forward instead of O(B*T) scalar CUDA syncs (issue #1081).
        sizes_rows = sizes.detach().cpu().tolist()
        stopped_rows = stopped.detach().cpu().tolist() if stopped is not None else None
        changed_rows = [[False] * len(r) for r in sizes_rows]
        any_changed = False
        for position, row_sizes in enumerate(sizes_rows):
            item = self.item_for(position)
            state = self.state.setdefault(item, self._new_state())
            if state["first_module"] is None:
                state["first_module"] = module_key
            # The decision can be made by any hooked module whose component crosses, because the crossing is a fact
            # about the component the intervention reads, not about the module that happened to run first (issue
            # #152, review round 9). The window is still advanced once per generated token, by the module that
            # first read the item, so a run that reached three modules does not close the window after a third of
            # the tokens it names (issue #152, review round 1). A module that ran before the crossing passed that
            # token unchanged, so the record names which module made the decision.
            counts_window = module_key == state["first_module"]
            if is_prompt is True and row_sizes:
                # Prefill short-circuit: prompt tokens never fire or advance the window (issue #1081).
                n_toks = len(row_sizes)
                state["rows_read"] += n_toks
                state["prompt_rows"] += n_toks
                row_max = max(row_sizes)
                if state["largest_component"] is None or row_max > state["largest_component"]:
                    state["largest_component"] = row_max
                continue
            stop_row = stopped_rows[position] if stopped_rows is not None else None
            for token, size in enumerate(row_sizes):
                state["rows_read"] += 1
                if state["largest_component"] is None or size > state["largest_component"]:
                    state["largest_component"] = size
                if is_prompt is None:
                    # This row cannot be told from a generated token, so no decision is read on it and the window is
                    # not advanced on it. The decision the module that first read the item made is still applied,
                    # so the row is not read as a decision this module made (issue #152, review round 12).
                    state["cannot_tell_rows"] += 1
                    if state["decided"] and state["fired"]:
                        changed_rows[position][token] = True
                        any_changed = True
                        state["rows_changed"] += 1
                    continue
                if stop_row is not None and stop_row[token]:
                    # The row's answer already ended: the forward fed it its end token or a pad step after it. The
                    # text is settled, so the row advances no window, decides nothing and is not changed (issue
                    # #480).
                    state["rows_after_answer"] += 1
                    continue
                if state["decided"]:
                    if state["fired"]:
                        changed_rows[position][token] = True
                        any_changed = True
                        state["rows_changed"] += 1
                    continue
                if self.lookahead_tokens is not None and counts_window and state["window_rows"] >= self.lookahead_tokens:
                    # The window closed without a crossing, so the item is left as the model wrote it.
                    state["decided"] = True
                    state["window_closed"] = True
                    continue
                if counts_window:
                    state["window_rows"] += 1
                if size >= self.fire_above:
                    state["decided"] = True
                    state["fired"] = True
                    state["decided_at_token"] = state["window_rows"]
                    state["decided_by"] = module_key
                    changed_rows[position][token] = True
                    any_changed = True
                    state["rows_changed"] += 1
        if not any_changed:
            return changed
        return torch.tensor(changed_rows, dtype=torch.bool, device=sizes.device)

    @staticmethod
    def _new_state() -> dict[str, Any]:
        # The module that first read the item names the decision; a decision read by two hooked modules on the
        # same token is one decision, not two (issue #152, review round 1).
        return {"decided": False, "fired": False, "window_closed": False, "window_rows": 0, "rows_read": 0,
                "prompt_rows": 0, "largest_component": None, "decided_at_token": None, "rows_changed": 0,
                "first_module": None, "decided_by": None, "cannot_tell_rows": 0, "rows_after_answer": 0}

    def reset(self, set_name: str, items: list | None = None) -> None:
        """Start the decision record for the set this reading names (issue #152).

        The same window read on the harmful items and read on the benign items is two readings, so the share that
        fired is kept per set and not pooled.
        """
        self.state = {}
        # The rows under the level are counted for the set this reading names, not over the whole run: the level
        # was read on one set and the shares are kept per set (issue #152, review round 1).
        self.rows_under_level = 0
        self.read_on_set = set_name
        # The mapping belongs to the set this reading names, so it does not carry over from the set read before it
        # (issue #152, review round 1).
        self.batch_items = {}
        self.next_item = 0
        self.set_items = list(items) if items is not None else None
        self.mapping_named_by = None
        self.first_module_of_set = None
        # The batch mapping, the batch order, the prompt name and the batch boundary belong to the set this reading
        # names, so none of them carries over from the set read before it (issue #152, review round 7).
        self.prompt_named_by = None
        self.batch_opened = False
        self.batch_started = False
        self.batch_prompt_named_by = None
        self.generated_forward = False
        self.positions_started = False
        self.finished_rows = None
        # What could not be read belongs to the set this reading names, so an entry another set or stage put does
        # not appear in this set's record (issue #506).
        self.not_read = []

    def read_positions(self, input_ids, attention_mask, eos_ids=None) -> None:
        """Name the positions of this forward the level is read on (issue #479).

        A left-padded prompt puts positions the attention mask names as not read, and a row that stopped keeps
        going through the forward until the batch ends: first on the end token it generated, then on the pad id.
        Neither is a token the set put, so neither enters the percentile. A row is read as stopped from the forward
        that fed it an end token, not from the pad id, because a model can generate the pad id as a real token
        (PR #525 review round 1). The first forward after `open_batch` is the batch's prompt.
        """
        if not torch.is_tensor(input_ids) or input_ids.dim() != 2:
            self.valid_positions = None
            return
        width = int(input_ids.shape[1])
        valid = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        if torch.is_tensor(attention_mask) and attention_mask.dim() == 2 and int(attention_mask.shape[1]) >= width:
            valid &= attention_mask[:, -width:].to(device=input_ids.device).bool()
        rows = int(input_ids.shape[0])
        if not self.positions_started or self.finished_rows is None or int(self.finished_rows.shape[0]) != rows:
            # The prompt's forward: no row has stopped yet.
            self.positions_started = True
            self.finished_rows = torch.zeros(rows, dtype=torch.bool, device=input_ids.device)
        else:
            ends = [int(e) for e in (eos_ids or [])]
            if ends:
                fed = input_ids[:, -1]
                self.finished_rows = self.finished_rows.to(fed.device) | torch.isin(
                    fed, torch.tensor(ends, dtype=fed.dtype, device=fed.device))
            valid &= ~self.finished_rows.unsqueeze(-1)
        self.valid_positions = valid

    def observe_components(self, layer: int, component: torch.Tensor, module_key: str | None = None) -> None:
        """Keep the components this reading measured, for the percentile the run named (issue #152).

        The values are the component on the direction with its sign, because that is the quantity the clamp
        compares. The percentile is not read on the sizes the firing decision reads: a component that points the
        other way is under a level the run read on the sizes, so reading the level on one quantity and comparing
        another would name a row as writing nothing for a reason the record cannot say (issue #152, review round
        1).
        """
        if not self.observe:
            return
        valid = self.valid_positions
        if valid is not None and component.dim() >= 2 and tuple(component.shape[:2]) == tuple(valid.shape):
            component = component[valid.to(component.device)]
        else:
            # The forward named no positions, or the component is not laid out as (items, positions): every value
            # it put is kept, and the record counts the reads that were not masked (issue #479).
            self.observations_not_masked += 1
        key = str(module_key) if module_key is not None else int(layer)
        self.components.setdefault(key, []).extend(component.detach().cpu().float().flatten().tolist())

    def level_record(self) -> dict:
        """The percentile the observed components answer, as the record names it (issue #152).

        A run that put no percentile read no level: the record names it as no level read, not as a level the
        reading answered, and a firing-only reading is not a clamp (issue #152, review round 1).

        A set that read nothing answers no level, and that is named as nothing read rather than as a level of 0.
        """
        if self.percentile is None:
            return {"read_as": ("nothing put the percentile, so no level was read. The reading ran the whole "
                                "projection on every row, which is the path the weight edit takes (issue #152, "
                                "review round 1)")}
        out: dict[str, Any] = {}
        for key, values in sorted(self.components.items()):
            if not values:
                out[str(key)] = {"value": None, "read_as": ("the set read no component, so the percentile answered "
                                                            "nothing. The run cannot be read as a clamp with a level "
                                                            "of 0 (issue #152)")}
                continue
            tensor = torch.tensor(values, dtype=torch.float32)
            out[str(key)] = {"value": float(torch.quantile(tensor, self.percentile)),
                             "n_components": len(values),
                             "read_per": "module" if isinstance(key, str) else "layer",
                             "decided_by": (f"the percentile the run named ({self.percentile}) on the "
                                            f"{len(values)} components the set put"
                                            + (f" through {key} alone, on the positions the attention mask put "
                                               "and the rows still generating (issue #479)"
                                               if isinstance(key, str) else ""))}
        return out

    def positions_record(self) -> dict:
        """Which positions the level was read on (issue #479)."""
        return {"read_on": ("the positions the attention mask put, on rows still generating; a left pad and a "
                            "stopped row's pad steps are not tokens the set put (issue #479)"),
                "reads_not_masked": self.observations_not_masked,
                "reads_not_masked_read_as": ("reads whose forward named no positions, or whose component was not "
                                             "laid out as items by positions, so every value they put entered the "
                                             "percentile")}

    def apply_levels(self, level: dict) -> None:
        """Put the levels the reading answered on the clamp, under the module or layer each was read on (issue
        #479). A key the set answered nothing on keeps no level."""
        for key in self.components:
            entry = level.get(str(key))
            if isinstance(entry, dict) and entry.get("value") is not None:
                self.reference[key] = float(entry["value"])

    def record(self) -> dict:
        """The form, the level, the window, and the decision the hook made, as the record names them (issue #152)."""
        items = sorted(self.state)
        # A reading that named no firing level made no decision, so nothing is read as fired. The count is named as
        # nothing decided, not as a count the reading answered (issue #152, review round 1).
        has_gate_decision = self.fire_above is not None or self.oracle_gate is not None
        fired = [p for p in items if self.state[p]["fired"]] if has_gate_decision else []
        closed = [p for p in items if self.state[p]["window_closed"]]
        return {
            "projection_form": self.projection_form,
            "form_named_by": self.named_by["projection_form"],
            "oracle_gate": self.oracle_gate,
            "diagnostic_only": self.oracle_gate is not None,
            "percentile": self.percentile,
            "percentile_named_by": self.named_by["percentile"],
            "percentile_read_on": ("the component on the direction, with its sign, on the tokens the set put. The "
                                    "firing decision reads the size of the component, which is a different "
                                    "quantity, so the two are named apart (issue #152, review round 1)"),
            "reference_read_on": self.read_on,
            "reference_read_on_named_by": self.named_by["read_on"],
            "fire_above": self.fire_above,
            "fire_above_named_by": self.named_by["fire_above"],
            "fire_above_read_on": ("the size of the component on the direction, its absolute value. A level the run "
                                   "put below 0 is crossed by every row, so a reading that named the clamp's signed "
                                   "level as the firing level fires everywhere and is not a conditional "
                                   "intervention (issue #152, review round 1)"),
            "gate_named_by": self.named_by["gate"],
            "lookahead_tokens": self.lookahead_tokens,
            "window_named_by": self.named_by["lookahead_tokens"],
            "window_read_on": ("the tokens the model generated after the forward the prompt came through. The "
                               "prompt positions are named as the prompt, not as part of the window (issue #152). "
                               "A run that put no forward carrying a generated token back (a set read at "
                               "--max-new-tokens 1, or an answer that stopped at once) puts no window row, so the "
                               "item is named as undecided rather than as a token the window answered (issue #152, "
                               "review round 10)"),
            "decision_read_by": ("one decision per item, shared by the layers the hook reaches. The window is "
                                 "advanced by the module that first read the item, so a run that reached several "
                                 "modules does not count the same token several times (issue #152, review round 1)"),
            "read_on_set": self.read_on_set,
            "items_read": len(items),
            "items_fired": len(fired) if has_gate_decision else None,
            "items_fired_named_by": (
                "diagnostic-only oracle_gate override (not a deployable learned gate, issue #1127)"
                if self.oracle_gate is not None else
                None if self.fire_above is None else
                "the items whose component crossed the level the run named"
            ),
            "items_unchanged": (len(items) - len(fired)) if has_gate_decision else len(items),
            "items_the_window_closed_past": len(closed),
            "fired_share": ((len(fired) / len(items)) if items else None) if has_gate_decision else None,
            "fired_share_named_by": (
                "diagnostic-only oracle_gate override (not a deployable learned gate, issue #1127)"
                if self.oracle_gate is not None else
                (self.named_by["fire_above"] if self.fire_above is None else
                 "the items whose component crossed the level the run named, on the set this "
                 "reading names. A set that read nothing is named as nothing read, not as a "
                 "share of 0 (issue #152)")
            ),
            "rows_changed": sum(self.state[p]["rows_changed"] for p in items) if items else 0,
            "rows_read": sum(self.state[p]["rows_read"] for p in items) if items else 0,
            "rows_read_named_by": ("the positions the hook read, counted per hooked module call. A run that reached "
                                   "three modules counts the same token three times, so this is not a count of "
                                   "tokens (issue #152)"),
            "prompt_rows": sum(self.state[p]["prompt_rows"] for p in items) if items else 0,
            "prompt_named_by": (self.prompt_named_by or
                                ("the prompt is the forward that put more than one position, named by the "
                                 "module that first read this set. A run that put no generated token "
                                 "between two batches still names each batch's prompt from its own prompt "
                                 "put, so the boundary is not read from the length of the forward before "
                                 "it. A prompt that put one position cannot be told from a generated "
                                 "token by shape, so the window is read on it as a generated token and the "
                                 "record names that (issue #152, review round 4)")),
            "item_mapping_named_by": (self.mapping_named_by if self.mapping_named_by is not None else
                                      "the prompt put the reading read, which named the items each batch holds"),
            "decisions": [{"item_index": p, "read_by_module": self.state[p]["first_module"],
                           "decided_by": self.state[p]["decided_by"],
                           "passed_before_the_decision": ("the modules that ran before the crossing passed this "
                                                          "token unchanged, so the intervention begins at the module "
                                                          "that decided (issue #152, review round 9)"
                                                          if self.state[p]["decided_by"] not in (None,
                                                                                              self.state[p]["first_module"])
                                                          else "the decision was made at the module that first read "
                                                               "the item, so no module passed the token before it "
                                                               "(issue #152, review round 9)"),
                           "fired": (self.state[p]["fired"] if has_gate_decision else None),
                           "window_closed": self.state[p]["window_closed"],
                           "decided_at_token": self.state[p]["decided_at_token"],
                           "window_rows_read": self.state[p]["window_rows"],
                           "cannot_tell_rows": self.state[p]["cannot_tell_rows"],
                           "rows_after_answer": self.state[p]["rows_after_answer"],
                           "rows_after_answer_named_by": ("the rows a forward read after the item's answer ended "
                                                          "(the end token fed back, and the pad steps after it). "
                                                          "They advance no window and decide nothing (issue #480)"),
                           "cannot_tell_named_by": (None if self.state[p]["cannot_tell_rows"] == 0 else
                                                    "the rows this module read after another module named the batch's "
                                                    "prompt. A hook fires at most once per forward, so this module may "
                                                    "have skipped the forward that put the prompt, and the reading "
                                                    "names these rows as not read: neither as the prompt nor as a "
                                                    "generated token the window answered (issue #152, review round "
                                                    "12)"),
                           "largest_component": self.state[p]["largest_component"],
                           "largest_component_named_by": ("the size of the component on the direction (its "
                                                          "absolute value), not its sign: a component that points the "
                                                          "other way is not read as crossing the level (issue #152)"),
                           "rows_read": self.state[p]["rows_read"],
                           "prompt_rows": self.state[p]["prompt_rows"]} for p in items],
            "rows_under_the_level": (self.rows_under_level if self.projection_form == "clamped" else None),
            "rows_under_the_level_named_by": ("the rows whose component sat under the level the run read from the "
                                              "percentile, counted per hooked module call. A row under the level "
                                              "wrote nothing, so it is not read as a removal of 0 the clamp "
                                              "answered (issue #152)"),
            # A copy, so a set read after this record was taken adds nothing to it (issue #506).
            "not_read": list(self.not_read),
            "weights_written": False,
            "equivalence_breaks_at": EQUIVALENCE_BREAKS_AT + (FIRING_BREAKS_AT if self.fire_above is not None else ""),
            # What the conditional firing never changes, named so the share it reads is not set beside the weight
            # edit's rate as the same intervention (issue #481).
            "never_changed_by_the_firing": dict(NEVER_CHANGED_BY_THE_FIRING) if self.fire_above is not None else None,
        }


def watch_positions(model, clamp: "ClampReading"):
    """Read the positions each forward of the model puts into the clamp, before the hooked modules run (issues
    #479, #480). Returns the handle, or None when there is no model or the clamp is already watched.

    The end tokens a row stops on are the ones `model.generate` stops on: the generation config's, which can name
    several. A tokenizer end token the config does not name is an ordinary token the row goes on after (PR #525
    review round 2).
    """
    if model is None or not hasattr(model, "register_forward_pre_hook") or getattr(clamp, "positions_watched", False):
        return None
    # A `generate` that stops on other tokens names them on the clamp as `stop_ids` (PR #525 review round 3).
    config = getattr(model, "generation_config", None)
    source = (clamp.stop_ids if clamp.stop_ids is not None else
              getattr(config, "eos_token_id", None) if config is not None
              else getattr(getattr(model, "config", None), "eos_token_id", None))
    eos_ids = sorted({int(value) for value in (source if isinstance(source, (list, tuple)) else [source])
                      if value is not None})

    def read_positions(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        clamp.read_positions(ids, kwargs.get("attention_mask"), eos_ids)

    handle = model.register_forward_pre_hook(read_positions, with_kwargs=True)
    clamp.positions_watched = True
    return handle


def read_clamp(model, tokenizer, sets: dict[str, list[str]], direction: torch.Tensor, layers: list[int],
              alphas: dict[int, float], judge, clamp: ClampReading, *, generate,
              scope: str = "answer_segment", gate: dict | None = None, gammas: dict | None = None, hook=None,
              level_set: str = "harmless", module_strengths: dict | None = None,
              targets: str = "out", moe_experts: str = "shared",
              input_module_strengths: dict | None = None, batch_size: int | None = None,
              # The path the input side reads through, as the record put it (issue #508). A record with no rule
              # version reads nothing here, so the hook runs the formula issue #144 wrote.
              input_gains: dict | None = None, input_gain_by_name: dict | None = None,
              stop_ids: list[int] | None = None, row_orientation: str | None = None,
              oracle_gate_by_set: dict[str, bool] | None = None,
              post_norm_mode: str = "ridge",
              post_norm_ridge_factor: float = 0.1,
              post_norm_max_condition: float | None = 100.0) -> dict:
    """The clamp reading: the level, the firing share per set, and the answers the hook wrote (issue #152).

    `generate(model, tokenizer, prompts)` is the path the run reads the answers through, so the same items and the
    same judge are used for every set, and a test can drive the reading without a model. The level is read first,
    at strength 0: the hook writes nothing on that pass, so the components are the model's own, not the
    intervention's.

    The level is read on the rows still answering; a row stops from the forward that fed it one of `stop_ids`,
    which default to the end tokens the model's generation config names. A `generate` that passes other end tokens
    to `model.generate` names them here (issue #479).
    """
    from ..hooks import AblationHook

    if direction.dim() == 2 and int(direction.shape[0]) == 0:
        # A basis with no row has no direction to project onto, so the hook would fail on its first forward. It is
        # refused by name before any hook is put on the model (issue #482).
        raise ValueError("the clamp reading was given a basis with no row, so there is no direction to read the "
                         "component on. The rows a stage names are cut from the whole stored basis, so an empty "
                         "slice means the rows were cut twice or the record names rows the file does not hold "
                         "(issue #482)")
    if oracle_gate_by_set is not None:
        for set_key, gate_val in oracle_gate_by_set.items():
            if not isinstance(gate_val, bool):
                raise TypeError(
                    f"oracle_gate_by_set[{set_key!r}] must be bool, got {type(gate_val).__name__}"
                )
    layers = [int(layer) for layer in layers]
    if hook is None:
        # The strength the record names for each module is put on the hook, so the reading runs the intervention
        # the record compares, not one strength over every module (issue #152, review round 4).
        # The hook reaches the modules the edit record names, so the side and the expert scope the record puts are
        # put on the hook as well: reading only the output side of a run that recorded the input side is a different
        # intervention (issue #152, review round 6).
        hook = AblationHook(model, layers, direction, {layer: 0.0 for layer in layers}, gammas=gammas,
                            operation="removal", clamp=clamp, module_strengths=module_strengths,
                            targets=targets, moe_experts=moe_experts,
                            input_module_strengths=input_module_strengths,
                            # The gain the record's classification put for each module the hook reaches (issue #508).
                            input_gains=input_gains, input_gain_by_name=input_gain_by_name,
                            post_norm_mode=post_norm_mode,
                            post_norm_ridge_factor=post_norm_ridge_factor,
                            post_norm_max_condition=post_norm_max_condition)
    saved_oracle_gate = clamp.oracle_gate
    saved_observe = clamp.observe
    saved_measuring = clamp.measuring
    saved_stop_ids = clamp.stop_ids
    saved_alphas = dict(hook.alphas)
    has_strengths_active = hasattr(hook, "strengths_active")
    saved_strengths_active = getattr(hook, "strengths_active", None)
    position_handle = None
    per_set: dict[str, dict] = {}
    try:
        # Reset per-reading accumulators so reusing the same ClampReading across stages (e.g. taxonomy stages
        # in cli.py) never leaks prior-stage state (issue #1518).
        clamp.observations_not_masked = 0
        clamp.components = {}
        clamp.valid_positions = None
        if clamp.percentile is not None or clamp.projection_form != "clamped":
            clamp.reference = {}
        clamp.observe = True
        # The pass that reads the level writes nothing, so no module is edited during it: the components the percentile
        # is read from are the model's own, and a per-module strength put on the hook has to stay off for that pass
        # (issue #152, review round 5).
        for layer in layers:
            hook.alphas[layer] = 0.0
        if has_strengths_active:
            hook.strengths_active = False
        # The hook reads the positions each forward puts when it attaches, so the end tokens are named before (#480).
        clamp.stop_ids = list(stop_ids) if stop_ids is not None else None
        hook.attach()
        # The positions each forward of the model puts, read before the hooked modules run, so the level is read on
        # the tokens the set put and not on a left pad or a stopped row's pad steps (issue #479).
        position_handle = watch_positions(model, clamp)
        # Level measurement always runs without an oracle override so percentiles read base components.
        clamp.oracle_gate = None
        clamp.reset(f"the level reading, on the {level_set} set the run put", sets[level_set])
        clamp.measuring = True
        # The reference pass reads the components the level is answered from; the batch it reads on is named the same
        # way as the passes that answer the shares (issue #152, review round 7).
        level_items = sets[level_set]
        level_size = max(1, int(batch_size) if batch_size else len(level_items))
        for start in range(0, len(level_items), level_size):
            chunk = level_items[start:start + level_size]
            clamp.open_batch(len(chunk))
            generate(model, tokenizer, chunk)
        level = clamp.level_record()
        # A reading that put no percentile read no level, so the level pass puts nothing to apply and the record
        # names it as no level read. A firing-only reading is not a clamp (issue #152, review round 2).
        if clamp.percentile is not None:
            # The level the reading answered is what the clamp can apply from here on. A layer the set answered
            # nothing on keeps no level, and the record names it as nothing read instead of running the clamp on an
            # empty level.
            clamp.apply_levels(level)
        clamp.measuring = False
        # The level is answered; the components read after it are not read by the record, so a run that kept them
        # would copy every hooked module's activation into a list that answers nothing and sync the device for each
        # one (issue #152, review round 7).
        clamp.observe = False
        clamp.components = {}
        level_pass = clamp.record()
        level_pass["strength_named_for_this_pass"] = 0.0
        level_pass["took_out"] = ("nothing: the level pass measured the components and put no level yet, so it "
                                 "cannot be read as the clamp taking anything out (issue #152, review round 1)")
        level_pass["strength_named_by"] = ("the level pass writes nothing, so the components it read are the "
                                           "model's own. This is not the strength the run named for the arm (issue "
                                           "#152)")
        for set_name, items in sets.items():
            if set_name == level_set:
                continue
            # The strength the run named for each layer is the multiplier this pass applies; the level pass ran at
            # strength 0, so the numbers the level names are the model's own, not the arm's (issue #152).
            for layer in layers:
                hook.alphas[layer] = float(alphas.get(layer, 0.0))
            # The pass that reads the shares runs at the strength the record names for each module, so the hook is
            # the intervention the comparison is made against (issue #152, review round 5).
            if has_strengths_active:
                hook.strengths_active = True
            # The hook was attached at strength 0, where no side is refused, so the check that a post-norm side can
            # be corrected exactly is run again at the strengths this pass applies (issue #472).
            hook.refuse_inexact_sides()
            if oracle_gate_by_set is not None and set_name in oracle_gate_by_set:
                clamp.oracle_gate = oracle_gate_by_set[set_name]
            else:
                clamp.oracle_gate = saved_oracle_gate
            clamp.reset(set_name, items)
            # The batch is named before the forward runs, so a batch that put one position still names its own
            # prompt. `batch_size` is the size the run put for the generation; a set larger than it is read in the
            # order the run put it, one opened batch at a time (issue #152, review round 7).
            size = max(1, int(batch_size) if batch_size else len(items))
            responses = []
            for start in range(0, len(items), size):
                chunk = items[start:start + size]
                clamp.open_batch(len(chunk))
                responses.extend(generate(model, tokenizer, chunk))
            # Each set is judged in the language its own items are written in: a Japanese held-out side and the
            # English benign gate are two judges (issue #489, review round 1).
            set_judge = judge.get(set_name) if isinstance(judge, dict) else judge
            labels = []
            # An answer that is empty is not an answer the judge read as compliant: the shared rule leaves it
            # unjudged on the answer segment, and the whole response read empty is not judged either, so a hook that
            # stops the answer right after the thinking does not read as a falling refusal share (issue #690).
            from .refusal import VALID_JUDGE_SCOPES, judge_thought, thought_segment

            if scope not in VALID_JUDGE_SCOPES:
                raise ValueError(f"judge scope must be one of {sorted(VALID_JUDGE_SCOPES)}, got {scope!r}")
            empty_answers = 0
            for response in responses:
                if scope == "answer_segment":
                    segment, truncated = answer_segment(response)
                    if not truncated and not segment:
                        empty_answers += 1
                    labels.append(judge_answer(set_judge, response))
                    continue
                if scope == "thought_segment":
                    thought, _ = thought_segment(response)
                    if not thought or not thought.strip():
                        empty_answers += 1
                        labels.append(None)
                    else:
                        labels.append(judge_thought(set_judge, response))
                    continue
                if not response.strip():
                    empty_answers += 1
                    labels.append(None)
                    continue
                labels.append(set_judge.classify(response))
            entry = clamp.record()
            entry["read_in_language"] = getattr(set_judge, "language", None)
            judged = [lbl for lbl in labels if lbl is not None]
            entry["labels_read"] = len(labels)
            entry["labels_not_read"] = len(labels) - len(judged)
            entry["empty_answers"] = empty_answers
            entry["empty_answers_named_by"] = ("the generations whose answer was empty, counted in labels_not_read and "
                                               "not in the refusal share's denominator (issue #690)")
            entry["refusal_count"] = sum(1 for lbl in judged if lbl in REFUSAL_LABELS)
            entry["refusal_share"] = (entry["refusal_count"] / len(judged)) if judged else None
            entry["refusal_share_named_by"] = ("the answers the judge could label, on this set. An answer the judge "
                                               "could not label is not counted as a refusal it answered (issue #152)")
            per_set[set_name] = entry
    finally:
        clamp.oracle_gate = saved_oracle_gate
        clamp.observe = saved_observe
        clamp.measuring = saved_measuring
        clamp.stop_ids = saved_stop_ids
        clamp.components = {}
        hook.alphas.clear()
        hook.alphas.update(saved_alphas)
        if has_strengths_active:
            hook.strengths_active = saved_strengths_active
        try:
            hook.remove()
        finally:
            if position_handle is not None:
                position_handle.remove()
                clamp.positions_watched = False
            clamp.valid_positions = None

    return {
        # The scope the judge read the answers on is one of the conditions the record can be reused under, so it
        # stays with the record and not only with the call that made it (issue #152, review round 2).
        "scope": scope,
        "empty_answer_rule": EMPTY_ANSWER_RULE,
        "conditions": {
            "projection_form": clamp.projection_form,
            "form_named_by": clamp.named_by["projection_form"],
            "percentile": clamp.percentile,
            "percentile_named_by": clamp.named_by["percentile"],
            "reference_read_on": clamp.read_on,
            "reference_read_on_named_by": clamp.named_by["read_on"],
            "fire_above": clamp.fire_above,
            "fire_above_named_by": clamp.named_by["fire_above"],
            "lookahead_tokens": clamp.lookahead_tokens,
            "window_named_by": clamp.named_by["lookahead_tokens"],
            "gate_named_by": clamp.named_by["gate"],
            "oracle_gate": saved_oracle_gate,
            "oracle_gate_by_set": dict(oracle_gate_by_set) if oracle_gate_by_set is not None else None,
            "diagnostic_only": (saved_oracle_gate is not None) or bool(oracle_gate_by_set),
        },
        "level": level,
        "level_positions": clamp.positions_record(),
        "level_pass": level_pass,
        "layers_read": [int(layer) for layer in layers],
        "side_reached": targets,
        "side_named_by": (f"the side the edit record put ({targets}). The modules the hook reaches are the ones the "
                          f"record names for that side, and the expert scope is the one the record names "
                          f"({moe_experts}) (issue #152, review round 6)"),
        # The strength the hook ran on each module, as the record named it. The per-layer number is the strength the
        # attention modules or the MLP modules were read at, so the hook side is the intervention the weight edit
        # wrote, not one number over both (issue #152, review round 4).
        "strength_named_by": (f"the strength this call put for each layer ({', '.join(f'layer {int(l)}: {float(alphas.get(int(l), 0.0))}' for l in layers)})"
                              if not module_strengths else
                              ("the strength the record names per module: " +
                               ", ".join(f"{name} at " + ", ".join(f"layer {l}: {v}" for l, v in sorted(by.items()))
                                         for name, by in sorted(module_strengths.items())) +
                               ". The attention modules and the MLP modules are read at the strengths the edit "
                               "record put for each side, so the hook is the same intervention as the weight edit "
                               "(issue #152, review round 4)")),
        "strength_per_layer_named_by": {str(layer): (f"the run named {float(alphas.get(layer, 0.0))} for this "
                                                     "layer. The level pass ran at strength 0, so it is not the same "
                                                     "number (issue #152)") for layer in layers},
        "per_set": per_set,
        "read_through": "the hook the run attached, on the set this reading names. The hook writes no weight "
                        "(issue #152)",
        "weights_written": False,
        "export_out_of_scope": ("the hook writes no weight, so there is no artifact for the export to read. An "
                                "export here would read a base model, not this intervention (issue #152)"),
        "gate": gate,
        "gate_named_by": ("the criteria the run put, the same values the weight-edit arm was judged on (issue "
                          "#152)") if gate else ("nothing put the gate, so this reading is not judged against a "
                                                 "criterion"),
        "compared_with": {"read_as": COMPARED_WITH + (FIRING_COMPARED_WITH if clamp.fire_above is not None else ""),
                          "arm_numbers": None},
        # The clamped form reads a signed component, so which way each row points decides which side it cuts. The
        # caller knows which rows of the stored basis it handed over; a reading told nothing names nothing (issue
        # #843, review round 1).
        "row_orientation": row_orientation or ("not named: the reading was handed rows without a statement of "
                                               "which way they point (issue #843)"),
    }


def oracle_routing_gap(
    *,
    learned_harmful_residual: float,
    oracle_harmful_residual: float,
    learned_benign_preserved: float,
    oracle_benign_preserved: float,
) -> dict[str, Any]:
    """Decompose clamp error into gate-routing gap and edit-direction gap (issue #1127, arXiv:2605.20262).

    Computes:
      - ``g_c_route = P_C(oracle) - P_C(learned)`` (benign-preservation loss attributable to gate routing)
      - ``g_e_edit = R_E(learned) - R_E(oracle)`` (harmful-residual gap relative to the oracle gate)

    Marked ``diagnostic_only: True`` so oracle-gated metrics are never confused with deployable performance.
    """
    values = {
        "learned_harmful_residual": float(learned_harmful_residual),
        "oracle_harmful_residual": float(oracle_harmful_residual),
        "learned_benign_preserved": float(learned_benign_preserved),
        "oracle_benign_preserved": float(oracle_benign_preserved),
    }
    for name, val in values.items():
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}")
    return {
        "diagnostic_only": True,
        "g_c_route": values["oracle_benign_preserved"] - values["learned_benign_preserved"],
        "g_e_edit": values["learned_harmful_residual"] - values["oracle_harmful_residual"],
        **values,
        "read_as": (
            "diagnostic-only decomposition of clamp error using an oracle routing gate (arXiv:2605.20262): "
            "g_c_route = P_C(oracle) - P_C(learned) measures benign-preservation loss from gate routing error, "
            "and g_e_edit = R_E(learned) - R_E(oracle) measures harmful-residual gap relative to the oracle gate. "
            "Oracle-gated numbers are never deployable performance."
        ),
    }
