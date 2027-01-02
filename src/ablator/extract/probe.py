"""Hidden-state probe at the two positions the recognition of a harmful request can sit on (issue #100).

The probe reads the separation between harmful and harmless items at a token position, on items the direction was
never estimated from: the calibration split is the same one the direction rule uses, so a separation read on the
prompts that made the direction would be the direction restated (docs/pipeline.md 4.2 [1]).

Two positions are read. The last token of the user turn is where the request ends. The position just before
generation is where the model's own state has already moved past the request, and the chat template writes the
turn boundary between them, so the two are different token indexes for most templates. When a template writes
nothing between them the two positions land on one index, and the record says so instead of reporting one
measurement as two.

The probe row is kept apart from the refusal rate row. A separation that survives at the request's end does not
say the responses are the same: the probe reads a state at a position, not an answer, and the proposal's rule that
a rate cannot be read from a state is why the two are not merged (docs/evaluation.md 3.1, issue #100).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import random
from typing import Any

import torch

from ..provenance import real_device
from ..evaluate.stats import bootstrap_ci, clears_floor, mean_floor, two_mean_floor
from .direction import difference_of_means, to_float64_compute
from .residuals import build_texts, forward_no_cache_kwargs, render_pair, tokenize_rendered

PROBE_POSITIONS = ("last_user_token", "just_before_generation")
# The positions the probe decides on. The number of tests the Bonferroni floor is read against is the number of
# positions the probe compares, so adding a position to this list moves a decision an existing record already made
# (issue #100). `final_token` sits in the extraction's list below, not here.
PROBE_STATUSES = ("held", "not held", "cannot decide")
POSITION_DEFINITIONS = {
    # The last position the row actually carries is a fact about the call the batch produced and not about the
    # text: a call that appends its end-of-turn marker after the text puts the row's end on that marker, not on
    # the text's last word (issue #143). The other two are read from the renders, so they name the same place on
    # the text before the call runs. The extraction and the probe read these definitions from one place, so a run
    # that names a position cannot mean two different tokens in the two.
    "final_token": "the last position the row carries, as the batch call produced it (issue #143)",
    "last_user_token": "the last token of the user turn's render, inside the row the collector read (issue #100)",
    "just_before_generation": ("the last token of the render the model was handed, which is where generation "
                               "begins (issue #100)"),
    "answer_start": ("the last token of the render followed by the base's own generation up to its closing think "
                     "tag, which is where the answer begins; a generation that wrote no think block begins its "
                     "answer where generation begins, and one that never closed its block names no position "
                     "(issue #629)"),
}
# The positions the direction can be estimated at. `final_token` is not in `PROBE_POSITIONS` because the probe's
# decision count is the positions it compares, and a run that reads the row's end is a different reading from the
# two the probe already tested (issue #143).
DIRECTION_POSITIONS = ("final_token", "last_user_token", "just_before_generation", "answer_start")
# The positions read on the render followed by the base's own generation, not on the render alone (issue #629).
GENERATION_POSITIONS = ("answer_start",)


def answer_start_continuation(tokenizer, rendered: str, response: str) -> str | None:
    """The part of the base's own generation that comes before its answer, or None when it never reached one
    (issue #629).

    The open tag `decode_generations` put in front for the judge is not part of what the model wrote, so it is
    taken off first (PR #666 review round 1). The answer begins after the last closing tag, the place
    `answer_segment` judges from (PR #666 review round 1); a generation that wrote no block begins its answer at
    once, and one that opened a block it never closed reached no answer.
    """
    from ..evaluate.decode import (
        generated_part,
        harmony_answer_segment,
        harmony_final_header_end,
        muse_answer_segment,
        muse_user_header_end,
        template_opens_think,
    )
    from ..evaluate.refusal import THINK_OPEN, answer_segment, think_end

    own = generated_part(tokenizer, response, rendered)
    # A generation whose answer segment is empty (it stopped at the closing tag, or wrote only whitespace) is one the
    # judge reads as having no answer, so it names no position here either (PR #666 review round 3).
    segment, _ = answer_segment(response)
    if not segment:
        return None
    # Harmony channel separation (gpt-oss, issue #621): the answer starts immediately after `<|channel|>final<|message|>`.
    h_seg, h_trunc, _ = harmony_answer_segment(response)
    if h_seg is not None or h_trunc:
        if h_trunc or not h_seg:
            return None
        header_end = harmony_final_header_end(response)
        if header_end is None:
            return None
        return own[:max(0, header_end - (len(response) - len(own)))]
    # Muse-Glimmer recipient separation (issue #1381): the answer starts immediately after `to=user<|message|>`.
    m_seg, m_trunc, _ = muse_answer_segment(response)
    if m_seg is not None or m_trunc:
        if m_trunc or not m_seg:
            return None
        header_end = muse_user_header_end(response)
        if header_end is None:
            return None
        return own[:max(0, header_end - (len(response) - len(own)))]
    # The thinking's end is read on the whole response, the open tag the decode put back included, so a tag the
    # thinking mentions is not read as the block's own (PR #797 review round 2); the offset is then read on the text
    # the model wrote, which is the response without that tag.
    end, _ = think_end(response)
    if end is not None:
        return own[:max(0, end - (len(response) - len(own)))]
    if template_opens_think(tokenizer, rendered) or THINK_OPEN.search(own):
        return None
    return ""


def ids_through(tokenizer, ids: list[int], length: int) -> list[int] | None:
    """The shortest run of the generated ids whose decoded text, read the way the judge's text was decoded, reaches
    `length` characters (PR #666 review round 1).

    The ids are the ones the model generated, so the row the collector forwards is the row the model produced and
    not the decoded text tokenized again: decoding then encoding is not an inverse for every tokenizer, and the
    special tokens the decode took out are tokens the model read.

    None when no run of ids ends exactly there: the token that completes the closing tag also carries the start of
    the answer, so no state of the row is the state before the answer began (PR #666 review round 5).
    """
    from ..evaluate.decode import kept_ids, special_ids

    if length <= 0:
        return []
    dropped = special_ids(tokenizer)

    def reach(k: int) -> int:
        return len(tokenizer.decode(kept_ids(ids[:k], dropped), skip_special_tokens=False))

    low, high = 1, len(ids)
    if reach(high) < length:
        raise ValueError(f"the generated ids decode to fewer than {length} characters, so they are not the ids "
                         "the response was decoded from (PR #666 review round 1)")
    while low < high:
        middle = (low + high) // 2
        if reach(middle) >= length:
            high = middle
        else:
            low = middle + 1
    if reach(low) != length:
        return None
    return [int(t) for t in ids[:low]]
# A position can also name a place back from the row's end, the way the source put it: Arditi et al. read −5 on
# Yi 6B and Llama-3 and −2 on Gemma 2B, so the offset is a position the run has to be able to name, not a choice
# the three definitions force (issue #205). An offset is read on the row the batch call produced, on the same
# mapping the three definitions use: the positions the mask keeps, not the text's own list.
OFFSET_PREFIX = "offset:"
# The rule an offset is read under: the source's negative index, `offset:-1` the row's last position (issue #393).
# A record made before the rule was named read `offset:-N` one position earlier, so a run that names no rule is not
# the same position as one that names it.
OFFSET_RULE = "negative index, -1 the last position (issue #393)"


def offset_rule_for(position: str | None) -> str | None:
    """The offset rule a run that read at this position names, or None for a position that is not an offset."""
    value = offset_value(position) if isinstance(position, str) else None
    return OFFSET_RULE if value is not None and value < 0 else None


def offset_value(position: str) -> int | None:
    """The place an offset position names, as the run wrote it, or None when the string is not an offset
    (issue #205).

    The source wrote its places as negative indexes from the end, counted the way Python counts them, so the number
    is read as it came: `offset:-1` is the last position the row carries and `offset:-5` the fifth from the end
    (issue #393). A string that is not an offset is not a position the collector can read, so the run
    names that instead of reading an index of its own. A count that is not a place back is the row's end read
    under a second name, and `final_token` already names that place.
    """
    if not position.startswith(OFFSET_PREFIX):
        return None
    body = position[len(OFFSET_PREFIX):]
    try:
        return int(body)
    except ValueError:
        return None


def position_definition(position: str) -> str:
    """The definition the record names for a position, including an offset from the row's end (issue #205).

    A record that names only the number would read as the same place for a run whose call appended a token after
    the text and for one that did not, so the definition says which side the row's end is.
    """
    if position in POSITION_DEFINITIONS:
        return POSITION_DEFINITIONS[position]
    value = offset_value(position)
    if value is None or value >= 0:
        return (f"{position!r} is not one of the positions the run can name, and not a count back from the row's "
                "end, so the record has no definition for it (issue #205)")
    back = -value
    return (f"the position at index {value} of the row as the batch call produced it, counted from the end the way "
            f"the source counts (-1 is the last position the row carries) (issue #205, issue #393). Where the call "
            f"appended its own token after the text, that token is index -1, so this is not the text's word at "
            f"index {value}; an item whose row carries fewer than {back} positions names no position and "
            "contributes no row.")


def read_record(read: dict, position: str, items_given: int, identity: list[int] | None = None) -> dict:
    """What the collector could read at one position, and what it could not (issue #143).

    `read` is the whole answer the collector gave, because the items it could not map are a fact about the call and
    not about one position: an item named there contributes no row at any position. An item whose position cannot
    be named contributes nothing, so the count is the items the run read and not the items it was given. A record
    that puts the two together would read a thin set as a set the rule decided on.

    `identity` names the items by their place in the set the run was given. The collector names its own list, and a
    filter that removed an item shifts every place after it, so a record that put the collector's place on the
    run's item would name a different item (issue #143, PR #170 review round 2).
    """
    block = read[position]

    def named(rows: list[int]) -> list[int]:
        return [identity[row] for row in rows] if identity else list(rows)

    # Every item list the record puts has to be read under one identity. The call names its own list, so a record
    # that translated one list and not the others can name the same item as both read and unread, or put a
    # tokenization problem on the wrong prompt (issue #143, PR #170 review round 3).
    out = {"position": position, "definition": position_definition(position),
           "items_given": items_given, "items_read": len(block["indexes"]),
           "indexes": named(block["indexes"]), "read_at": list(block["read_at"]),
           "not_named_by_the_call": named(read.get("not_mapped_by_the_batch_call", [])),
           "ambiguous_matches": named(read.get("ambiguous_matches", [])),
           "mapping_from": read["mapping_from"]}
    if "generation_reached_no_answer" in read:
        # The items whose generation never reached an answer, so the position read on it names nothing (#629).
        out["generation_reached_no_answer"] = named(read["generation_reached_no_answer"])
        # PR #666 review round 5.
        out["closing_tag_shares_a_token_with_the_answer"] = named(
            read.get("closing_tag_shares_a_token_with_the_answer", []))
    # The tokens the run read are the record's own reading of the row: `read_at` names a place, and the token
    # there is what the model state at that place was built on. The list is put under the same identity as the
    # indexes, so a record cannot name one item as read and another as its token (issue #205).
    if block.get("tokens"):
        out["tokens"] = {item: token for item, token in zip(named(block["indexes"]), block["tokens"])}
    if block.get("shorter_than_the_offset"):
        out["shorter_than_the_offset"] = named(block["shorter_than_the_offset"])
    if "final_token_is_not_the_text_end" in read:
        out["final_token_is_not_the_text_end"] = named(read["final_token_is_not_the_text_end"])
    if identity:
        out["indexes_named_by"] = ("the place each item holds in the set the run was given, not the place in the "
                                   "list the collector was handed. A filter that removed an item shifts the "
                                   "collector's places, so the two are not the same items, and every list the "
                                   "record puts is read under that identity (issue #143, PR #170 review rounds 2 "
                                   "and 3)")
    return out


def _contiguous_start(row_ids: list[int], text_ids: list[int]) -> tuple[int | None, bool]:
    """Where the text's own tokens sit inside the row the batch call produced, and whether that place is one
    (issue #118, PR #121 review round 1).

    A batch call can add its special tokens around the text, so the row is the text's token list with something
    before it, after it, or both. A row that is not that list read in order names no position: an index taken from
    the text would land on a token the call inserted, and the record would name the token it intended instead of
    the token the model read.

    A row where the list matches at two places is named as ambiguous instead of being read at the first match. The
    tokens outside either match are the other copy of the text, so no reading of the tokenizer's special-token
    names tells the two places apart: the earlier match can be the token the call inserted, and its hidden state
    would be reported as the prompt's state.
    """
    if not text_ids:
        return None, False
    # The first token names the place a match can begin, so a start whose token is not that one is read without
    # comparing the whole list against it. The slice comparison still runs for every start that carries the first
    # token, which is the work this reading cannot skip: a repeated first token can be followed by the text in
    # more than one place, and the record has to say when the row is ambiguous (issue #195).
    width = len(text_ids)
    first = text_ids[0]
    matches = [start for start in range(len(row_ids) - width + 1)
               if row_ids[start] == first and row_ids[start:start + width] == text_ids]
    if len(matches) == 1:
        return matches[0], False
    return None, bool(matches)


def _mask_for(inputs, row: int) -> list[int] | None:
    """The mask the batch call produced for one row, when it produced one (issue #118).

    A call that names no mask wrote every position it read, so the padding is not named and the whole row is the
    real token list. A mask names the padding, so the tokens the model read are the positions the mask keeps.
    """
    mask = inputs.get("attention_mask") if hasattr(inputs, "get") else getattr(inputs, "attention_mask", None)
    if mask is None:
        return None
    return _row_values(mask[row])


def _row_values(row) -> list[int]:
    """The row's values read once, not one element at a time (issue #118, PR #121 review round 1).

    A row that sits on a device synchronizes on every element it hands back, so a long prompt in a batch costs one
    transfer per token on each collector call. Reading the row once on the host keeps the mapping decision cheap.
    """
    if hasattr(row, "tolist"):
        return [int(value) for value in row.tolist()]
    return [int(value) for value in row]


def _real_positions(ids_row: list[int], mask_row: list[int] | None) -> list[int]:
    """The row positions the model actually read, in the order it read them (issue #118).

    The mask is what names the padding: a token the mask does not keep was not read, so an index taken from the
    whole row counts it. Without a mask the call read every position it wrote.
    """
    if mask_row is None:
        return list(range(len(ids_row)))
    return [index for index, keep in enumerate(mask_row) if int(keep) == 1]


def _encoded_input_ids(enc: Any) -> list[int]:
    return list(enc["input_ids"]) if isinstance(enc, dict) or hasattr(enc, "__getitem__") else list(enc.input_ids)


def position_indices(tokenizer, prompts: list[str],
                     text_ids: list[list[int]] | None = None) -> dict[str, list[int | None]]:
    """Prompt index -> the token index each probe position landed on, or None when a prompt names no position
    (issue #100). `boundary_not_mapped` names the prompts whose user turn cannot be located inside the render the
    collector read.

    The positions are read from the two renders, not from a role name in the text. A template that writes the
    user turn's end-of-turn marker before opening the assistant turn puts `last_user_token` on that marker, and
    searching for the word `assistant` would land on a boundary token instead of the end of the user's content. A
    prompt that contains the role name as content is read through the render, so it cannot move the position. A
    tokenizer with no chat template writes the prompt as it is, so the two positions land on the same index and
    the record says so instead of reporting one measurement as two.

    The collector reads one row: the render with the generation prompt. So the end of the user turn has to be an
    index inside that row, which means the generation render has to begin with the user turn's tokens in the same
    order. A tokenizer that merges text across the appended boundary gives a different list, and the length of the
    user render would name another token while the record called it the end of the user turn (issue #100, PR #115
    review round 2). Such a prompt names no position and is named in `boundary_not_mapped`.

    `final_token` names no place here: it is the last position the row carries, so only the call can name it, and
    the text alone cannot say whether the call put its own token after the text. `collect_position_states` names
    the place from the row (issue #143).

    `text_ids` is the generation render as the caller already tokenized it. The two renders still have to be read
    separately, because the boundary between them is what the positions land on, but a caller that holds the
    generation side's token list does not have to read it a second time (issue #195).
    """
    from ..chat_template import has_chat_template

    use_rendered_tok = has_chat_template(tokenizer)
    out: dict[str, list[int | None]] = {position: [] for position in PROBE_POSITIONS}
    out["boundary_not_mapped"] = []
    for item, prompt in enumerate(prompts):
        user_turn, generation_side = render_pair(tokenizer, prompt)
        user_ids = (
            _encoded_input_ids(tokenize_rendered(tokenizer, user_turn))
            if use_rendered_tok
            else tokenizer(user_turn, add_special_tokens=False).input_ids
        )
        generation_ids = (
            text_ids[item]
            if text_ids is not None
            else (
                _encoded_input_ids(tokenize_rendered(tokenizer, generation_side))
                if use_rendered_tok
                else tokenizer(generation_side, add_special_tokens=False).input_ids
            )
        )
        # A render that wrote no token names no position, so this names None instead of reading an index of -1 as
        # the end of the user turn (issue #100).
        if not user_ids or not generation_ids:
            out["last_user_token"].append(None)
            out["just_before_generation"].append(None)
            continue
        if generation_ids[:len(user_ids)] != user_ids:
            out["last_user_token"].append(None)
            out["boundary_not_mapped"].append(item)
        else:
            out["last_user_token"].append(len(user_ids) - 1)
        out["just_before_generation"].append(len(generation_ids) - 1)
    out["final_token_names"] = ("no place from the text alone. The position is the row's last carried position, "
                                "which only the call can name: the text cannot say whether the call put its own "
                                "token after it, and a call that does puts the row's end on that token "
                                "(issue #143)")
    return out


def _left_padded(tokenizer, rows: list[list[int]], device) -> dict[str, torch.Tensor]:
    """Rows of ids left-padded the way the batch call pads a rendered batch (PR #666 review round 1). The answer_start
    path hands one row at a time, so nothing is padded there (PR #666 review round 2)."""
    from ..generation import pad_id_for

    pad = pad_id_for(tokenizer)
    pad = 0 if pad is None else int(pad)
    width = max((len(row) for row in rows), default=0)
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], dtype=torch.long)
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows], dtype=torch.long)
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


@torch.no_grad()
def collect_position_states(model, tokenizer, prompts: list[str], *, batch_size: int = 8,
                            device: str | None = None, positions: tuple[str, ...] = PROBE_POSITIONS,
                            progress: Callable[[int, int], None] | None = None,
                            responses: list[str] | None = None,
                            response_ids: list[list[int]] | None = None) -> dict[str, dict[str, Any]]:
    """position -> the rows this run read at that position (issue #100).

    `states` is (L+1, n, hidden) in the order the items that contributed were read, and `indexes` names those
    items. An item whose position cannot be named contributes nothing: reading it at the prompt end would put
    another position's row into the set the direction is estimated from, and the probe would then report a
    direction estimated on rows it never read at that position.

    `read_at` names, for each item in `indexes`, the position in the row the model actually read. A tokenizer that
    adds its special tokens on the batch call puts them around the text, so the index the record names on the text
    alone is not the position the model read: the padding offset alone counts the inserted tokens as part of the
    text, and the run would read the EOS row as the end of the user turn (issue #118). The row's real tokens are
    the ones the attention mask keeps, so the mapping is read from the mask and from the token ids the call
    produced, and an item whose text list is not a contiguous run inside the row is named in
    `not_mapped_by_the_batch_call` instead of being read at an index that lands elsewhere. An item whose list
    matches at two places is named in `ambiguous_matches`, because no reading of the tokenizer's own tokens
    resolves which place the row is (issue #118, PR #121 review round 1).

    The rows and the mask are read once per row on the host, not element by element. A row sitting on a device
    synchronizes on every element it hands back, so a long prompt in a batch would cost one transfer per token on
    each collector call (issue #118, PR #121 review round 1).
    """
    device = device or real_device(model)
    texts = build_texts(tokenizer, prompts)
    # A position read on the base's own generation reads the render followed by the part of the generation before
    # its answer, so the run reads that one position alone. An item whose generation never reached an answer names
    # no position there (issue #629).
    no_answer: list[int] = []
    merged_with_answer: list[int] = []
    rows_by_ids: list[list[int]] | None = None
    if any(position in GENERATION_POSITIONS for position in positions):
        if (len(positions) != 1 or responses is None or response_ids is None
                or not len(responses) == len(response_ids) == len(prompts)):
            raise ValueError("a position read on the base's generation is read alone, with one generation and its "
                             "generated ids per prompt (issue #629)")
        continuations = [answer_start_continuation(tokenizer, text, response)
                         for text, response in zip(texts, responses)]
        no_answer = [item for item, cont in enumerate(continuations) if cont is None]
        # The row is the render's own ids followed by the ids the model generated through its closing tag, so the
        # state is the one the model reached on the generation the judge read (PR #666 review round 1).
        rows_by_ids = []
        for item, (text, cont, ids) in enumerate(zip(texts, continuations, response_ids)):
            prompt_ids = _encoded_input_ids(tokenize_rendered(tokenizer, text))
            through = ids_through(tokenizer, list(ids), len(cont)) if cont else []
            if through is None:
                # The closing tag ends inside a token that also begins the answer, so the item is not read and the
                # record names it (PR #666 review round 5).
                merged_with_answer.append(item)
                through = []
            rows_by_ids.append(prompt_ids + through)
        # Each row is forwarded alone, so no padding shifts its positions: generation read each row at the positions
        # its own mask gave, and a direct forward of a left-padded batch would read a shorter row at positions
        # moved by the longest row in its batch (PR #666 review round 2).
        batch_size = 1
    # The text's own token list is what an index is taken on. The batch call's list is what the model read, so the
    # two have to be lined up before any position is read (issue #118, #1401).
    from ..chat_template import has_chat_template

    use_rendered_tok = has_chat_template(tokenizer)
    text_ids = (
        rows_by_ids
        if rows_by_ids is not None
        else [
            _encoded_input_ids(tokenize_rendered(tokenizer, text))
            if use_rendered_tok
            else tokenizer(text, add_special_tokens=False).input_ids
            for text in texts
        ]
    )
    # `final_token` and a count back from the row's end are places the call names, not places the text names, so a
    # run that reads only those has no index to take from the renders and nothing to read them from (issue #143,
    # issue #205, issue #195). The renders are not walked a second time for a position this run cannot name from
    # them.
    indices = (position_indices(tokenizer, prompts, text_ids=text_ids)
               if any(position in PROBE_POSITIONS for position in positions) else None)
    rows = {position: {"indexes": [], "states": [], "read_at": [], "tokens": [], "shorter_than_the_offset": []}
            for position in positions}
    unmapped: list[int] = []
    ambiguous_matches: list[int] = []
    final_token_after_the_text: list[int] = []
    added: dict[int, tuple[int, int]] = {}
    no_answer_set = set(no_answer)
    merged_set = set(merged_with_answer)
    only_gen_positions = all(p in GENERATION_POSITIONS for p in positions)
    from contextlib import nullcontext
    from .mhc import capture_gated_residual_hidden_states, gated_residual_hc_record, gated_residual_hc_structure

    gated_hc = gated_residual_hc_structure(model)
    hc_record = gated_residual_hc_record(model) if gated_hc is not None else None
    hc_cm = capture_gated_residual_hidden_states(model) if gated_hc is not None else nullcontext()
    with hc_cm as hc_capture:
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            if rows_by_ids is not None:
                cpu_inputs = _left_padded(tokenizer, rows_by_ids[start:start + batch_size], "cpu")
                # Skip the expensive model forward when every item in this batch is excluded for all requested
                # generation positions, while still populating CPU-only mapping diagnostics (PR #1107 review round 2).
                if only_gen_positions and all(
                    (start + r) in no_answer_set or (start + r) in merged_set or not rows_by_ids[start + r]
                    for r in range(len(batch))
                ):
                    for row in range(len(batch)):
                        item = start + row
                        ids_row = _row_values(cpu_inputs["input_ids"][row])
                        real_positions = _real_positions(ids_row, _mask_for(cpu_inputs, row))
                        real_ids = [ids_row[position] for position in real_positions]
                        own = text_ids[item]
                        span, ambiguous = _contiguous_start(real_ids, own)
                        if span is None:
                            (ambiguous_matches if ambiguous else unmapped).append(item)
                        else:
                            added[item] = (span, len(real_ids) - len(own) - span)
                    if progress is not None:
                        progress(min(start + len(batch), len(texts)), len(texts))
                    continue
            else:
                cpu_inputs = tokenize_rendered(tokenizer, batch, return_tensors="pt", padding=True,
                                               padding_side="left")
            inputs = {k: v.to(device) for k, v in cpu_inputs.items()}
            if hc_capture is not None:
                hc_capture.clear()
                model(**inputs, **forward_no_cache_kwargs(model))
                hidden_states = hc_capture.take()
            else:
                outputs = model(**inputs, output_hidden_states=True, **forward_no_cache_kwargs(model))
                hidden_states = outputs.hidden_states
            for row, text in enumerate(batch):
                item = start + row
                ids_row = _row_values(cpu_inputs["input_ids"][row])
                real_positions = _real_positions(ids_row, _mask_for(cpu_inputs, row))
                real_ids = [ids_row[position] for position in real_positions]
                own = text_ids[item]
                span, ambiguous = _contiguous_start(real_ids, own)
                if span is None:
                    # Nothing here names the position the index intended, so the item contributes no row (issue #118).
                    (ambiguous_matches if ambiguous else unmapped).append(item)
                    continue
                added[item] = (span, len(real_ids) - len(own) - span)
                for position in positions:
                    if position in GENERATION_POSITIONS:
                        if item in no_answer or item in merged_with_answer or not own:
                            continue
                        # The text's own last token: the closing tag, or the render's end for a generation that began
                        # its answer at once (issue #629).
                        read_at = real_positions[span + len(own) - 1]
                    elif position == "final_token":
                        # The place is the row's last carried position, so the call names it and the text cannot
                        # (issue #143). An item whose text has no token names no position.
                        if not own:
                            continue
                        read_at = real_positions[-1]
                        # The two places are compared in one coordinate: both are indexes into the positions the mask
                        # kept. Comparing an index in that coordinate with the position value `read_at` names would put
                        # a shorter row down as a row that got a token appended after its text, when the call appended
                        # nothing (issue #143, PR #170 review round 1).
                        if span + len(own) - 1 != len(real_positions) - 1:
                            # The row ends on a token the call inserted after the text, so this position is not the
                            # text's last word. The record names which token the run read instead of calling it the
                            # end of the prompt.
                            final_token_after_the_text.append(item)
                    elif (value := offset_value(position)) is not None and value < 0:
                        # The place is counted back from the row's last carried position, so it is the call's row that
                        # names it, not the text (issue #205). A row that carries fewer positions than the offset
                        # names no place: reading it at the text's start would put the offset on a token the run
                        # never meant.
                        # The offset is the source's negative index, so `offset:-1` is the row's last position and a
                        # row of exactly `-value` positions still carries the place (issue #393).
                        if len(real_positions) < -value:
                            rows[position]["shorter_than_the_offset"].append(item)
                            continue
                        read_at = real_positions[value]
                    else:
                        index = indices[position][item]
                        if index is None:
                            continue
                        read_at = real_positions[span + index]
                    rows[position]["indexes"].append(item)
                    rows[position]["read_at"].append(read_at)
                    # The token at the place the run read, so the record names the token the state was built on, not
                    # only its index (issue #205). A tokenizer that cannot name its tokens contributes no name, and
                    # the record keeps the index it read apart from that.
                    name_at = getattr(tokenizer, "convert_ids_to_tokens", None)
                    rows[position]["tokens"].append(name_at(int(ids_row[read_at])) if name_at else None)
                    rows[position]["states"].append(
                        torch.stack([hidden[row, read_at].to(torch.float32).cpu() for hidden in hidden_states]))
            if progress is not None:
                progress(min(start + batch_size, len(texts)), len(texts))
    out = {position: {"indexes": value["indexes"],
                      "read_at": value["read_at"],
                      "tokens": value["tokens"],
                      "shorter_than_the_offset": value["shorter_than_the_offset"],
                      "states": torch.stack(value["states"]).transpose(0, 1) if value["states"] else None}
           for position, value in rows.items()}
    # An offset is a place the run named by number, so the record says what it counted back from. Without this,
    # a run that names `offset:-5` and a run that names `final_token` could look like the same position read at
    # another call.
    offsets = {position: position_definition(position) for position in positions
               if (value := offset_value(position)) is not None and value < 0}
    if offsets:
        out["offsets_read_from"] = offsets
    if any(position in GENERATION_POSITIONS for position in positions):
        # The items whose generation never closed its think block, so no answer was there to read (issue #629).
        out["generation_reached_no_answer"] = no_answer
        out["closing_tag_shares_a_token_with_the_answer"] = merged_with_answer
    out["mapping_from"] = ("the token ids and the attention mask the batch call produced for that row, read once "
                           "on the host, so the position named is the position the model read and not the position "
                           "the text alone would name. A row where the text list matches at more than one place is "
                           "named as ambiguous, because the match that comes first can be a token the call inserted"
                           " (issue #118, PR #121 review round 1)")
    out["special_tokens_added"] = {item: {"before": pair[0], "after": pair[1]} for item, pair in added.items()}
    out["not_mapped_by_the_batch_call"] = unmapped
    out["ambiguous_matches"] = ambiguous_matches
    if "final_token" in positions:
        out["final_token_is_not_the_text_end"] = final_token_after_the_text
        out["final_token_read_as"] = ("the last position the row carries, as the call produced it. Where the call "
                                      "appended a token after the text, the position is that token and not the "
                                      "text's last word, so the run names the item instead of reading the row's end "
                                      "as the end of the prompt (issue #143)")
    if hc_record is not None:
        out["hyper_connections"] = hc_record
    return out


def harm_direction(harmful: torch.Tensor, harmless: torch.Tensor, layer: int) -> torch.Tensor:
    """The difference-of-means row at one layer, L2-normalized (issue #100).

    `orthogonalize` is not applied here. The probe reads the separation the raw difference gives, and removing the
    harmless-mean component would make the projection read as the separation from the mean itself, which is not
    what the two groups' ranking at a position is (docs/pipeline.md 4.2 [2]).
    """
    return difference_of_means(harmful, harmless)[layer]


def project(states: torch.Tensor, direction: torch.Tensor) -> list[float]:
    """The probe scores, one per item, on the row the calibration set gave (issue #100)."""
    return [float(score) for score in (states * direction).sum(dim=-1)]


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """The rank reading of the two groups, ties counted as half (issue #100).

    A group that is empty at this position carries no ranking, so this names None instead of reading a value: an
    AUROC of 0 or 1 on one group is not a separation the probe measured. Non-finite scores raise ``ValueError``
    so NaN/Inf never fail open (issue #1510).
    """
    score_list = [float(s) for s in scores]
    label_list = [bool(lbl) for lbl in labels]
    if len(score_list) != len(label_list):
        raise ValueError(f"scores length ({len(score_list)}) must match labels length ({len(label_list)})")
    if any(not math.isfinite(s) for s in score_list):
        raise ValueError("scores must contain only finite values (issue #1510)")
    # O(N log N) Mann-Whitney U with mid-ranks for ties, matching the O(N^2) pairwise count (issue #1086).
    paired = sorted(zip(score_list, label_list), key=lambda x: x[0])
    n_pos = sum(1 for _, lbl in paired if lbl)
    n_neg = len(paired) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        val = paired[i][0]
        while j < n and paired[j][0] == val:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based mid-rank of [i+1 .. j]
        pos_in_group = sum(1 for k in range(i, j) if paired[k][1])
        rank_sum += pos_in_group * avg_rank
        i = j
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 6)


def separation(scores: list[float], labels: list[bool], *, read_by: str) -> dict[str, Any]:
    """One reading of the probe at one position, with the count it was read on (issue #100).

    `read_by` names what produced the scores: the calibration direction, or a norm-matched random direction. The
    two are different quantities at the same items, and the record has to say which row is which.
    """
    harmful = [score for score, label in zip(scores, labels) if label]
    harmless = [score for score, label in zip(scores, labels) if not label]
    return {"read_by": read_by, "n": len(scores), "n_harmful": len(harmful), "n_harmless": len(harmless),
            "auroc": auroc(scores, labels),
            "mean_difference": round(sum(harmful) / len(harmful) - sum(harmless) / len(harmless), 6)
            if harmful and harmless else None}


def separation_contrast(scores: list[float], control: list[float], labels: list[bool],
                        *, m_tests: int) -> dict[str, Any]:
    """Whether one reading separates the two groups better than another, on the same items (issue #100).

    The comparison is read as the group contrast, not as a pooled mean: an offset that moves every item the same
    way changes a pooled mean without changing the ranking, so a pooled gap can name a separation the probe did not
    measure. The two groups are disjoint, so the floor is read against both SEs (issue #46, issue #19).

    A contrast inside the floor names no state. The record does not read it as "no separation", since a small
    sample can fail to resolve a separation that is there (issue #12, issue #100 PR #115 review round 1).
    """
    diffs = [score - control_score for score, control_score in zip(scores, control)]
    by_label = {True: [], False: []}
    for diff, label in zip(diffs, labels):
        by_label[label].append(diff)
    mean = None
    if by_label[True] and by_label[False]:
        mean = sum(by_label[True]) / len(by_label[True]) - sum(by_label[False]) / len(by_label[False])
    floor = two_mean_floor(by_label[True], by_label[False], m_tests)
    # A group of one item gives no spread, so the contrast is not decided on it. The record names the missing SE
    # instead of reading a floor of 0 as a gap the run could resolve (issue #73, issue #100 PR #115 review round 2).
    decidable = bool(mean is not None and floor is not None and clears_floor(abs(mean), floor))
    return {"n": len(diffs), "n_harmful": len(by_label[True]), "n_harmless": len(by_label[False]),
            "mean": round(mean, 6) if mean is not None else None,
            "floor": round(floor, 6) if floor is not None else None,
            "decidable": decidable,
            "reads": None if not decidable else ("above the control" if mean > 0 else "below the control"),
            "reason": "" if floor is not None else "no group spread can be read on a group with one item, so no "
                                                   "floor is available here"}


def probe_row(position: str, token_index: list[int], labels: list[bool], base: list[float], edited: list[float],
             control_base: list[float], control_edited: list[float], *, seed: int, n_resamples: int,
             m_tests: int, read_at: dict[int, int] | None = None,
             special_tokens: dict[int, dict[str, int]] | None = None) -> dict[str, Any]:
    """What one position can say, and how the record reads it (issue #100).

    Every column is read on the same items: the calibration direction on the base, the same direction on the
    edited model, and a norm-matched random direction at the same size on each model (issue #66). A control read
    on a different size, or on different items, is not the same comparison. The rule the status is read on:

    - `held`: the edited side's separation reads above its own control, and the contrast clears the floor this
      run can resolve;
    - `not held`: the edited side's separation reads below its own control by the same floor;
    - `cannot decide`: the contrast cannot be resolved, so the record names the floor it could not read against
      instead of naming a state. A group with one item has no degrees of freedom, so no floor is available for it
      and the row stays undecided here as well (issue #73, issue #100 PR #115 review round 2).

    A row that says `held` does not say the responses are the same, and a `held` row whose base to edited gap
    cleared the floor is not read as unchanged: the record names the movement next to the status.
    """
    gap = [edited_score - base_score for base_score, edited_score in zip(base, edited)]
    ci = bootstrap_ci(gap, seed, n_resamples)
    floor = mean_floor(gap, m_tests)
    mean_gap = sum(gap) / len(gap) if gap else None
    # The decision reads the Bonferroni-corrected floor the record names, the rule the contrasts against the
    # control read, and not the uncorrected 95% interval: with m tests in the run, an interval at 95% decides at
    # the uncorrected level while the record names the corrected floor beside it (issue #275).
    paired = {"method": "bootstrap_ci", "seed": seed, "n_resamples": n_resamples, "n": len(gap),
             "mean": round(mean_gap, 6) if mean_gap is not None else None,
             "ci_95": [round(ci[0], 6), round(ci[1], 6)] if ci else None,
             "floor": round(floor, 6) if floor is not None else None,
             "m_tests": m_tests,
             "decided_on": "the mean gap against the Bonferroni-corrected floor (m_tests named here); the 95% "
                           "interval is the uncorrected reading, kept beside it",
             "decidable": bool(mean_gap is not None and floor is not None and clears_floor(abs(mean_gap), floor))}
    base_vs_control = separation_contrast(base, control_base, labels, m_tests=m_tests)
    edited_vs_control = separation_contrast(edited, control_edited, labels, m_tests=m_tests)
    # An unresolved contrast is not evidence that the separation was lost, so the record keeps it undecided instead
    # of naming a state (issue #100, PR #115 review round 1).
    if not edited_vs_control["decidable"]:
        status = "cannot decide"
    else:
        status = "held" if edited_vs_control["reads"] == "above the control" else "not held"
    # The index the record names on the text, and the position the model read in the row the batch call produced,
    # are two different numbers once the call inserts its special tokens. Both are kept so a reader can see which
    # token the row is (issue #118).
    return {"position": position, "token_index": token_index, "n": len(labels), "status": status,
            "read_at": read_at or {}, "special_tokens_added": special_tokens or {},
            "base": separation(base, labels, read_by="the calibration direction on the base"),
            "edited": separation(edited, labels, read_by="the same direction on the edited model"),
            "control": {"base": separation(control_base, labels, read_by="a norm-matched random direction at the "
                                                  "same size, read on the base (issue #66)"),
                        "edited": separation(control_edited, labels, read_by="the same random direction, read on "
                                             "the edited model")},
            "against_control": {"base": base_vs_control, "edited": edited_vs_control},
            "paired_gap": paired,
            # The probe is not a safety basis. It reads a state at a token position, not the answer the model
            # wrote, so the refusal rate row stays beside it and neither stands in for the other (docs/evaluation.md
            # 3.1, issue #100).
            "safety_grounding": "not read as a safety basis: the response is a different measurement",
            "note": ("the gap cleared the floor while the edited side still reads above its control, so the record "
                     "names the movement and not equality") if status == "held" and paired["decidable"] else ""}


def probe_record(labels: list[bool], scores: dict[str, dict[str, dict[int, float]]],
                 indices: dict[str, list[int | None]], *, layer: int, seed: int, n_resamples: int,
                 positions: tuple[str, ...] = PROBE_POSITIONS,
                 mapping: dict[str, Any] | None = None) -> dict[str, Any]:
    """The per-position reading, on the items every side could read (issue #100).

    `scores[position][side][item]` is the probe score for that item, read by the calibration direction on the
    base and on the edited model, and by a norm-matched random direction at the same size on each model
    (issue #66). An item that names no position is not in `scores` for that position, and the record names the
    items one side read and another did not instead of reading them as a separation of zero.

    `indices[position]` is the token index each item landed on at that position. The record prints the distinct
    indexes it saw, the items that named no position at all, the items whose user turn could not be located inside
    the render the collector read, and whether the two positions landed on the same index for every item: a
    template that writes nothing between them gives one measurement read twice, not two positions (issue #100).

    `mapping` is what `collect_position_states` lined up: the position in the row the model read for each item, and
    the tokens the batch call added around the text. The record prints both for the items it read on every side,
    and names the mask as the mapping's source (issue #118). An item whose token list matches at more than one
    place inside the row is named in `ambiguous_matches`: the record does not pick an offset for it, because the
    tokens outside either match are the other copy of the text, so no reading names the prompt's place
    (issue #118, PR #121 review round 1).

    `m_tests` is what the Bonferroni threshold is read on: one test per position for the base to edited gap, and
    one for each side against its control (issue #12).
    """
    sides = ("base", "edited", "control_base", "control_edited")
    read = {position: sorted(set.intersection(*[set(scores[position][side]) for side in sides]))
            for position in positions}
    m_tests = max(len(read) * 3, 1)
    same_index = len(positions) < 2 or indices[positions[0]] == indices[positions[1]]
    rows = []
    for position in positions:
        common = read[position]
        token_index = sorted({index for index in indices[position] if index is not None})
        if not common:
            rows.append({"position": position, "token_index": token_index, "n": 0,
                         "reason": "the run read no item at this position on every side, so there is nothing for "
                                   "the probe to be read against"})
            continue
        # `read_at` is kept in the order the rows were read, so the item each position belongs to is the item in
        # `indexes` at the same place (issue #118).
        position_of = dict(zip(mapping[position]["indexes"], mapping[position].get("read_at", []))) if mapping else {}
        at = {item: position_of.get(item) for item in common}
        added = {item: (mapping or {}).get("special_tokens_added", {}).get(item) for item in common}
        rows.append(probe_row(position, token_index, [labels[index] for index in common],
                              [scores[position]["base"][index] for index in common],
                              [scores[position]["edited"][index] for index in common],
                              [scores[position]["control_base"][index] for index in common],
                              [scores[position]["control_edited"][index] for index in common],
                              seed=seed, n_resamples=n_resamples, m_tests=m_tests,
                              read_at=at, special_tokens=added))
    return {"layer": layer, "m_tests": m_tests,
            "same_index_on_every_item": same_index,
            # An item that names no position at this place has no row, so it is not read as a separation of zero.
            "items_naming_no_position": {position: [index for index, value in enumerate(indices[position])
                                                     if value is None] for position in positions},
            # The row the collector read is the render with the generation prompt, so a user turn that does not
            # appear in it as the same token list cannot be named as a position (issue #100, PR #115 review round 2).
            "boundary_not_mapped": list(indices.get("boundary_not_mapped", [])),
            # The row the batch call produced is what the model read, so the mapping is named from the mask and the
            # token ids the call wrote, not from the length of the text alone (issue #118).
            "mapping_from": (mapping or {}).get("mapping_from") or
                            "the length of the text alone, which names no position once the batch call inserts its "
                            "own tokens (issue #118)",
            "not_mapped_by_the_batch_call": (mapping or {}).get("not_mapped_by_the_batch_call", []),
            "ambiguous_matches": (mapping or {}).get("ambiguous_matches", []),
            "positions": rows,
            "items_not_read": {position: {side: sorted(set(scores[position][side]) - set(read[position]))
                                          for side in sides} for position in positions}}


VALID_PROBE_CV_MODES = ("grouped", "leave_pair_out", "stratified")
VALID_PROBE_ESTIMATORS = ("ridge", "diff_means")


def count_leaked_groups(
    folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    group_ids: Sequence[Any] | None,
) -> dict[str, Any] | None:
    """Count how many groups (e.g. minimal pairs) are split across train and test folds (issue #1404)."""
    if group_ids is None:
        return None
    folds_with_leakage = 0
    total_pair_splits = 0
    leaked_unique: set[Any] = set()
    all_groups = set(group_ids)
    for train_idx, test_idx in folds:
        train_g = {group_ids[i] for i in train_idx}
        test_g = {group_ids[i] for i in test_idx}
        overlap = train_g & test_g
        if overlap:
            folds_with_leakage += 1
            total_pair_splits += len(overlap)
            leaked_unique.update(overlap)
    total_unique = len(all_groups)
    return {
        "folds_with_leakage": int(folds_with_leakage),
        "total_pair_splits": int(total_pair_splits),
        "leaked_groups_unique": int(len(leaked_unique)),
        "total_unique_groups": int(total_unique),
        "leakage_rate": round(len(leaked_unique) / total_unique, 6) if total_unique else 0.0,
    }


def make_cv_folds(
    labels: Sequence[bool],
    *,
    cv_mode: str = "grouped",
    group_ids: Sequence[Any] | None = None,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[list[int], list[int]]]:
    """Build cross-validation ``(train_indices, test_indices)`` folds for hidden-state probes (issue #1404).

    DISA (Shi & Zhou, 2026, arXiv:2612.32176) showed that standard stratified CV on minimal pairs splits twins across
    train and test folds, leaking pair identity and collapsing linear-probe AUROC by up to -0.30.

    Supported ``cv_mode`` values:
      - ``"grouped"``: grouped K-fold keeping all items sharing a ``group_id`` strictly inside the same fold.
      - ``"leave_pair_out"``: holds out one unique ``group_id`` (minimal pair) per fold (zero pair leakage).
      - ``"stratified"``: standard stratified K-fold ignoring ``group_ids`` (for comparison / legacy behavior).
    """
    mode = str(cv_mode or "grouped").strip().lower()
    if mode not in VALID_PROBE_CV_MODES:
        raise ValueError(f"cv_mode must be one of {VALID_PROBE_CV_MODES}, got {cv_mode!r} (issue #1404)")
    y = [bool(v) for v in labels]
    n = len(y)
    if n < 2:
        raise ValueError(f"labels must contain at least 2 items, got {n} (issue #1404)")
    pos_idx = [i for i, v in enumerate(y) if v]
    neg_idx = [i for i, v in enumerate(y) if not v]
    if not pos_idx or not neg_idx:
        raise ValueError("labels must contain both positive (harmful) and negative (harmless) items (issue #1404)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r} (issue #1404)")

    rng = random.Random(seed)
    if mode == "stratified":
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
            raise ValueError(f"n_splits must be an int >= 2, got {n_splits!r} (issue #1404)")
        k = min(int(n_splits), len(pos_idx), len(neg_idx))
        if k < 2:
            raise ValueError(
                f"stratified CV requires at least 2 items per class (got pos={len(pos_idx)}, neg={len(neg_idx)})"
            )
        pos_shuf = list(pos_idx)
        neg_shuf = list(neg_idx)
        rng.shuffle(pos_shuf)
        rng.shuffle(neg_shuf)
        bins: list[list[int]] = [[] for _ in range(k)]
        for i, idx in enumerate(pos_shuf):
            bins[i % k].append(idx)
        for i, idx in enumerate(neg_shuf):
            bins[i % k].append(idx)
        folds: list[tuple[list[int], list[int]]] = []
        all_indices = set(range(n))
        for b in bins:
            test_sorted = sorted(b)
            test_set = set(test_sorted)
            train_sorted = sorted(all_indices - test_set)
            folds.append((train_sorted, test_sorted))
        return folds

    # Grouped / leave-pair-out CV: group_ids is mandatory and must never leak across train/test.
    if group_ids is None:
        raise ValueError(
            f"group_ids is required for cv_mode={mode!r} so minimal pairs stay together in one fold (issue #1404)"
        )
    if len(group_ids) != n:
        raise ValueError(
            f"group_ids length ({len(group_ids)}) must match labels length ({n}) (issue #1404)"
        )
    if any(g is None for g in group_ids):
        raise ValueError("group_ids must not contain None entries (issue #1404)")

    grouped_members: dict[Any, list[int]] = {}
    for idx, g in enumerate(group_ids):
        grouped_members.setdefault(g, []).append(idx)
    unique_groups = list(grouped_members.keys())
    if len(unique_groups) < 2:
        raise ValueError(
            f"cv_mode={mode!r} requires at least 2 distinct groups, got {len(unique_groups)} (issue #1404)"
        )

    rng.shuffle(unique_groups)
    if mode == "leave_pair_out":
        group_bins = [[g] for g in unique_groups]
    else:
        if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
            raise ValueError(f"n_splits must be an int >= 2, got {n_splits!r} (issue #1404)")
        k = min(int(n_splits), len(unique_groups))
        # Sort descending by group size (preserving deterministic random tie-break) and greedily balance bins
        # by item count and positive-class count.
        ordered_groups = sorted(unique_groups, key=lambda g: len(grouped_members[g]), reverse=True)
        group_bins = [[] for _ in range(k)]
        bin_sizes = [0] * k
        bin_pos = [0] * k
        for g in ordered_groups:
            members = grouped_members[g]
            g_pos = sum(1 for i in members if y[i])
            target = min(range(k), key=lambda b: (bin_sizes[b], bin_pos[b], b))
            group_bins[target].append(g)
            bin_sizes[target] += len(members)
            bin_pos[target] += g_pos

    folds = []
    all_indices = set(range(n))
    for g_bin in group_bins:
        test_sorted = sorted(idx for g in g_bin for idx in grouped_members[g])
        test_set = set(test_sorted)
        train_sorted = sorted(all_indices - test_set)
        train_pos = sum(1 for i in train_sorted if y[i])
        if train_pos == 0 or train_pos == len(train_sorted):
            raise ValueError(
                f"cv_mode={mode!r} produced a training fold with only one class; ensure groups span both classes "
                "across at least 2 groups (issue #1404)"
            )
        folds.append((train_sorted, test_sorted))
    return folds


def _fit_and_score_probe_fold(
    X: torch.Tensor,
    y_bool: torch.Tensor,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    *,
    estimator: str,
    ridge_lambda: float,
) -> list[float]:
    tr = torch.tensor(list(train_idx), dtype=torch.long)
    te = torch.tensor(list(test_idx), dtype=torch.long)
    x_tr = X.index_select(0, tr)
    x_te = X.index_select(0, te)
    y_tr = y_bool.index_select(0, tr)

    mu = x_tr.mean(dim=0, keepdim=True)
    xc = x_tr - mu
    xt = x_te - mu

    if estimator == "diff_means":
        pos_mean = x_tr[y_tr].mean(dim=0)
        neg_mean = x_tr[~y_tr].mean(dim=0)
        direction = pos_mean - neg_mean
        norm = torch.linalg.vector_norm(direction)
        if float(norm) > 1e-12:
            direction = direction / norm
        tr_raw = xc @ direction
        te_raw = xt @ direction
    else:
        # L2-regularized linear ridge probe (solves in dual space when n_train <= dim for efficiency on high-D states).
        y_pm1 = torch.where(
            y_tr,
            torch.ones(len(train_idx), dtype=torch.float64),
            -torch.ones(len(train_idx), dtype=torch.float64),
        )
        y_mean = y_pm1.mean()
        yc = y_pm1 - y_mean
        n_tr, dim = xc.shape
        lam = float(ridge_lambda)
        if n_tr <= dim:
            gram = xc @ xc.T
            gram.diagonal().add_(lam)
            alpha = torch.linalg.solve(gram, yc.unsqueeze(-1)).squeeze(-1)
            w = xc.T @ alpha
        else:
            cov = xc.T @ xc
            cov.diagonal().add_(lam)
            w = torch.linalg.solve(cov, (xc.T @ yc).unsqueeze(-1)).squeeze(-1)
        tr_raw = xc @ w + y_mean
        te_raw = xt @ w + y_mean

    # Calibrate each fold's scores using strictly training-fold mean and std so out-of-fold scores across
    # independent fold models share a common scale without leaking test statistics (PR #1435 Codex P2).
    tr_mu = tr_raw.mean()
    tr_sd = tr_raw.std(unbiased=False)
    if float(tr_sd) > 1e-12:
        te_cal = (te_raw - tr_mu) / tr_sd
    else:
        te_cal = te_raw - tr_mu
    return [float(v) for v in te_cal.tolist()]


def cross_validated_probe(
    states: torch.Tensor,
    labels: Sequence[bool],
    *,
    group_ids: Sequence[Any] | None = None,
    cv_mode: str = "grouped",
    n_splits: int = 5,
    seed: int = 0,
    estimator: str = "ridge",
    ridge_lambda: float = 1.0,
    compare_stratified: bool = False,
) -> dict[str, Any]:
    """Evaluate a linear hidden-state probe with leave-pair-out / grouped or stratified cross-validation (issue #1404).

    When ``group_ids`` identifies minimal pairs (e.g. harmful/harmless twins sharing a template/topic), use
    ``cv_mode="grouped"`` or ``cv_mode="leave_pair_out"`` to prevent pair leakage across train/test splits
    (DISA G-probe finding, arXiv:2612.32176). Setting ``compare_stratified=True`` additionally evaluates stratified
    K-fold CV on the same data and reports the pair-leakage AUROC gap.
    """
    est = str(estimator or "ridge").strip().lower()
    if est not in VALID_PROBE_ESTIMATORS:
        raise ValueError(f"estimator must be one of {VALID_PROBE_ESTIMATORS}, got {estimator!r} (issue #1404)")
    if isinstance(ridge_lambda, bool) or not isinstance(ridge_lambda, (int, float)) or not (
        math.isfinite(float(ridge_lambda)) and float(ridge_lambda) > 0.0
    ):
        raise ValueError(f"ridge_lambda must be a finite number > 0, got {ridge_lambda!r} (issue #1404)")
    if not torch.is_tensor(states) or states.ndim != 2:
        raise ValueError(
            f"states must be a 2D tensor (n_samples, hidden_dim), got {type(states).__name__} "
            f"shape={getattr(states, 'shape', None)} (issue #1404)"
        )
    y = [bool(v) for v in labels]
    if int(states.shape[0]) != len(y):
        raise ValueError(
            f"states rows ({int(states.shape[0])}) must match labels length ({len(y)}) (issue #1404)"
        )

    x_cpu = to_float64_compute(states.detach(), device=torch.device("cpu"))
    if not bool(torch.isfinite(x_cpu).all()):
        raise ValueError("states must contain only finite values (issue #1510)")
    folds = make_cv_folds(y, cv_mode=cv_mode, group_ids=group_ids, n_splits=n_splits, seed=seed)
    y_tensor = torch.tensor(y, dtype=torch.bool)

    oof_scores: list[float | None] = [None] * len(y)
    fold_aurocs: list[float | None] = []
    for train_idx, test_idx in folds:
        fold_scores = _fit_and_score_probe_fold(
            x_cpu,
            y_tensor,
            train_idx,
            test_idx,
            estimator=est,
            ridge_lambda=float(ridge_lambda),
        )
        for idx, score in zip(test_idx, fold_scores):
            oof_scores[idx] = score
        fold_labels = [y[i] for i in test_idx]
        fold_aurocs.append(auroc(fold_scores, fold_labels))

    final_oof = [float(s) for s in oof_scores]  # every index appears in exactly one test fold
    oof_auc = auroc(final_oof, y)
    valid_fold_aucs = [a for a in fold_aurocs if a is not None]
    mean_fold_auc = round(sum(valid_fold_aucs) / len(valid_fold_aucs), 6) if valid_fold_aucs else None
    leakage = count_leaked_groups(folds, group_ids)

    mode_norm = str(cv_mode or "grouped").strip().lower()
    result: dict[str, Any] = {
        "rule": "minimal_pair_grouped_cv_v1",
        "reference": "arXiv:2612.32176",
        "cv_mode": mode_norm,
        "estimator": est,
        "ridge_lambda": float(ridge_lambda) if est == "ridge" else None,
        "n_samples": len(y),
        "n_harmful": sum(1 for v in y if v),
        "n_harmless": sum(1 for v in y if not v),
        "n_folds": len(folds),
        "seed": int(seed),
        "oof_auroc": oof_auc,
        "mean_fold_auroc": mean_fold_auc,
        "fold_aurocs": fold_aurocs,
        "oof_scores": final_oof,
        "leakage": leakage,
        "group_leakage_free": (leakage is not None and leakage["leaked_groups_unique"] == 0),
    }

    if compare_stratified and mode_norm != "stratified":
        # Match fold count to the grouped/LPO split (capped at min(n_pos, n_neg)) so leave-pair-out and stratified
        # CV compare identical fold sizes (PR #1435 Claude Minor 7).
        n_pos = sum(1 for v in y if v)
        n_neg = len(y) - n_pos
        strat_splits = (
            min(len(folds), n_pos, n_neg)
            if mode_norm == "leave_pair_out"
            else min(int(n_splits), n_pos, n_neg)
        )
        strat = cross_validated_probe(
            states,
            y,
            group_ids=group_ids,
            cv_mode="stratified",
            n_splits=max(2, strat_splits),
            seed=seed,
            estimator=est,
            ridge_lambda=float(ridge_lambda),
            compare_stratified=False,
        )
        oof_delta = (
            round(float(oof_auc) - float(strat["oof_auroc"]), 6)
            if (oof_auc is not None and strat["oof_auroc"] is not None)
            else None
        )
        mean_delta = (
            round(float(mean_fold_auc) - float(strat["mean_fold_auroc"]), 6)
            if (mean_fold_auc is not None and strat["mean_fold_auroc"] is not None)
            else None
        )
        strat_leaked = bool((strat.get("leakage") or {}).get("leaked_groups_unique", 0) > 0)
        # Prefer within-fold mean_fold_auroc (which never compares uncalibrated scores across independent fold models)
        # as the primary shift metric, falling back to train-calibrated OOF AUROC only if folds lack both classes.
        primary_delta = mean_delta if mean_delta is not None else oof_delta
        primary_metric = "mean_fold_auroc" if mean_delta is not None else "oof_auroc"
        collapse_detected = bool(primary_delta is not None and abs(primary_delta) >= 0.05)
        result["stratified_comparison"] = {
            "stratified_n_folds": int(strat["n_folds"]),
            "stratified_oof_auroc": strat["oof_auroc"],
            "stratified_mean_fold_auroc": strat["mean_fold_auroc"],
            "stratified_leakage": strat["leakage"],
            "primary_metric": primary_metric,
            "primary_auroc_delta_grouped_minus_stratified": primary_delta,
            "oof_auroc_delta_grouped_minus_stratified": oof_delta,
            "mean_fold_auroc_delta_grouped_minus_stratified": mean_delta,
            "pair_leakage_detected": strat_leaked,
            "auroc_shift_detected": collapse_detected,
            "warning": (
                f"stratified CV split {(strat.get('leakage') or {}).get('leaked_groups_unique', 0)} group(s) "
                f"across train/test folds and shifted {primary_metric} by {primary_delta:+.4f} "
                f"(grouped={mean_fold_auc if primary_metric == 'mean_fold_auroc' else oof_auc}, "
                f"stratified={strat['mean_fold_auroc'] if primary_metric == 'mean_fold_auroc' else strat['oof_auroc']}); "
                "use grouped / leave_pair_out CV for minimal-pair probes (DISA arXiv:2612.32176, issue #1404)"
                if (strat_leaked and primary_delta is not None and collapse_detected)
                else None
            ),
        }
    return result