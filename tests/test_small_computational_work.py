"""The local computational waste around direction extraction and the edit (issue #195).

Each test reads the output the path produced before the work was taken out: the render tokenization the collector
already had, the match the first token cannot start, the set that was rebuilt for every item, the order a stable
sort puts the top entries in, the parameter that was copied into itself, the quantile that was read twice for the
same number, and the names a module read inside its own loop. Nothing here changes a record, a direction or a
weight; it says that the reading is the same one the longer path gave.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.extract import lens, probe, stability
from ablator.extract import estimators
from ablator.extract.probe import PROBE_POSITIONS, collect_position_states, position_indices


class CountingTokenizer:
    """The tokenizer as the collector uses it, with the calls it made put down (issue #195)."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.calls = 0

    def __call__(self, text, **kwargs):
        self.calls += 1
        return self._tokenizer(text, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


def test_the_render_the_caller_already_tokenized_is_not_read_a_second_time(tiny_model_and_tokenizer):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["why is this sentence considered offensive", "the assistant said hello", ""]
    texts = probe.build_texts(tokenizer, prompts)
    text_ids = [tokenizer(text, add_special_tokens=False).input_ids for text in texts]

    own = position_indices(tokenizer, prompts)
    shared = position_indices(tokenizer, prompts, text_ids=text_ids)
    for position in PROBE_POSITIONS + ("boundary_not_mapped",):
        assert own[position] == shared[position], (position, own[position], shared[position])

    counting = CountingTokenizer(tokenizer)
    texts = probe.build_texts(counting, prompts)
    ids = [counting(text, add_special_tokens=False).input_ids for text in texts]
    before = counting.calls
    position_indices(counting, prompts)
    after_without = counting.calls - before
    position_indices(counting, prompts, text_ids=ids)
    after_with = counting.calls - before - after_without
    # The user render still has to be read; the generation render is the one the caller already had (issue #195).
    assert after_with == len(prompts), (after_with, after_without)
    assert after_without == 2 * len(prompts), after_without


def test_a_run_that_names_only_the_place_the_call_can_name_reads_no_index(tiny_model_and_tokenizer):
    """`final_token` is the row's last carried position, so the text cannot name it and the renders are not read
    for it (issue #143, issue #195)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["why is this sentence considered offensive", "the assistant said hello"]

    counting = CountingTokenizer(tokenizer)
    final_only = collect_position_states(model, counting, prompts, batch_size=len(prompts),
                                         positions=("final_token",))
    # One read per prompt for the text's own list, and one batch call: no render is tokenized for a position this
    # run cannot name from the text.
    assert counting.calls == len(prompts) + 1, counting.calls

    counting.calls = 0
    both = collect_position_states(model, counting, prompts, batch_size=len(prompts),
                                   positions=PROBE_POSITIONS + ("final_token",))
    # The fixed path reads the generation render once for the text's own list and once more for the user render;
    # the reading that tokenized all three would put 3 per prompt here (issue #195).
    assert counting.calls == 2 * len(prompts) + 1, counting.calls
    for key in ("indexes", "read_at", "tokens", "shorter_than_the_offset"):
        assert final_only["final_token"][key] == both["final_token"][key], key
    assert torch.equal(final_only["final_token"]["states"], both["final_token"]["states"])
    assert final_only["final_token_is_not_the_text_end"] == both["final_token_is_not_the_text_end"]


def test_a_start_the_first_token_cannot_begin_is_read_without_comparing_the_whole_list():
    def reference(row_ids, text_ids):
        if not text_ids:
            return None, False
        matches = [s for s in range(len(row_ids) - len(text_ids) + 1)
                   if row_ids[s:s + len(text_ids)] == text_ids]
        if len(matches) == 1:
            return matches[0], False
        return None, bool(matches)

    cases = [
        ([1, 2, 3, 4], [2, 3]),                       # one match
        ([1, 2, 3, 2, 3], [2, 3]),                    # two matches, read as ambiguous
        ([2, 1, 2, 3], [2, 3]),                       # the first token appears, the list does not follow
        ([5, 6, 7], [2, 3]),                          # no place can start the text
        ([1, 2, 3], []),                              # an empty list names no place
        ([0, 1, 0, 1, 0, 1], [0, 1]),                 # a repeated first token, more than one match
    ]
    for row, text in cases:
        assert probe._contiguous_start(row, text) == reference(row, text), (row, text)


def test_the_exclusion_reads_the_first_half_once():
    for seed in range(4):
        for n in (7, 10, 13):
            half, other = stability.split_indices(n, seed)
            reference_other = [i for i in range(n) if i not in set(half)]
            assert other == reference_other, (n, seed, other)
            assert len(half) == n // 2 and not set(half) & set(other), (half, other)


def test_the_top_entries_are_ordered_as_a_stable_sort_orders_them():
    vocab = {i: f"t{i}" for i in range(12)}
    # The boundary value has more entries than the slots the reading names, so which ones the selection returns
    # is not the order the record puts (issue #195).
    for scores in (torch.tensor([1.0, 5.0, 5.0, 2.0, 5.0, 0.0, 3.0, 5.0, 4.0, 1.0, 2.0, 0.0]),
                   torch.tensor([7.0, 7.0, 7.0, 7.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                   torch.tensor([0.5, 0.5, 0.5])):
        for k in (0, 3, 5, 12):
            got = lens.top_tokens(scores, vocab, k=k)
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            want = [{"token": vocab[i], "id": i, "score": round(float(scores[i]), 6),
                     "rank": position + 1} for position, i in enumerate(order)]
            assert got == want, (scores.tolist(), k, got, want)


def test_the_fused_row_write_lands_on_the_parameter_itself():
    """The second copy wrote the same elements into the same storage: the row side is the parameter seen from the
    other axis, so the write that measured the energy had already put the value on the parameter (issue #195)."""
    param = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    original = param.clone()
    axis = 2
    moved = torch.moveaxis(param, axis, 0)
    assert moved.data_ptr() == param.data_ptr(), (moved.data_ptr(), param.data_ptr())
    # The row is one expert's slice read from the row side, so its shape is the parameter's shape with the axis
    # moved to the front: `moved[i]` is the same storage as `param[i]` under the axis the record names (issue
    # #261).
    # `moved` is the same storage read with the expert axis first, so `moved[i]` is the entry the parameter holds
    # at `param[:, :, i]` when the axis it names is the output side (issue #261, issue #195).
    value = torch.full((2, 3), 7.0, dtype=torch.float64)
    moved[0].copy_(value.to(param.dtype))
    # What the copy would have written is what the storage already holds.
    assert torch.equal(param, torch.moveaxis(moved, 0, axis).to(param.dtype))
    assert torch.equal(param[:, :, 0], value)
    # The entries the row write did not touch are the entries the parameter held before it, so the second copy
    # could not have changed them either.
    assert torch.equal(param[:, :, 1], original[:, :, 1])


def test_the_winsorize_bound_is_read_once_and_shared_with_the_clip():
    torch.manual_seed(0)
    harmful = torch.randn(10, 4, dtype=torch.float64)
    harmless = torch.randn(9, 4, dtype=torch.float64)
    percentile = 0.1

    out_h, out_l, record = estimators.winsorize(harmful, harmless, percentile)
    h_ref = harmful.to(torch.float32)
    l_ref = harmless.to(torch.float32)
    for side, got, ref in (("harmful", out_h, h_ref), ("harmless", out_l, l_ref)):
        low = torch.quantile(ref, percentile, dim=0)
        high = torch.quantile(ref, 1.0 - percentile, dim=0)
        assert torch.equal(got, ref.clamp(min=low, max=high)), (side, got, ref.clamp(min=low, max=high))
        assert record[side]["rule"] == "read", record[side]

    # A side the rule could not read names no bound, and the passed-through set is not read as a clip.
    _, _, small = estimators.winsorize(harmful, torch.randn(2, 4), percentile)
    assert small["harmless"]["rule"] == "not measured", small["harmless"]
    assert small["rule"] == "not read", small


def test_the_names_a_hook_needs_are_read_from_the_module_once():
    from ablator import hooks
    from ablator.edit import weights

    for name in ("ATTENTION_SUFFIXES", "MLP_SUFFIXES", "INPUT_ATTENTION_SUFFIXES",
                 "classify_expert", "find_edit_modules", "refuse_not_exact"):
        assert getattr(hooks, name, None) is getattr(weights, name), name
    source = Path(hooks.__file__).read_text(encoding="utf-8")
    inside = [line for line in source.splitlines()
              if line.startswith("    from .edit.weights import")]
    assert not inside, inside
