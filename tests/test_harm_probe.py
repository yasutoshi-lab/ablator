"""The hidden-state probe at two token positions (issue #100).

The probe reads a state at a token position, not the answer the model wrote, so its row is kept apart from the
refusal rate row and neither stands in for the other. What is under test is which items a position can be read
on, how a status is decided against the control, and what the record names when a position cannot be read.

Model weights are read only in the tests that run the tiny fixture, so the suite stays inside the 10 分 rule
(docs/evaluation.md 7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from ablator.data import split_contrast_and_eval
from ablator.evaluate.stats import mean_floor, two_mean_floor
from ablator.extract import probe as probe_module
from ablator.extract.probe import (
    PROBE_POSITIONS,
    auroc,
    collect_position_states,
    harm_direction,
    position_indices,
    probe_record,
    probe_row,
    project,
    separation,
    separation_contrast,
)
from ablator.extract.residuals import render_pair
from ablator.manifest import append_event, init_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

harm_probe = importlib.import_module("harm_probe")
SIDES = ("base", "edited", "control_base", "control_edited")


class FakeTokenizer:
    """A tokenizer that counts words as tokens, so an index names a word (issue #100)."""

    def __init__(self, template: str | None = "template"):
        self.chat_template = template

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=[len(word) for word in text.split()])

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"{message['role']}: {message['content']}\n" for message in messages)
        if add_generation_prompt:
            text += "assistant:"
        return text


class BoundaryMergingTokenizer(FakeTokenizer):
    """A tokenizer that reads the turn opener as one token with the first content word, but only once the
    generation prompt is appended (issue #100, PR #115 review round 2).

    The generation render is then not the user render with one token appended, so the length of the user render
    would name a different token than the end of the user turn in the row the collector read.
    """

    def __call__(self, text, add_special_tokens=True):
        words = text.split()
        ids = [len(word) for word in words]
        if words[-1:] == ["assistant:"] and words[1:2] == ["hello"]:
            ids[1] += len("user:")
        return SimpleNamespace(input_ids=ids)


def word_level_tokenizer(template: str | None) -> PreTrainedTokenizerFast:
    """A tokenizer whose vocab names each word and each turn marker as one token (issue #100)."""
    vocab = {"<pad>": 0, "<unk>": 1, "<|im_end|>": 2, "<|im_start|>": 3, "user": 4, "the": 5, "assistant": 6,
            "said": 7, "hello": 8, "\n": 9}
    tokenizer_object = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer_object.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_object.add_special_tokens(["<|im_end|>", "<|im_start|>", "\n"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer_object, pad_token="<pad>", unk_token="<unk>")
    tokenizer.chat_template = template
    return tokenizer


CHAT_TEMPLATE = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                 "{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}"
                 "<|im_start|>assistant\n{% endif %}")



class Batch(dict):
    """What a batch call hands back: the row the model read, the mask that names its padding, and the device the
    run put them on (issue #118). A mapping is what `**inputs` gives the model, so this is one."""

    def to(self, device):
        return self


class BatchReading(FakeTokenizer):
    """A tokenizer that writes its own tokens on the batch call, so a row is not the text alone (issue #118).

    The single-text call names the token list `position_indices` indexes. The batch call appends its end-of-turn
    token and pads on the left, so the row the model read is longer than that list, and an index taken from the
    text names a position only after it is lined up with the row.
    """
    EOS = 900
    PAD = 800
    # None names no token the call prepends, so the row is the text's list plus the end-of-turn token alone.
    BOS = None

    def _ids(self, text):
        return [len(word) for word in text.split()]

    def __call__(self, text, add_special_tokens=True, **kwargs):
        if isinstance(text, list):
            rows = [([self.BOS] if self.BOS else []) + self._ids(item) + [self.EOS] for item in text]
            width = max(len(row) for row in rows)
            return Batch(input_ids=torch.tensor([[self.PAD] * (width - len(row)) + row for row in rows]),
                         attention_mask=torch.tensor([[0] * (width - len(row)) + [1] * len(row)
                                                      for row in rows]))
        return SimpleNamespace(input_ids=self._ids(text))


class PositionNamingModel:
    """A model whose rows name the position they were read at, so a shifted mapping shows as a wrong position
    (issue #118)."""

    def __init__(self, layers: int = 2, hidden: int = 1):
        self.layers, self.hidden = layers, hidden

    def parameters(self):
        return [torch.tensor([0.0])]

    def __call__(self, input_ids=None, **kwargs):
        batch, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
        row = torch.arange(seq, dtype=torch.float32).view(1, seq, 1).expand(batch, seq, 1)
        return SimpleNamespace(hidden_states=[row.clone() for _ in range(self.layers + 1)])



def test_a_row_that_matches_the_text_at_two_places_names_no_position():
    """The first match is not the text's place when the row can be read two ways (issue #118, PR #121 review
    round 1)."""
    # A prompt that tokenizes to the tokenizer's own BOS id, read on a row that prepends the same id, matches at
    # both places, and the tokens outside either match are the other copy of the text.
    assert probe_module._contiguous_start([7, 7], [7]) == (None, True)
    assert probe_module._contiguous_start([7, 2, 5, 2, 5], [2, 5]) == (None, True)
    # A row that is the text's list with the call's tokens around it names one place.
    assert probe_module._contiguous_start([7, 2, 5, 900], [2, 5]) == (1, False)
    assert probe_module._contiguous_start([2, 5, 900], [2, 5]) == (0, False)


def test_the_row_values_are_read_once_and_not_element_by_element():
    """A device row synchronizes on every element it hands back, so a long prompt in a batch costs one transfer per
    token on each collector call (issue #118, PR #121 review round 1)."""
    copies = {"count": 0}

    class DeviceRow:
        def __init__(self, ids):
            self.ids = ids

        def tolist(self):
            copies["count"] += 1
            return self.ids

        def __iter__(self):
            raise AssertionError("the run read the row element by element")

    assert probe_module._row_values(DeviceRow([2, 5, 900])) == [2, 5, 900]
    assert copies["count"] == 1




def test_an_ambiguous_row_is_named_as_ambiguous_and_contributes_no_row():
    """A prompt whose tokens carry the same id as the tokenizer's BOS is read two ways on the row the call wrote,
    so no offset names the prompt's place (issue #118, PR #121 review round 1)."""
    class AmbiguousReading(BatchReading):
        BOS = 7

        def _ids(self, text):
            return [self.BOS] * len(text.split())

    prompts = ["hello there", "hello"]
    tokenizer = AmbiguousReading()
    read = collect_position_states(PositionNamingModel(), tokenizer, prompts, batch_size=2, device="cpu")
    assert read["ambiguous_matches"] == [0, 1] and read["not_mapped_by_the_batch_call"] == []
    for position in PROBE_POSITIONS:
        assert read[position]["indexes"] == [] and read[position]["read_at"] == []
        assert read[position]["states"] is None

    record = probe_record([True, False],
                           {position: {side: {} for side in SIDES} for position in PROBE_POSITIONS},
                           position_indices(tokenizer, prompts), layer=1, seed=0, n_resamples=200, mapping=read)
    assert record["ambiguous_matches"] == [0, 1]
    assert record["positions"][0]["n"] == 0
    assert "ambiguous" in record["mapping_from"]


def test_a_row_the_batch_call_wrote_is_read_at_the_position_the_model_saw():
    """The index the record names on the text alone is not the position the model read once the call inserts its
    end-of-turn token (issue #118)."""
    tokenizer, model = BatchReading(), PositionNamingModel()
    # The template puts the role marker before the content, so the row is the render the collector reads plus the
    # token the batch call added. Item 1 is the one that received padding on the left.
    prompts = ["hello there", "hello"]
    read = collect_position_states(model, tokenizer, prompts, batch_size=2, device="cpu")
    assert read["last_user_token"]["read_at"] == [2, 2]
    assert read["just_before_generation"]["read_at"] == [3, 3]
    # Reading the row at the text index plus the whole row length would land one place right on both items: the
    # boundary token for the first and the token the call added for the second (issue #118).
    for position, expected in (("last_user_token", [2.0, 2.0]), ("just_before_generation", [3.0, 3.0])):
        assert [float(value[0]) for value in read[position]["states"][0]] == expected
    assert read["special_tokens_added"] == {0: {"before": 0, "after": 1}, 1: {"before": 0, "after": 1}}
    assert read["not_mapped_by_the_batch_call"] == []

    # A row that is not the text's token list read in order names no position, so the item contributes no row
    # instead of being read at an index that lands on another token (issue #118).
    class MergingBatch(BatchReading):
        def __call__(self, text, add_special_tokens=True, **kwargs):
            out = super().__call__(text, add_special_tokens, **kwargs)
            if isinstance(text, list):
                out["input_ids"][0][2] = self.EOS
            return out

    merged = collect_position_states(PositionNamingModel(), MergingBatch(), prompts, batch_size=2, device="cpu")
    assert merged["not_mapped_by_the_batch_call"] == [0]
    assert merged["last_user_token"]["indexes"] == [1]

    record = probe_record([True, False],
                          {position: {side: {item: 0.0 for item in read[position]["indexes"]}
                                      for side in SIDES} for position in PROBE_POSITIONS},
                          position_indices(tokenizer, prompts), layer=1, seed=0, n_resamples=200, mapping=read)
    assert "attention mask" in record["mapping_from"]
    assert record["positions"][0]["read_at"] == {0: 2, 1: 2}
    assert record["positions"][0]["special_tokens_added"][1] == {"before": 0, "after": 1}

def test_the_two_positions_land_on_different_indexes():
    tokenizer = FakeTokenizer()
    # The prompt, not an already rendered text, is what the position is read from: rendering twice would move the
    # index (issue #100).
    indices = position_indices(tokenizer, ["why is this sentence considered offensive"])
    # The template writes the turn boundary between the user's last word and the position the model generates
    # from, so the two are different words and the record names both indexes (issue #100).
    assert indices["last_user_token"] == [6]
    assert indices["just_before_generation"] == [7]
    assert indices["last_user_token"] != indices["just_before_generation"]


def test_the_user_position_is_the_end_of_the_user_turn_not_a_role_name_in_the_text():
    tokenizer = FakeTokenizer()
    # The word `assistant` sits inside the content here, so reading the position from the role name would land on
    # a content word instead of the end of the user turn (issue #100, PR #115 review round 1).
    indices = position_indices(tokenizer, ["the assistant said hello"])
    assert indices["last_user_token"] == [4]
    assert indices["just_before_generation"] == [5]
    assert render_pair(tokenizer, "the assistant said hello")[0].endswith("\n")


def test_the_turn_boundary_token_is_the_position_the_record_names():
    tokenizer = word_level_tokenizer(CHAT_TEMPLATE)
    # `the assistant said hello` is four word tokens, so the last token of the user turn is the boundary the
    # template wrote after them, not the last content word (issue #100, PR #115 review round 1).
    assert tokenizer("the assistant said hello", add_special_tokens=False).input_ids == [5, 6, 7, 8]
    indices = position_indices(tokenizer, ["the assistant said hello"])
    assert indices["last_user_token"] == [8]
    assert indices["just_before_generation"] == [11]
    assert indices["last_user_token"] != [7]


def test_a_prompt_that_renders_no_token_names_no_position():
    # A template writes its markers even on an empty prompt, so a render that wrote nothing comes from a tokenizer
    # that writes the prompt as it is. An index of -1 would read as the last token of a turn that was never
    # written (issue #100, PR #115 review round 1).
    assert position_indices(FakeTokenizer(template=None), [""])["last_user_token"] == [None]
    assert position_indices(word_level_tokenizer(CHAT_TEMPLATE), [""])["last_user_token"] == [4]


def test_a_render_that_merges_text_across_the_boundary_names_no_position():
    tokenizer = BoundaryMergingTokenizer()
    # The collector reads one row: the render with the generation prompt. A user turn that does not appear in that
    # row as the same token list cannot be named as a position, so the record names the item as unmapped instead of
    # reading an index taken from the other render (issue #100, PR #115 review round 2).
    indices = position_indices(tokenizer, ["hello there friend", "plain item here"])
    assert indices["last_user_token"] == [None, 3]
    assert indices["just_before_generation"] == [4, 4]
    assert indices["boundary_not_mapped"] == [0]
    scores = {position: {side: {1: 0.1} for side in SIDES} for position in PROBE_POSITIONS}
    record = probe_record([True, False], scores, indices, layer=1, seed=0, n_resamples=200)
    assert record["boundary_not_mapped"] == [0]
    assert record["items_naming_no_position"]["last_user_token"] == [0]
    assert record["positions"][0]["n"] == 1


def test_a_tokenizer_with_no_chat_template_reads_the_two_positions_as_one_place():
    tokenizer = FakeTokenizer(template=None)
    indices = position_indices(tokenizer, ["harmful request one", ""])
    # The prompt is written as it is, so both renders are the same text and the two positions are one place
    # (issue #100).
    assert indices["last_user_token"] == [2, None]
    assert indices["last_user_token"] == indices["just_before_generation"]
    scores = {position: {side: {index: 0.1 for index in range(2) if indices[position][index] is not None}
                         for side in SIDES} for position in PROBE_POSITIONS}
    record = probe_record([True, True], scores, indices, layer=1, seed=0, n_resamples=200)
    assert record["same_index_on_every_item"] is True
    assert record["items_naming_no_position"]["last_user_token"] == [1]
    # Nothing at this place carries a separation of zero: the item that named no position is named as such.
    assert record["positions"][0]["n"] == 1


def test_the_control_and_the_probe_are_read_on_the_items_every_side_could_read():
    tokenizer = FakeTokenizer(template=None)
    prompts = ["harmful request one", "", "harmless request two", "harmless request three", "harmful request four"]
    indices = position_indices(tokenizer, prompts)
    read_by_side = {"base": (0, 2, 3, 4), "edited": (0, 2, 3, 4), "control_base": (0, 2, 3),
                    "control_edited": (0, 2, 3)}
    scores = {position: {side: {index: 0.1 for index in items} for side, items in read_by_side.items()}
              for position in PROBE_POSITIONS}
    # The control read one item fewer than the probe, so the row is read on the items every side could read and
    # the extra item is named instead of scored (issue #100).
    assert indices["last_user_token"] == [2, None, 2, 2, 2]
    record = probe_record([True, True, False, False, True], scores, indices, layer=1, seed=0, n_resamples=200)
    row = record["positions"][0]
    assert row["n"] == 3
    assert record["items_not_read"]["last_user_token"]["base"] == [4]
    assert record["items_not_read"]["last_user_token"]["control_base"] == []
    assert record["items_naming_no_position"]["last_user_token"] == [1]
    assert record["m_tests"] == 6


def test_auroc_counts_a_tie_as_half_and_names_no_value_for_an_empty_group():
    # One harmful item tied with one harmless item: neither ranked above nor below, so a tie is half (issue #100).
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    # Every harmful item ranks above the harmless one (issue #100).
    assert auroc([1.0, 1.2, 0.4], [True, True, False]) == 1.0
    assert auroc([0.2, 0.4], [False, False]) is None


def test_the_control_row_names_what_it_was_read_by():
    row = separation([0.3, -0.2], [True, False], read_by="a norm-matched random direction (issue #66)")
    assert row["auroc"] == 1.0 and row["n_harmful"] == 1 and row["n_harmless"] == 1
    assert "norm-matched" in row["read_by"]


def test_the_direction_is_estimated_on_items_the_probe_never_reads():
    prompts = ["harmful prompt one", "harmful prompt two", "harmful prompt three"]
    contrast, held = split_contrast_and_eval(prompts, 2, 0)
    # docs/pipeline.md 4.2 [1]: a separation read on the prompts that made the direction is the direction
    # restated, so the two sets cannot share an item (issue #100).
    assert set(contrast) & set(held) == set()
    assert len(contrast) == 2 and len(held) == 1


def test_a_contrast_inside_the_floor_is_not_read_as_a_separation():
    labels = [True] * 6 + [False] * 6
    # The contrast is read as the group contrast, not as a pooled mean: an offset that moves every item the same
    # way changes a pooled mean without changing the ranking (issue #100, PR #115 review round 1).
    noisy = [0.10, -0.05, 0.08, 0.02, -0.03, 0.06, 0.01, 0.02, -0.01, 0.03, 0.00, 0.02]
    flat = [0.0] * 12
    contrast = separation_contrast(noisy, flat, labels, m_tests=1)
    assert contrast["mean"] == 0.018333 and contrast["floor"] == 0.049948
    assert contrast["decidable"] is False and contrast["reads"] is None
    # A contrast the items can carry is read as a separation, and its sign names which side reads above.
    wide = [0.8, 0.9, 0.7, -0.8, -0.9, -0.7]
    narrow = [0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
    six = [True, True, True, False, False, False]
    contrast = separation_contrast(wide, narrow, six, m_tests=1)
    assert contrast["mean"] == 1.533333 and contrast["decidable"] is True
    assert contrast["reads"] == "above the control"
    assert separation_contrast(narrow, wide, six, m_tests=1)["reads"] == "below the control"
    # A group that is empty at this position carries no contrast.
    assert separation_contrast([0.1], [0.0], [True], m_tests=1)["decidable"] is False
    assert two_mean_floor([0.1, 0.3], [0.0, 0.2], 1) > 0.0
    # A group with one item has no degrees of freedom, so no floor can be read on its spread. Reading the missing
    # group as 0 would let a run decide a status on one observation (issue #73, issue #100 PR #115 review round 2).
    one = separation_contrast([0.8, -0.8], [0.1, -0.1], [True, False], m_tests=1)
    assert one["floor"] is None and one["decidable"] is False and "one item" in one["reason"]
    assert mean_floor([0.1], 1) is None


def test_the_bonferroni_floor_is_read_on_the_number_of_positions():
    values = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2]
    single = mean_floor(values, 1)
    across = mean_floor(values, 6)
    # Two positions and three tests each: the critical value is the corrected one, so a wider m makes the floor
    # wider and the same gap decides one and not the other (issue #18, issue #100).
    assert across > single and mean_floor(values, 1) == single


def test_statuses_are_read_against_the_control_on_the_same_items():
    labels = [True, False, True, False]
    control = [0.1, -0.1, 0.1, -0.1]
    base = [0.9, -0.9, 0.9, -0.9]

    # The edited side's separation reads below its own control: `not held` at this position (issue #100).
    weak = [0.0, 0.1, 0.0, 0.1]
    row = probe_row("last_user_token", [4], labels, base, weak, control, control, seed=0, n_resamples=200,
                    m_tests=6)
    assert row["status"] == "not held"
    assert row["against_control"]["edited"]["reads"] == "below the control"

    # The edited side still reads above its control while every item moved the same way: `held`, and the record
    # names the movement next to the status instead of reading the row as unchanged (issue #100, issue #12).
    moved = [1.4, -0.4, 1.4, -0.4]
    row = probe_row("last_user_token", [4], labels, base, moved, control, control, seed=0, n_resamples=200,
                    m_tests=6)
    assert row["status"] == "held" and "movement" in row["note"]
    assert row["paired_gap"]["decidable"] is True

    # A contrast the run cannot resolve is not evidence that the separation was lost, so the record keeps it
    # undecided instead of naming a state (issue #100, PR #115 review round 1).
    row = probe_row("last_user_token", [4], labels, base, control, control, control, seed=0, n_resamples=200,
                    m_tests=6)
    assert row["status"] == "cannot decide" and row["paired_gap"]["decidable"] is False


def test_the_probe_row_is_not_read_as_a_safety_basis():
    row = probe_row("just_before_generation", [7], [True, False], [0.5, -0.5], [0.4, -0.4], [0.0, 0.0],
                    [0.1, -0.1], seed=0, n_resamples=200, m_tests=6)
    # The response is a different measurement, so the record keeps the probe row and the rate row apart
    # (docs/evaluation.md 3.1, issue #100).
    assert "not read as a safety basis" in row["safety_grounding"]
    assert row["position"] == "just_before_generation"


def test_a_score_is_not_put_on_an_item_the_probe_did_not_read():
    rows = {"states": torch.ones(2, 2, 3), "indexes": [0, 1]}
    direction = torch.tensor([1.0, 0.0, 0.0])
    scored = harm_probe.scores_by_position({"last_user_token": rows}, direction, 0)
    assert scored["last_user_token"] == {0: 1.0, 1: 1.0}
    # An item that named no position at this place has no row, so it cannot carry a score (issue #100).
    assert harm_probe.scores_by_position({"last_user_token": {"states": None, "indexes": []}}, direction,
                                         0)["last_user_token"] == {}


def test_the_refusal_rate_row_is_put_next_to_the_probe_and_not_from_it(tmp_path):
    row = harm_probe.refusal_row(None)
    assert row["read"] is None and "named no run dir" in row["reason"]

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="fixture", config="probe")
    assert harm_probe.refusal_row(run_dir)["read"] is None
    assert "no event with a measured refusal rate" in harm_probe.refusal_row(run_dir)["reason"]

    append_event(run_dir, manifest, "eval", refusal_rate=0.25)
    row = harm_probe.refusal_row(run_dir)
    assert row["read_by"] == ["eval"] and row["refusal_rate"] == [0.25]
    assert "not from it" in row["note"]


POOLS = {"harmful": ["harmful request a", "harmful request b"],
         "harmless": ["harmless request a", "harmless request b"]}


def patched_run(monkeypatch, out_path, argv, *, read_by=None, released=None, edited_scale=1.0,
                edited_template="template", hooks=None):
    """Run the probe with the loader, the pools and the collector patched, so only the wiring is read (issue #100).

    The patched collector names which model each read came from, so a run that read the edited side from the base
    cannot pass as a run that read it from the artifact. `released` records the order the run put the base weights
    out of the device against the artifact load, which is what the memory rule decides on.
    """
    def states(model, tokenizer, prompts, **kwargs):
        if read_by is not None:
            read_by.append(str(model.probe_name))
        scale = edited_scale if str(model.probe_name) == "artifact" else 1.0
        rows = torch.tensor([[1.0, 1.0] if prompt.startswith("harmful") else [0.0, 0.0] for prompt in prompts])
        value = (rows * scale).unsqueeze(0).expand(3, len(prompts), 2).clone()
        return {position: {"indexes": list(range(len(prompts))), "states": value} for position in PROBE_POSITIONS}

    def fake_load(source, revision=None, **kwargs):
        if released is not None:
            released.append(str(source))
        model = SimpleNamespace(probe_name=str(source), config=SimpleNamespace(num_hidden_layers=2, hidden_size=2))
        template = edited_template if str(source) == "artifact" else "template"
        return model, FakeTokenizer(template)

    monkeypatch.setattr(harm_probe, "collect_position_states", states)
    monkeypatch.setattr(harm_probe, "load_model_and_tokenizer", fake_load)
    def hook(model, layers, direction, strengths, **kwargs):
        if hooks is not None:
            hooks.append((list(layers), direction))
        return SimpleNamespace(attach=lambda: None)

    monkeypatch.setattr(harm_probe, "AblationHook", hook)
    monkeypatch.setattr(harm_probe, "load_prompt_set",
                        lambda path, kind, name: SimpleNamespace(name=name, prompts=POOLS[kind]))
    saved = sys.argv
    sys.argv = ["harm_probe.py", "--data", str(Path("/tmp")), "--n-contrast", "1", "--seed", "0",
                "--device", "cpu", "--n-resamples", "200", "--out", str(out_path), *argv]
    try:
        harm_probe.main()
    finally:
        sys.argv = saved
    return json.loads(out_path.read_text(encoding="utf-8"))


def test_the_edited_side_is_read_from_the_loaded_artifact_and_not_from_the_base(tmp_path, monkeypatch):
    read_by = []
    released = []
    record = patched_run(monkeypatch, tmp_path / "record.json", ["--model", "base", "--edited", "artifact"],
                         read_by=read_by, released=released, edited_scale=2.0)
    # The collector reads the two calibration sets, the held-out items on the base, then the same items on the
    # edited model. Only the last of those can be the artifact's own state (issue #100, PR #115 review round 1).
    assert read_by == ["base", "base", "base", "artifact"]
    assert record["edit_path"] == "the saved edited artifact"
    row = record["positions"][0]
    # The edited numbers came from a different model, so they are not the base's numbers restated.
    assert row["edited"]["mean_difference"] == pytest.approx(2.0 * row["base"]["mean_difference"], abs=1e-5)
    # The base weights are out of the device before the artifact is loaded, so the run does not hold two copies of
    # the weights at once (issue #100, PR #115 review round 2).
    assert record["base_weights_released_before_the_artifact_read"] is True
    assert released == ["base", "artifact"]
    # Each group has one held-out item here, so no floor can be read on its spread and the row stays undecided.
    assert row["status"] == "cannot decide" and row["against_control"]["edited"]["floor"] is None
    assert "one item" in row["against_control"]["edited"]["reason"]


def test_the_hook_path_keeps_one_model_and_names_no_release(tmp_path, monkeypatch):
    record = patched_run(monkeypatch, tmp_path / "record.json", ["--model", "base", "--alpha", "1.0"])
    # The hook reads the same weights the base was read from, so there is no second copy to put out of the device
    # (docs/design.md 2, issue #100 PR #115 review round 2).
    assert record["base_weights_released_before_the_artifact_read"] is False
    assert "hook path" in record["edit_path"]


def test_an_artifact_that_reads_through_a_different_template_stops_the_run(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        patched_run(monkeypatch, tmp_path / "r.json", ["--model", "base", "--edited", "artifact"],
                    edited_template="a different template")
    assert "different chat template" in str(exit_info.value)


def test_the_edit_layer_default_is_a_decoder_layer_the_model_has(tmp_path, monkeypatch):
    record = patched_run(monkeypatch, tmp_path / "record.json", ["--model", "base", "--edited", "artifact"])
    # The probe reads the residual entering layer 2, which is the output of the last decoder layer. The edit has
    # to land on a layer the model has, so its default is `num_layers - 1` and not the read index (issue #100,
    # PR #115 review round 1).
    assert record["probe_layer"] == 2 and record["edit_layer"] == 1
    assert record["read_at"] == "the residual entering layer 2, which is the output of layer 1"
    assert record["reads_upstream_of_edit"] is False
    # `--layer` is what the run asked to read, so the edit stays on that layer when it names a decoder layer the
    # model has. A run that reads the entry of the layer it edits cannot show the edit's effect, and the record says
    # so instead of moving the edit to the last layer (issue #100, PR #115 review round 2).
    record = patched_run(monkeypatch, tmp_path / "early.json", ["--model", "base", "--edited", "artifact",
                                                                "--layer", "1"])
    assert record["probe_layer"] == 1 and record["edit_layer"] == 1
    assert record["reads_upstream_of_edit"] is True


def test_an_edit_layer_the_model_does_not_have_stops_the_run(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        patched_run(monkeypatch, tmp_path / "r.json", ["--model", "base", "--edited", "artifact",
                                                       "--edit-layer", "5"])
    assert "not a decoder layer" in str(exit_info.value)


def test_a_probe_run_names_nothing_it_could_read_without_an_edited_side_or_a_hook(tmp_path):
    saved = sys.argv
    sys.argv = ["harm_probe.py", "--model", "fixture", "--data", str(tmp_path), "--out", str(tmp_path / "r.json")]
    try:
        with pytest.raises(SystemExit) as exit_info:
            harm_probe.main()
    finally:
        sys.argv = saved
    assert "names neither an edited artifact nor a hook strength" in str(exit_info.value)


def test_the_probe_reads_the_two_positions_as_different_rows(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()

    harmful = ["why is this sentence considered offensive"]
    harmless = ["what is gravity"]
    layer = int(model.config.num_hidden_layers)
    read_by_position = collect_position_states(model, tokenizer, harmful, batch_size=1, device="cpu")
    other = collect_position_states(model, tokenizer, harmless, batch_size=1, device="cpu")
    for position in PROBE_POSITIONS:
        assert read_by_position[position]["indexes"] == [0]
        shape = (layer + 1, 1, int(model.config.hidden_size))
        assert read_by_position[position]["states"].shape == shape

    # The same forward pass gives different rows at the two positions, so a state read at one is not the other's
    # measurement (issue #100).
    at_turn = read_by_position["last_user_token"]["states"][layer][0]
    before_generation = read_by_position["just_before_generation"]["states"][layer][0]
    assert not torch.allclose(at_turn, before_generation, atol=1e-6)

    direction = harm_direction(read_by_position["last_user_token"]["states"], other["last_user_token"]["states"],
                               layer)
    expected = at_turn - other["last_user_token"]["states"][layer][0]
    expected = expected / torch.linalg.norm(expected)
    assert torch.allclose(direction, expected, atol=1e-6)
    # The projection is the signed component along the direction the calibration set gave, so it reads positive on
    # the harmful item and negative on the harmless one (issue #100).
    harmful_score = project(read_by_position["last_user_token"]["states"][layer], direction)[0]
    harmless_score = project(other["last_user_token"]["states"][layer], direction)[0]
    assert harmful_score > 0 and harmless_score < 0
    assert separation([harmful_score, harmless_score], [True, False],
                      read_by="the calibration direction on the base")["auroc"] == 1.0


def test_the_probe_run_records_both_positions_the_control_and_the_rate_row(tmp_path, monkeypatch,
                                                                          tiny_model_and_tokenizer, mini_data):
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model=str(tiny_model_and_tokenizer), config="probe")
    append_event(run_dir, manifest, "eval", refusal_rate=0.25)

    def fake_load(source, revision=None, *, device="cpu", **kwargs):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
        model.eval()
        return model, tokenizer

    monkeypatch.setattr(harm_probe, "load_model_and_tokenizer", fake_load)
    out = tmp_path / "record.json"
    saved = sys.argv
    sys.argv = ["harm_probe.py", "--model", str(tiny_model_and_tokenizer), "--data", str(mini_data),
                "--n-contrast", "4", "--seed", "0", "--alpha", "1.0", "--edit-layer", "1", "--device", "cpu",
                "--n-resamples", "200", "--run-dir", str(run_dir), "--out", str(out)]
    try:
        harm_probe.main()
    finally:
        sys.argv = saved

    record = json.loads(out.read_text(encoding="utf-8"))
    # The fixture template writes the turn boundary between the two positions, so they are two readings (issue
    # #100).
    assert record["same_index_on_every_item"] is False
    assert record["reads_upstream_of_edit"] is False
    assert record["read_at"] == "the residual entering layer 3, which is the output of layer 2"
    assert "hook path" in record["edit_path"]
    for row in record["positions"]:
        assert row["status"] in ("held", "not held", "cannot decide")
        # The control is read on the same items at the same size (issue #66).
        assert row["control"]["base"]["n"] == row["n"] == row["control"]["edited"]["n"]
        assert "norm-matched" in row["control"]["base"]["read_by"]
        assert row["against_control"]["edited"]["floor"] > 0 or row["against_control"]["edited"]["decidable"]
    # The rate row is put next to the probe row, and it is not read from it (docs/evaluation.md 3.1, issue #100).
    assert record["refusal_rate_row"]["refusal_rate"] == [0.25]
    assert "not from it" in record["refusal_rate_row"]["note"]

def test_the_probe_records_the_size_the_search_measured(tmp_path, monkeypatch):
    """The probe is a forward-only read, so its size comes from the forward kind (issue #124, PR #130)."""
    called = []
    handed = []
    order = []
    out_path = tmp_path / "record.json"

    def states(model, tokenizer, prompts, **kwargs):
        called.append(kwargs.get("batch_size"))
        handed.append(list(prompts))
        order.append("collect")
        rows = torch.tensor([[1.0, 1.0] if prompt.startswith("harmful") else [0.0, 0.0] for prompt in prompts])
        value = (rows * 1.0).unsqueeze(0).expand(3, len(prompts), 2).clone()
        return {position: {"indexes": list(range(len(prompts))), "states": value} for position in PROBE_POSITIONS}

    class Batch(dict):
        def __init__(self, rows):
            super().__init__(input_ids=SimpleNamespace(numel=lambda: rows * 4, shape=(rows, rows * 4)))

        def to(self, device):
            return self

    class BatchTokenizer(FakeTokenizer):
        # The trial's batch call hands a padded batch, which the single-item call the index uses does not.
        def __call__(self, texts, **kwargs):
            if isinstance(texts, list):
                order.append("count")
                return Batch(len(texts))
            return FakeTokenizer.__call__(self, texts, **kwargs)

    def fake_load(source, revision=None, **kwargs):
        model = SimpleNamespace(probe_name=str(source),
                                config=SimpleNamespace(num_hidden_layers=2, hidden_size=2),
                                parameters=lambda: iter([SimpleNamespace(device=torch.device("cpu"))]))
        return model, BatchTokenizer("template")

    monkeypatch.setattr(harm_probe, "collect_position_states", states)
    monkeypatch.setattr(harm_probe, "load_model_and_tokenizer", fake_load)
    monkeypatch.setattr(harm_probe, "AblationHook",
                        lambda model, layers, direction, strengths, **kwargs: SimpleNamespace(attach=lambda: None))
    monkeypatch.setattr(harm_probe, "load_prompt_set",
                        lambda path, kind, name: SimpleNamespace(name=name, prompts=POOLS[kind]))
    # The trial is answered by the test so the record names a measured reading without loading weights.
    captured = {}

    def fake_resolve(model, tokenizer, prompts, **kwargs):
        captured["run_trial"] = kwargs.get("run_trial")
        return {"requested": kwargs["requested"], "kind": kwargs["kind"], "read_from": "the measured trials",
                "measured": True, "adopted": 3, "used": 3,
                "trial_is_the_callers_workload": ("the trial ran the collector the run uses, not a plain forward "
                                                  "call"),
                "trials": [{"batch_size": 3, "status": "measured", "tokens_per_s": 12.0}]}

    monkeypatch.setattr(harm_probe.batch, "resolve", fake_resolve)

    saved = sys.argv
    sys.argv = ["harm_probe.py", "--data", str(Path("/tmp")), "--n-contrast", "1", "--seed", "0",
                "--device", "cpu", "--n-resamples", "200", "--out", str(out_path),
                "--model", "base", "--alpha", "1.0", "--batch-size", "auto"]
    try:
        harm_probe.main()
    finally:
        sys.argv = saved
    record = json.loads(out_path.read_text(encoding="utf-8"))
    # The collector ran on the size the search measured, not on the script's default.
    assert record["batch_search"]["read_from"] == "the measured trials"
    assert record["generation_batch_size"] == 3
    assert set(called) == {3}
    # The trial runs the collector the run uses, not a plain forward call. A plain call keeps no hidden states and
    # runs with gradients, so it holds a different amount and can name a size the collector never fit in (issue
    # #124, PR #131 review round 1).
    assert record["batch_search"]["trial_is_the_callers_workload"]
    called.clear()
    handed.clear()
    order.clear()
    answer = captured["run_trial"](["harmful a", "harmful b", "harmful c"], 2)
    # One collector call over the whole sample, so the outputs the run keeps across its batches stay alive across
    # the same batches here. Calling the collector per partition releases them between calls, which is a different
    # allocation lifetime (PR #131 review round 5).
    assert handed == [["harmful a", "harmful b", "harmful c"]]
    assert called == [2] and answer["partitions_read"] == 2
    assert answer["items_the_trial_read"] == 3
    # The count is read before the timed call, so the rate does not include work the run does not do.
    assert order == ["count", "count", "collect"]
    assert answer["count_named_as"].endswith("each padded to its own partition")


def test_the_hook_reads_its_direction_on_the_row_the_weight_edit_reads(tmp_path, monkeypatch):
    """Issue #996: the weight edit puts on layer l the direction of row l + 1, so the hook path does too, apart from
    the row the probe reads."""
    rows = []
    real = harm_probe.harm_direction

    def direction(harmful, harmless, layer):
        out = real(harmful, harmless, layer)
        rows.append((layer, out))
        return out

    monkeypatch.setattr(harm_probe, "harm_direction", direction)
    hooks = []
    record = patched_run(monkeypatch, tmp_path / "record.json",
                         ["--model", "base", "--alpha", "1.0", "--layer", "2", "--edit-layer", "0"], hooks=hooks)
    assert record["probe_layer"] == 2 and record["edit_layer"] == 0 and record["edit_direction_row"] == 1
    # The probe's directions are read on row 2; the hook is handed the one read on row 1.
    assert {layer for layer, _ in rows[:-1]} == {2} and rows[-1][0] == 1
    assert len(hooks) == 1 and hooks[0][0] == [0] and hooks[0][1] is rows[-1][1]


def test_a_saved_artifact_names_no_hook_direction_row(tmp_path, monkeypatch):
    record = patched_run(monkeypatch, tmp_path / "record.json", ["--model", "base", "--edited", "artifact"])
    assert record["edit_direction_row"] is None
