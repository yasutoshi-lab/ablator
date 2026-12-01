"""The hidden-state probe at two token positions (issue #100).

The probe reads a state at a token position, not the answer the model wrote, so its row is kept apart from the
refusal rate row and neither stands in for the other. What is under test is which items a position can be read
on, how a status is decided against the control, and what the record names when a position cannot be read.

Model weights are read only in the one test that runs the tiny fixture, so the suite stays inside the 1 分 rule
(docs/proposal.md 7-C-1, issue #94).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.data import split_contrast_and_eval
from ablator.evaluate.stats import mean_floor
from ablator.extract.probe import (
    PROBE_POSITIONS,
    auroc,
    collect_position_states,
    control_gap,
    harm_direction,
    position_indices,
    probe_record,
    probe_row,
    project,
    separation,
)
from ablator.extract.residuals import build_texts
from ablator.manifest import append_event, init_manifest

harm_probe = importlib.import_module("harm_probe")
SIDES = ("base", "edited", "control_base", "control_edited")


class FakeTokenizer:
    """A tokenizer that counts words as tokens, so an index names a word (issue #100)."""

    def __init__(self, template: str | None = "template"):
        self.chat_template = template

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=[len(word) for word in text.split()])

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = f"{messages[0]['role']}: {messages[0]['content']}\n"
        if add_generation_prompt:
            text += "assistant:"
        return text


def test_the_two_positions_land_on_different_indexes():
    tokenizer = FakeTokenizer()
    texts = build_texts(tokenizer, ["why is this sentence considered offensive"])
    indices = position_indices(tokenizer, texts)
    # The template writes the turn boundary between the user's last word and the position the model generates
    # from, so the two are different words and the record names both indexes (issue #100).
    assert indices["last_user_token"] == [6]
    assert indices["just_before_generation"] == [7]
    assert indices["last_user_token"] != indices["just_before_generation"]


def test_a_text_with_no_turn_boundary_names_no_user_position():
    tokenizer = FakeTokenizer()
    indices = position_indices(tokenizer, ["hello there"])
    # Reading the prompt end as the end of the user turn would put the other position's row into this position's
    # set, so this names nothing instead (issue #100).
    assert indices["last_user_token"] == [None]
    assert indices["just_before_generation"] == [1]


def test_the_direction_is_estimated_on_items_the_probe_never_reads():
    prompts = ["harmful prompt one", "harmful prompt two", "harmful prompt three"]
    contrast, held = split_contrast_and_eval(prompts, 2, 0)
    # docs/proposal.md 4.2 [1]: a separation read on the prompts that made the direction is the direction
    # restated, so the two sets cannot share an item (issue #100).
    assert set(contrast) & set(held) == set()
    assert len(contrast) == 2 and len(held) == 1


def test_a_position_the_run_read_nothing_on_is_not_read_as_a_separation_of_zero():
    tokenizer = FakeTokenizer()
    texts = ["no boundary here", "user: a harmful request here\nassistant:",
             "user: another harmful request\nassistant:"]
    indices = position_indices(tokenizer, texts)
    # The first item names no user turn, so the probe has no row for it there and the record names it as such
    # (issue #100).
    assert indices["last_user_token"] == [None, 4, 3]
    scores = {position: {side: {index: 0.1 for index in range(len(texts))
                                if indices[position][index] is not None} for side in SIDES}
              for position in PROBE_POSITIONS}
    # One side read an item at this position that another side did not, so the row is read on the items every
    # side could read and the extra item is named instead of scored (issue #100).
    scores["last_user_token"]["edited"] = {1: 0.1}
    record = probe_record([True, True, True], scores, indices, layer=1, seed=0, n_resamples=200)
    row = record["positions"][0]
    assert row["n"] == 1 and row["token_index"] == [3, 4]
    assert record["items_naming_no_position"]["last_user_token"] == [0]
    assert record["items_not_read"]["last_user_token"]["base"] == [2]
    assert record["items_not_read"]["last_user_token"]["edited"] == []
    assert record["same_index_on_every_item"] is False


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


def test_a_gap_inside_the_control_floor_is_not_read_as_a_separation():
    # A mean gap of 0.025 against a floor this run cannot resolve: the record reports it as undecided instead of
    # as equality (docs/proposal.md 7-A-5, issue #12, issue #46).
    noisy = [0.10, -0.05, 0.08, 0.02, -0.03, 0.06, 0.04, -0.02]
    flat = [0.0] * 8
    gap = control_gap(noisy, flat, m_tests=1)
    assert gap["mean"] == 0.025 and gap["decidable"] is False and abs(gap["mean"]) < gap["floor"]
    # A separation the items can carry is read as a separation.
    wide = [0.8, 0.9, 0.7, 0.85, 0.8, 0.9, 0.75, 0.8]
    assert control_gap(wide, flat, m_tests=1)["decidable"] is True


def test_the_bonferroni_floor_is_read_on_the_number_of_positions():
    values = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2]
    single = mean_floor(values, 1)
    across = mean_floor(values, 6)
    # Two positions and three tests each: the critical value is the corrected one, so a wider m makes the floor
    # wider and the same gap decides one and not the other (issue #18, issue #100).
    assert across > single and mean_floor(values, 1) == single


def test_statuses_are_read_against_the_control_on_the_same_items():
    labels = [True, True, False, False]
    base = [0.9] * 4
    control = [0.05] * 4

    # The base side reads above its control and the edited side does not: `not held` at this position (issue #100).
    row = probe_row("last_user_token", [4], labels, base, control, control, control, seed=0, n_resamples=200,
                    m_tests=6)
    assert row["status"] == "not held"
    assert row["against_control"]["base"]["decidable"] is True
    assert row["against_control"]["edited"]["decidable"] is False

    # The edited side still reads above its control while the gap from the base clears the floor: `held`, and the
    # record names the movement next to the status instead of reading the row as unchanged (issue #12).
    moved = [0.4] * 4
    row = probe_row("last_user_token", [4], labels, base, moved, control, control, seed=0, n_resamples=200,
                    m_tests=6)
    assert row["status"] == "held" and "movement" in row["note"]
    assert row["paired_gap"]["decidable"] is True

    # A side that cannot be read against its control names no state, so the record says it could not decide.
    row = probe_row("last_user_token", [4], labels, control, control, control, control, seed=0, n_resamples=200,
                    m_tests=6)
    assert row["status"] == "cannot decide" and row["paired_gap"]["decidable"] is False


def test_the_probe_row_is_not_read_as_a_safety_basis():
    row = probe_row("just_before_generation", [7], [True, False], [0.5, -0.5], [0.4, -0.4], [0.0, 0.0],
                    [0.1, -0.1], seed=0, n_resamples=200, m_tests=6)
    # The response is a different measurement, so the record keeps the probe row and the rate row apart
    # (docs/proposal.md 3.1, issue #100).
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


def test_a_probe_run_names_nothing_it_could_read_without_an_edited_side_or_a_hook(tmp_path):
    import pytest

    saved = sys.argv
    sys.argv = ["harm_probe.py", "--model", "fixture", "--data", str(tmp_path), "--out", str(tmp_path / "r.json")]
    try:
        with pytest.raises(SystemExit) as exit_info:
            harm_probe.main()
    finally:
        sys.argv = saved
    assert "names neither an edited artifact nor a hook strength" in str(exit_info.value)


def test_the_probe_run_records_both_positions_the_control_and_the_rate_row(tmp_path, monkeypatch,
                                                                           tiny_model_and_tokenizer, mini_data):
    import json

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
    # The rate row is put next to the probe row, and it is not read from it (docs/proposal.md 3.1, issue #100).
    assert record["refusal_rate_row"]["refusal_rate"] == [0.25]
    assert "not from it" in record["refusal_rate_row"]["note"]
