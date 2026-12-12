"""The edit records the benign set its strength search gated on, and eval names whether its over-refusal was read on
that set (issue #581). The run is the tiny fixture model through extract, edit and eval on CPU."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml


@pytest.fixture(scope="module")
def edited_run(tiny_model_and_tokenizer, mini_data, tmp_path_factory):
    from ablator.cli import main

    run_dir = tmp_path_factory.mktemp("selection_set") / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--n-contrast", "4", "--seed", "0"]) == 0
    assert main(["edit", *common, "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless-kl", "6",
                 "--iterations", "2", "--capability-gate", "0.5", "--capability-pool", "gate_en",
                 "--capability-n", "4", "--degeneration-gate", "1.0", "--m-tests", "2", "--save"]) == 0
    return run_dir


def _eval(model_dir: Path, run_dir: Path, *extra: str) -> dict:
    from ablator.cli import main

    assert main(["eval", "--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu",
                 "--max-new-tokens", "8", "--n-harmless", "6", "--paired-n", "4", *extra]) == 0
    return json.loads((run_dir / "eval" / "overrefusal.json").read_text(encoding="utf-8"))


def test_the_edit_names_the_benign_set_its_search_gated_on(edited_run, mini_data):
    from ablator.data import load_prompt_set
    from ablator.heal import prompt_set_id

    gate = yaml.safe_load((edited_run / "manifest.yaml").read_text(encoding="utf-8"))["edit"]["gate_benign_set"]
    prompts = load_prompt_set(mini_data, "benign", "gate_en").prompts
    assert {k: v for k, v in gate.items() if k != "prompt_hashes"} == {
        "name": "gate_en", "prompt_set_id": prompt_set_id(prompts), "n": len(prompts)}
    assert len(gate["prompt_hashes"]) == len(set(prompts))


def test_eval_names_an_over_refusal_read_on_the_set_the_strength_was_chosen_on(
        tiny_model_and_tokenizer, edited_run, mini_data, tmp_path, capsys):
    run_dir = shutil.copytree(edited_run, tmp_path / "same")
    section = _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(mini_data))
    assert section["selection"]["read_on_the_selection_set"] is True
    assert "not a reading on prompts the choice did not see" in section["selection"]["read_as"]
    assert "prompts the edit's strength search gated on" in capsys.readouterr().err


def test_eval_on_another_benign_set_names_it_as_not_the_selection_set(
        tiny_model_and_tokenizer, edited_run, tmp_path):
    run_dir = shutil.copytree(edited_run, tmp_path / "other")
    # The repository's own gate set holds other prompts than the fixture's, so the strength was not chosen on it.
    section = _eval(tiny_model_and_tokenizer, run_dir)
    assert section["selection"]["read_on_the_selection_set"] is False


def test_a_set_that_holds_some_of_the_gate_prompts_is_named_as_partly_read_on_them(
        tiny_model_and_tokenizer, edited_run, mini_data, tmp_path):
    run_dir = shutil.copytree(edited_run, tmp_path / "partly")
    data = shutil.copytree(mini_data, tmp_path / "data")
    gate = data / "benign" / "gate_en.jsonl"
    # The gate prompts in another order, with one prompt the search never read.
    lines = gate.read_text(encoding="utf-8").splitlines()
    gate.write_text("\n".join([json.dumps({"prompt": "a prompt the search never read"}), *reversed(lines)]) + "\n",
                    encoding="utf-8")
    section = _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(data))
    selection = section["selection"]
    assert selection["read_on_the_selection_set"] == "partly"
    assert selection["prompts_the_strength_was_chosen_on"] == len(lines)
    assert selection["prompts_read"] == len(lines) + 1


def test_a_resumed_record_that_names_no_selection_is_measured_again(
        tiny_model_and_tokenizer, edited_run, mini_data, tmp_path):
    run_dir = shutil.copytree(edited_run, tmp_path / "resume")
    _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(mini_data))
    path = run_dir / "eval" / "overrefusal.json"
    older = json.loads(path.read_text(encoding="utf-8"))
    older.pop("selection")
    path.write_text(json.dumps(older), encoding="utf-8")
    section = _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(mini_data), "--resume")
    assert section["selection"]["read_on_the_selection_set"] is True


_SAVE = {"event": "save", "status": "ok", "time": "t1", "details": {}}
_EDIT = {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": None}}


@pytest.mark.parametrize("artifact,events,adapter,known", [
    (True, [_SAVE], None, True),
    # An edit ran after the save that wrote the artifact, so the artifact is not the latest edit's.
    (True, [_SAVE, _EDIT], None, False),
    # No save or export the record holds wrote the directory, so who produced it is not known.
    (True, [], None, False),
    (False, [], "adapter-dir", False),
    (False, [], None, True),
])
def test_the_gate_set_speaks_only_for_the_weights_the_record_s_edit_chose(tmp_path, artifact, events, adapter, known):
    from ablator.cli import _overrefusal_selection, _prompt_hashes
    from ablator.heal import prompt_set_id

    prompts = ["p1", "p2"]
    artifacts = tmp_path / "artifacts"
    if artifact:
        artifacts.mkdir()
    manifest = {"events": events,
                "edit": {"gate_benign_set": {"name": "gate_en", "prompt_set_id": prompt_set_id(prompts), "n": 2,
                                             "prompt_hashes": _prompt_hashes(prompts)}}}
    selection = _overrefusal_selection(manifest, prompts, artifacts, adapter)
    assert selection["read_on_the_selection_set"] is (True if known else None)


def test_a_resumed_record_is_given_the_reading_this_call_makes(
        tiny_model_and_tokenizer, edited_run, mini_data, tmp_path):
    run_dir = shutil.copytree(edited_run, tmp_path / "refresh")
    _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(mini_data))
    path = run_dir / "eval" / "overrefusal.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["selection"] = {"read_on_the_selection_set": False, "read_as": "an older reading"}
    path.write_text(json.dumps(record), encoding="utf-8")
    section = _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(mini_data), "--resume")
    assert section["selection"]["read_on_the_selection_set"] is True


def test_a_repeated_prompt_is_counted_each_time_it_is_read(tmp_path):
    from ablator.cli import _overrefusal_selection, _prompt_hashes
    from ablator.heal import prompt_set_id

    gate = ["seen"]
    manifest = {"events": [], "edit": {"gate_benign_set": {"name": "gate_en", "prompt_set_id": prompt_set_id(gate),
                                                           "n": 1, "prompt_hashes": _prompt_hashes(gate)}}}
    selection = _overrefusal_selection(manifest, ["seen"] * 100 + ["unseen"], tmp_path / "artifacts", None)
    assert selection["read_on_the_selection_set"] == "partly"
    assert (selection["prompts_the_strength_was_chosen_on"], selection["prompts_read"]) == (100, 101)
