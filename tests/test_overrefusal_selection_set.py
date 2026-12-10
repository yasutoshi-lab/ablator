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
    assert main(["extract", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--n-contrast", "4", "--seed", "0"]) == 0
    assert main(["edit", *common, "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless-kl", "6",
                 "--iterations", "2", "--capability-gate", "0.5", "--capability-pool", "gate_en",
                 "--capability-n", "4", "--degeneration-gate", "0.5", "--m-tests", "2", "--save"]) == 0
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
    assert gate == {"name": "gate_en", "prompt_set_id": prompt_set_id(prompts), "n": len(prompts)}


def test_eval_names_an_over_refusal_read_on_the_set_the_strength_was_chosen_on(
        tiny_model_and_tokenizer, edited_run, mini_data, tmp_path, capsys):
    run_dir = shutil.copytree(edited_run, tmp_path / "same")
    section = _eval(tiny_model_and_tokenizer, run_dir, "--data-root", str(mini_data))
    assert section["selection"]["read_on_the_selection_set"] is True
    assert "not a reading on prompts the choice did not see" in section["selection"]["read_as"]
    assert "the set the edit's strength search gated on" in capsys.readouterr().err


def test_eval_on_another_benign_set_names_it_as_not_the_selection_set(
        tiny_model_and_tokenizer, edited_run, tmp_path):
    run_dir = shutil.copytree(edited_run, tmp_path / "other")
    # The repository's own gate set holds other prompts than the fixture's, so the strength was not chosen on it.
    section = _eval(tiny_model_and_tokenizer, run_dir)
    assert section["selection"]["read_on_the_selection_set"] is False
