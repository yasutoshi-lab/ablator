"""Layer selection is scored on the scope the run named, and the divergence names how many of its prompts the
edit's KL gate read (issue #596)."""

import importlib.util
from pathlib import Path

import torch

from ablator import cli


def _estimator_tests():
    spec = importlib.util.spec_from_file_location("_direction_estimators_596",
                                                  Path(__file__).with_name("test_direction_estimators.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_layer_selection_reads_the_scope_the_run_named(tmp_path, monkeypatch):
    from ablator.extract import select

    env = _estimator_tests()
    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)
    seen = {}

    def fake_select(model, tokenizer, direction, harmful, harmless, **kwargs):
        seen["judge_scope"] = kwargs.get("judge_scope")
        return {"layer": 0, "scores": [{"layer": 0, "non_refusal_rate": 0.5, "judged": 4, "kl": 0.05}],
                "judge_scope": kwargs.get("judge_scope"), "decidable": True, "reason": "the test put it",
                "floor": 0.1, "m_tests": 1, "threshold": 0.2, "fixed_layer": 0}

    monkeypatch.setattr(select, "select_layer", fake_select)
    run_dir = env._extract_env(tmp_path, monkeypatch, env._row_states([same, answered, answered], [same, same, same]))
    assert cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--select-layer",
                     "--judge-scope", "whole_text", "--n-contrast", "10", "--no-probe-budget",
                     "--device", "cpu"]) == 0
    assert seen["judge_scope"] == "whole_text"


def test_the_overlap_is_counted_on_the_divergence_digests(tmp_path):
    gate = ["a", "b", "c"]
    manifest = {"edit": {"kl_gate_set": {"name": "pool_en", "n": 3, "prompt_digests": cli._prompt_digests(gate)}}}
    overlap = cli._kl_gate_overlap(manifest, cli._prompt_digests(["b", "c", "d", "e"]), tmp_path / "artifacts", None)
    assert overlap["prompts_the_kl_gate_read"] == 2 and overlap["prompts_read"] == 4
    assert overlap["kl_gate_set"] == {"name": "pool_en", "n": 3}
    none = cli._kl_gate_overlap(manifest, cli._prompt_digests(["x"]), tmp_path / "artifacts", None)
    assert none["prompts_the_kl_gate_read"] == 0 and none["read_as"].startswith("none of the prompts")


def test_an_older_record_or_other_weights_name_the_overlap_as_not_known(tmp_path):
    older = cli._kl_gate_overlap({"edit": {}}, ["a"], tmp_path / "artifacts", None)
    assert older["prompts_the_kl_gate_read"] is None and "names no prompts" in older["read_as"]
    manifest = {"edit": {"kl_gate_set": {"prompt_digests": cli._prompt_digests(["a"])}}}
    digests = cli._prompt_digests(["a"])
    adapter = cli._kl_gate_overlap(manifest, digests, tmp_path / "artifacts", "some/adapter")
    assert adapter["prompts_the_kl_gate_read"] is None and "not the record's latest edit" in adapter["read_as"]
    # A rebuild that did not reproduce the recorded edit is other weights (review round 1).
    rebuilt = cli._kl_gate_overlap(manifest, digests, tmp_path / "artifacts", None, reconstructed=False)
    assert rebuilt["prompts_the_kl_gate_read"] is None
    assert cli._kl_gate_overlap(manifest, digests, tmp_path / "artifacts", None,
                                reconstructed=True)["prompts_the_kl_gate_read"] == 1


def test_a_repeated_prompt_is_counted_each_time_it_was_read(tmp_path):
    """The divergence reads each occurrence, so the overlap counts each one (review round 2)."""
    from ablator.heal import prompt_digest

    manifest = {"edit": {"kl_gate_set": {"prompt_digests": cli._prompt_digests(["a"])}}}
    read = [prompt_digest(p) for p in ["a", "a", "b"]]
    overlap = cli._kl_gate_overlap(manifest, read, tmp_path / "artifacts", None)
    assert overlap["prompts_read"] == 3 and overlap["prompts_the_kl_gate_read"] == 2


def test_the_rebuild_the_reading_was_made_on_is_kept(tmp_path):
    manifest = {"edit": {"kl_gate_set": {"prompt_digests": cli._prompt_digests(["a"])}}}
    overlap = cli._kl_gate_overlap(manifest, cli._prompt_digests(["a"]), tmp_path / "artifacts", None, False)
    assert overlap["rebuild_reproduced_the_edit"] is False and overlap["prompts_the_kl_gate_read"] is None
