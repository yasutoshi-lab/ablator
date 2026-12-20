"""issue #477: an acquisition that reads one row per layer is not run on a direction stored as a row or a span.

The refusals are read with the direction file written by the test and the model load replaced by a call that fails
the test, so no model is loaded. The search case runs the real CLI on the tiny CPU model the suite builds (8
contrast items, 8 new tokens, 4 shape trials).
"""
import pytest
import torch
import yaml
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.edit import search as search_mod


def _run_dir(tmp_path, direction):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test-model", config="test-config", seed=0)
    (run_dir / "direction").mkdir(parents=True)
    save_file({"direction": direction}, str(run_dir / "direction" / "direction.safetensors"))
    return run_dir


@pytest.mark.parametrize("mode,direction", [("per_layer", torch.zeros(8)), ("interpolated", torch.zeros(8)),
                                            ("momentum", torch.zeros(8)),
                                            ("per_layer", torch.zeros(12, 8)),
                                            ("interpolated", torch.zeros(12, 8)),
                                            ("momentum", torch.zeros(12, 8))])
def test_a_mode_that_reads_a_row_per_layer_is_refused_before_any_load(tmp_path, monkeypatch, capsys, mode,
                                                                      direction):
    run_dir = _run_dir(tmp_path, direction)
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    monkeypatch.setattr(cli, "pinned_commit", lambda *a, **k: pytest.fail("no base is pinned for a refused call"))
    status = cli.main(["edit", "--run-dir", str(run_dir), "--model", "test-model", "--direction-mode", mode])
    assert status == 2
    err = capsys.readouterr().err
    assert f"--direction-mode {mode}" in err and "issue #477" in err


def test_the_search_draws_only_the_acquisition_a_single_row_answers(tiny_model_and_tokenizer, tmp_path,
                                                                    monkeypatch):
    seen = {}
    original = search_mod.StrengthSearch.run_shape_search

    def spy(self, direction, base_model, **kwargs):
        seen.update(kwargs)
        return original(self, direction, base_model, **kwargs)

    monkeypatch.setattr(search_mod.StrengthSearch, "run_shape_search", spy)
    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    cli.main(["provenance", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"])
    cli.main(["extract", "--b1-empty", "unfiltered", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
              "--n-contrast", "8", "--seed", "0", "--no-probe-budget"])
    code = cli.main(["edit", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
                     "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
                     "--shape-trials", "4", "--iterations", "1", "--direction-mode", "search"])
    assert code == 0
    assert seen["acquisitions"] == ("single_layer",) and seen["stored_as"] == "single_row"
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]
    assert edit["acquisitions_left_out"]["left_out"] == ["per_layer", "interpolated", "momentum"]
    assert not any(t.get("not_run") for t in edit["shape_trials"])


def test_a_search_that_chose_nothing_names_the_acquisitions_it_left_out(tiny_model_and_tokenizer, tmp_path,
                                                                       monkeypatch):
    """A search whose rule chose nothing still names the acquisitions it left out (PR #523 review round 1). Same
    tiny CPU model, 2 shape trials; the search's answer is read as choosing nothing by the test."""
    original = search_mod.StrengthSearch.run_shape_search

    def chose_nothing(self, direction, base_model, **kwargs):
        result = original(self, direction, base_model, **kwargs)
        result.update(edit_applied=False, choice_read_on="the test read the search as choosing nothing")
        return result

    monkeypatch.setattr(search_mod.StrengthSearch, "run_shape_search", chose_nothing)
    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    cli.main(["provenance", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"])
    cli.main(["extract", "--b1-empty", "unfiltered", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
              "--n-contrast", "8", "--seed", "0", "--no-probe-budget"])
    cli.main(["edit", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
              "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
              "--shape-trials", "2", "--iterations", "1", "--direction-mode", "search"])
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    edit = [e for e in events if e["event"] == "edit"][-1]
    assert edit["status"] == "not applied", edit["status"]
    assert edit["details"]["acquisitions_left_out"]["left_out"] == ["per_layer", "interpolated", "momentum"]

