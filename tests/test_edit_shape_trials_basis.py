"""issue #292: a kernel-shape search named on a stored basis is refused, not dropped without a word.

The direction file is written by the test and the model load is replaced by a call that fails the test, so no model
is loaded and no card is needed."""
import pytest
import torch
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod


def _run_dir(tmp_path, direction):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test-model", config="test-config", seed=0)
    (run_dir / "direction").mkdir(parents=True)
    save_file({"direction": direction}, str(run_dir / "direction" / "direction.safetensors"))
    return run_dir


def test_shape_trials_on_a_basis_is_refused_before_any_load(tmp_path, monkeypatch, capsys):
    run_dir = _run_dir(tmp_path, torch.zeros(3, 8))
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    monkeypatch.setattr(cli, "pinned_commit", lambda *a, **k: pytest.fail("no base is pinned for a refused call"))
    status = cli.main(["edit", "--run-dir", str(run_dir), "--model", "test-model", "--shape-trials", "4"])
    assert status == 2
    out = capsys.readouterr().out
    assert "--shape-trials 4" in out and "3 row(s)" in out


def test_shape_trials_on_a_single_direction_goes_on_to_the_load(tmp_path, monkeypatch):
    run_dir = _run_dir(tmp_path, torch.zeros(8))

    class Loaded(Exception):
        pass

    def load(*a, **k):
        raise Loaded

    monkeypatch.setattr(cli, "pinned_commit", lambda *a, **k: ({}, None))
    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
    with pytest.raises(Loaded):
        cli.main(["edit", "--run-dir", str(run_dir), "--model", "test-model", "--shape-trials", "4"])
