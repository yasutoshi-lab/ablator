"""issue #500: `--exclude-layers` is read before the models are loaded. A part that is not a layer number, and a
layer the model does not have, stop the call before any load.

CPU only. The layer count is read from the suite's tiny Llama config (3 layers); the model load is replaced by a
function that fails the test if it is reached.
"""
import pytest

from ablator import cli
from ablator import manifest as manifest_mod


def _run_dir(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="m", config="test", seed=0)
    return run_dir


@pytest.mark.parametrize("value,part", [("1;2", "'1;2'"), ("1-3", "'1-3'"), ("0,x", "'x'"),
                                        # Review round 1: a negative number is refused with no config read.
                                        ("-1", "'-1' is negative")])
def test_a_part_that_is_not_a_layer_number_is_named(tmp_path, capsys, value, part):
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(_run_dir(tmp_path)), "--device", "cpu",
                   "--exclude-layers", value])
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSED" in out and part in out and "issue #500" in out, out


@pytest.mark.parametrize("value,outside", [("0,3", "[3]"), ("5", "[5]")])
def test_a_layer_the_model_does_not_have_is_refused_before_the_load(tiny_model_and_tokenizer, tmp_path, capsys,
                                                                    monkeypatch, value, outside):
    def no_load(*a, **k):
        raise AssertionError("the model was loaded before the refusal")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", no_load)
    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda *a, **k: ({}, None))
    rc = cli.main(["edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(_run_dir(tmp_path)),
                   "--device", "cpu", "--exclude-layers", value])
    out = capsys.readouterr().out
    assert rc == 2 and outside in out and "3 layers" in out, out


def test_the_parse_and_the_range():
    assert cli.parse_exclude_layers(" 1, 2 ,") == [1, 2] and cli.parse_exclude_layers("") is None
    with pytest.raises(ValueError, match="negative"):
        cli.parse_exclude_layers("2,-1")
    assert cli.exclude_layers_outside([-1, 0, 2, 3], 3) == [-1, 3]
