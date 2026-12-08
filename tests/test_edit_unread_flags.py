"""issue #499: a flag that only takes effect beside another one is refused before the model is loaded when the other
one is missing, so the record cannot say the run read a value nothing read.

CPU only and nothing is loaded: the refusal is read before the model, on a run dir that holds a bare manifest.
"""
import pytest

from ablator import cli
from ablator import manifest as manifest_mod


@pytest.mark.parametrize("flags,needle", [
    (["--alpha-in", "0.5"], "--edit-targets out+qkv"),
    (["--alpha-in", "0.5", "--edit-targets", "out"], "--edit-targets out+qkv"),
    (["--direction-index", "2.5"], "no mode"),
    (["--direction-index", "2.5", "--direction-mode", "search", "--shape-trials", "2"], "search"),
    (["--direction-mode", "search"], "--shape-trials 0"),
])
def test_a_flag_nothing_would_read_is_refused_before_the_model(tmp_path, capsys, monkeypatch, flags, needle):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="m", config="test", seed=0)

    def no_load(*a, **k):
        raise AssertionError("the model was loaded before the refusal")

    monkeypatch.setattr(cli, "load_model", no_load, raising=False)
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run_dir), "--device", "cpu", *flags])
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSED" in out and "issue #499" in out and needle in out, out


def test_the_help_reads_the_index_as_a_row_position():
    edit = next(a for a in cli.build_parser()._subparsers._group_actions[0].choices["edit"]._actions
                if "--direction-index" in a.option_strings)
    assert "row position" in edit.help and "Not a fraction" in edit.help
