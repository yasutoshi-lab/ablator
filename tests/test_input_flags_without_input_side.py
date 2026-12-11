"""issue #597: the input side's mode and path check are refused on a run that edits no input side, and such a run's
record names them as not read.

CPU only and nothing is loaded for the refusals: they are read before the model, on a run dir with a bare manifest.
"""

import pytest

from ablator import cli
from ablator import manifest as manifest_mod


@pytest.mark.parametrize("flags", [
    ["--input-gain", "ignore"],
    ["--input-gain", "ignore", "--edit-targets", "out"],
    ["--no-input-path-check"],
])
def test_an_input_side_flag_on_an_output_only_run_is_refused_before_the_model(tmp_path, capsys, monkeypatch, flags):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="m", config="test", seed=0)

    def no_load(*a, **k):
        raise AssertionError("the model was loaded before the refusal")

    monkeypatch.setattr(cli, "load_model", no_load, raising=False)
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run_dir), "--device", "cpu", *flags])
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSED" in out and "issue #597" in out and "--edit-targets out+qkv" in out, out


def test_the_default_mode_is_not_refused(tmp_path, capsys, monkeypatch):
    """`auto` is what a reproduce call puts back for a run that named nothing."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="m", config="test", seed=0)

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setattr(cli, "load_model", stop, raising=False)
    monkeypatch.setattr(cli, "_retention_guard", stop)
    with pytest.raises(Stop):
        cli.main(["edit", "--model", "m", "--run-dir", str(run_dir), "--device", "cpu", "--input-gain", "auto"])
    assert "issue #597" not in capsys.readouterr().out
