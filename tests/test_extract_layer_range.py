"""`extract --layer` outside the layers a direction is read on stops before any generation (issue #582). The model,
sets and generator are the fakes `_extract_env` puts, so nothing reads a card or a weight."""

import pytest

from tests.test_direction_estimators import _extract_env


@pytest.mark.parametrize("layer", ["-1", "3", "4", "9"])
def test_a_layer_outside_the_residual_rows_stops_before_any_generation(tmp_path, monkeypatch, layer):
    from ablator import cli

    run_dir = _extract_env(tmp_path, monkeypatch, layers=4)

    def no_generation(*args, **kwargs):
        raise AssertionError("the run generated before it checked the layer")

    monkeypatch.setattr(cli, "_generate_responses", no_generation)
    with pytest.raises(SystemExit, match=r"outside the layers a direction is read on.*layers 0 to 2"):
        cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--layer", layer,
                  "--n-contrast", "10", "--no-probe-budget", "--device", "cpu"])


def test_the_last_residual_layer_is_still_read(tmp_path, monkeypatch):
    import json

    from ablator import cli

    run_dir = _extract_env(tmp_path, monkeypatch, layers=4)
    assert cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--layer", "2",
                     "--n-contrast", "10", "--no-probe-budget", "--device", "cpu"]) == 0
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geometry["direction_layer_used"] == 2
